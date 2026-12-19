from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import qk_aggregate as agg
import qk_aggregate_run as run
from test_qk_aggregate import assert_same, set_public_logit
from test_qk_core import batch
from test_qk_one_side import SEED, fork_fixture


def mixed_batch(model):
    x, y = batch()
    x, y = x.repeat(32, 1)[:32], y.repeat(32)[:32]
    x[:, 42] = 71
    x[:9, 42] = 72
    with torch.no_grad():
        model.A.zero_()
        model.A[1, 0] = 1.
        model.B[:, 0] = 1.
        model.gate.head.weight.zero_()
        model.gate.head.weight[:, 0] = model.Q.new_tensor([-8., .5, -.5, .25])
        model.gate.head.bias.copy_(model.Q.new_tensor([8., .1, -.2, .3]))
    return x, y, torch.arange(len(x)) < 9


@pytest.mark.parametrize('read,suffix', [('channels', 'blend'), ('probability', 'answer')])
@pytest.mark.parametrize('parts', ['q', 'k'])
@pytest.mark.parametrize('write', ['guard', 'offset', 'gain_only'])
def test_mixed_batch_gradients_and_route_load(read, suffix, parts, write):
    warm, fork = fork_fixture()
    model, state = run.new_arm(warm, fork, SEED, parts + suffix)
    x, y, admitted = mixed_batch(model)
    log_gate, logits, _, _ = agg._read(model, x, read, parts, 'native')
    prior = log_gate.detach().exp()
    assert_same(prior[:, 0] < .95, admitted)
    if write == 'offset':
        admitted = admitted.roll(17)
    if read == 'channels':
        row_loss = F.cross_entropy(logits, y, reduction='none')
        mass = prior
        loss = row_loss.mean()
        gain_loss = condition_loss = row_loss[admitted].sum() / len(x)
    else:
        log_y = logits.log_softmax(-1)[torch.arange(len(x))[:, None], torch.arange(4), y[:, None]]
        joint = log_gate + log_y
        mass = joint.detach().softmax(-1)
        loss = -joint.logsumexp(-1).mean()
        gain_loss = -(mass[admitted] * log_y[admitted]).sum() / len(x)
        condition_loss = -(mass[admitted] * log_gate[admitted]).sum() / len(x)
    if write == 'gain_only':
        condition_loss = loss
    weights = agg.latent._weights(model)
    active, inactive = ('Q', 'K') if parts == 'q' else ('K', 'Q')
    gain_grad, = torch.autograd.grad(gain_loss, weights[active], retain_graph=True)
    condition_grads = torch.autograd.grad(condition_loss, [weights[k] for k in agg.latent.CONDITION], retain_graph=True)
    value_grad, = torch.autograd.grad(loss, weights['V'])
    inactive_before = weights[inactive].detach().clone()
    public_before = weights[active][0].detach().clone()
    with patch.object(model, '_scores', wraps=model._scores) as scores:
        update = agg.step(model, state, x, y, rates=agg.RATES, read=read, parts=parts, write=write)
    assert scores.call_count == 1
    assert scores.call_args.args[2].shape[-2] == (1 if read == 'channels' else 4)
    assert_same(update['loss'], loss.detach())
    assert update['admitted'] == 9
    torch.testing.assert_close(update['assigned_load'], mass[admitted].sum(0), rtol=1e-13, atol=1e-15)
    assert_same(update['responsibility_mass'], mass.sum(0))
    assert_same(update['loads'], torch.bincount(mass.argmax(-1), minlength=4))
    assert state.qk_steps.tolist() == [0, 1, 1, 1]
    assert state.condition_steps.item() == state.value_steps.item() == 1
    assert_same(weights[inactive], inactive_before)
    assert_same(weights[active][0], public_before)
    assert not getattr(state, inactive + '_m').any()
    torch.testing.assert_close(getattr(state, active + '_m')[1:], .1 * gain_grad[1:], rtol=1e-10, atol=1e-14)
    for key, gradient in zip(agg.latent.CONDITION, condition_grads, strict=True):
        torch.testing.assert_close(getattr(state, key + '_m'), .1 * gradient, rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(state.V_m, .1 * value_grad, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('suffix', ['blend', 'answer'])
@pytest.mark.parametrize('write', ['guard', 'offset', 'gain_only'])
def test_rejection_after_updates_preserves_adam_and_full_value_credit(suffix, write):
    warm, fork = fork_fixture()
    name = 'k' + suffix
    model, state = run.new_arm(warm, fork, SEED, name)
    read, parts, _, _ = run.ARMS[name]
    x, y, _ = mixed_batch(model)
    options = dict(rates=agg.RATES, read=read, parts=parts)
    agg.step(model, state, x, y, write=write, **options)
    assert state.K_m.any() and state.gate_bias_m.any()
    with torch.no_grad():
        model.gate.head.bias[0] = 24.
    before, previous = deepcopy(model.state_dict()), deepcopy(state.state_dict())
    native, native_state = deepcopy(model), deepcopy(state)
    full = agg.step(native, native_state, x, y.roll(1), **options)
    blocked = agg.step(model, state, x, y.roll(1), write=write, **options)
    assert blocked['admitted'] == 0 and not blocked['assigned_load'].any()
    torch.testing.assert_close(blocked['loss'], full['loss'], rtol=0, atol=1e-14)
    assert_same(model.V, native.V)
    assert_same(state.value_steps, native_state.value_steps)
    assert_same(state.V_m, native_state.V_m)
    assert_same(state.V_v, native_state.V_v)
    assert_same(state.qk_steps, previous['qk_steps'])
    for key in ('Q', 'K'):
        assert_same(model.state_dict()[key], before[key])
        for moment in ('_m', '_v'):
            assert_same(getattr(state, key + moment), previous[key + moment])
    condition_weights = ('A', 'B', 'gate.head.weight', 'gate.head.bias')
    condition_state = ('condition_steps', *(key + moment for key in agg.latent.CONDITION for moment in ('_m', '_v')))
    expected_model = native.state_dict() if write == 'gain_only' else before
    expected_state = native_state.state_dict() if write == 'gain_only' else previous
    for key in condition_weights:
        assert_same(model.state_dict()[key], expected_model[key])
    for key in condition_state:
        assert_same(state.state_dict()[key], expected_state[key])


@pytest.mark.parametrize('parts,legacy', [('q', 'qonly'), ('k', 'kinit')])
def test_answer_guard_matches_legacy_both_exactly(parts, legacy):
    warm, fork = fork_fixture()
    model, state = run.new_arm(warm, fork, SEED, parts + 'answer')
    reference, reference_state = run.new_arm(warm, fork, SEED, legacy)
    x, y, _ = mixed_batch(model)
    mixed_batch(reference)
    options = dict(rates=agg.RATES, read='probability', parts=parts)
    for public in (None, 8., 0.):
        if public is not None:
            set_public_logit(model, public)
            set_public_logit(reference, public)
        actual = agg.step(model, state, x, y, write='guard', **options)
        expected = agg.step(reference, reference_state, x, y, write='both', **options)
        assert_same(actual, expected)
        assert_same(model.state_dict(), reference.state_dict())
        assert_same(state.state_dict(), reference_state.state_dict())


@pytest.mark.parametrize('write', ['guard', 'offset', 'gain_only'])
def test_write_option_scope(write):
    supported = ('qblend', 'kblend', 'qanswer', 'kanswer')
    for init in ('native', 'identity'):
        run.validate_initialization('train', supported, init)
        run.validate_write('train', supported, write)
        run.validate_free_lr('train', supported, init, write, .03, 0.)
    for name in run.ARMS.keys() - set(supported):
        with pytest.raises(AssertionError):
            run.validate_write('train', (name,), write)
    with pytest.raises(AssertionError):
        run.validate_write('intervene', supported, write)
    with pytest.raises(AssertionError):
        run.validate_write('train', None, write)
    with pytest.raises(AssertionError):
        run.validate_write('train', ('qblend', 'qonly'), write)
    for init in ('weak', *agg.W_INITIALIZATIONS, *run.CUE_INITIALIZATIONS):
        with pytest.raises(AssertionError):
            run.validate_initialization('train', supported, init)
    with pytest.raises(AssertionError):
        run.validate_free_lr('train', supported, 'native', write, .03, .02)
    for legacy in ('private', 'both', 'rotated', 'mass'):
        with pytest.raises(AssertionError):
            run.validate_write('train', supported, legacy)


@pytest.mark.parametrize('read,parts,value,matcher,write', [
    ('channels', 'qk', 'shared', None, 'guard'),
    ('attention', 'q', 'shared', None, 'guard'),
    ('probability', 'q', 'frozen', None, 'guard'),
    ('probability', 'q', 'split', None, 'guard'),
    ('probability', 'q', 'shared', 'wbase', 'guard'),
    ('probability', 'q', 'shared', 'free', 'guard'),
    ('channels', 'q', 'shared', None, 'both'),
])
def test_step_rejects_invalid_write_paths(read, parts, value, matcher, write):
    warm, _ = fork_fixture()
    model, state = agg.fork(warm, SEED, parts=parts, value=value, free_lr=.02 if matcher == 'free' else 0.)
    if matcher == 'wbase':
        agg.install_private_match(model, matcher, parts, SEED)
    x, y = batch()
    with pytest.raises(AssertionError):
        agg.step(model, state, x, y, rates=agg.RATES, read=read, parts=parts, value=value, write=write)


def test_cli_dataset_choices_include_replication_sources():
    assert run.SOURCE_DATASETS == dict(run.DATASETS, q27a='v5f6', q30a='v5g7')
