from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

import qk_aggregate as agg
import qk_core as core
import qk_gain as gain
import qk_latent as latent
from test_qk_core import batch


def warmed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        return core.Head(7, 5, dtype=torch.float64)


def assert_same(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_native_probability_matches_two_q12c_updates_exactly():
    base = warmed()
    tables = base.A.detach() * .8, base.B.detach() * 1.2
    model, state = agg.fork(base, 19, prior_tables=tables)
    native = gain.Gain(base, agg.SPEC, 19, mode='gain')
    with torch.no_grad():
        native.A.copy_(tables[0])
        native.B.copy_(tables[1])
    native_state = gain.AdamState(native)
    assert_same(model.state_dict(), native.state_dict())
    assert_same(state.state_dict(), native_state.state_dict())
    x, y = batch()
    for target in (y, y.roll(1)):
        expected = gain.step(native, native_state, x, target, **agg.RATES)
        actual = agg.step(model, state, x, target, rates=agg.RATES, read='probability')
        assert_same(actual, expected)
        assert_same(model.state_dict(), native.state_dict())
        assert_same(state.state_dict(), native_state.state_dict())
    assert state.qk_steps.tolist() == [0, 2, 2, 2]
    assert_same(model.Q[0], torch.ones_like(model.Q[0]))
    assert_same(model.K[0], torch.ones_like(model.K[0]))


def test_fork_and_public_identity_for_all_value_paths_and_parts():
    base = warmed()
    x, y = batch()
    shared, _ = agg.fork(base, 19)
    for value in agg.VALUE_PATHS:
        model, _ = agg.fork(base, 19, value=value)
        for name, weight in shared.state_dict().items():
            assert_same(model.state_dict()[name], weight)
        public = agg.predict(model, x, 'pick0')
        torch.testing.assert_close(public, base(x), atol=1e-13, rtol=0)
        torch.testing.assert_close(public, agg.predict(model, x, 'hard'), atol=1e-13, rtol=0)
        prior, logits, _ = latent.predict_all(shared, x)
        assert not prior.argmax(1).count_nonzero()
        expected = (prior[..., None] + logits.log_softmax(-1)).logsumexp(1)
        torch.testing.assert_close(agg.predict(model, x, 'probability')[0], expected, atol=1e-13, rtol=0)
        parts = ('none', 'qk') if value == 'split' else agg.PARTS
        for part in parts:
            assert_same(public, agg.predict(model, x, 'pick0', part, 'cycle'))
        for read in ('hard', 'probability'):
            logits, attention = agg.predict(model, x, read, 'none')
            normalized = logits.log_softmax(-1) if read == 'hard' else logits
            torch.testing.assert_close(normalized, public[0].log_softmax(-1), atol=1e-13, rtol=0)
            torch.testing.assert_close(attention, public[1], atol=1e-13, rtol=0)
        assert y.shape[0] == len(public[0])


def test_aggregation_order_and_probability_mixtures_are_distinct():
    model, _ = agg.fork(warmed(), 19)
    x, _ = batch()
    with torch.no_grad():
        model.Q[1:].mul_(12)
        model.K[1:].copy_(torch.linspace(.25, 1.8, model.K[1:].numel(), dtype=model.K.dtype).reshape_as(model.K[1:]))
    log_gate, f, keys, values = latent._inputs(model, x, None)
    pi = log_gate.exp()
    rows = model._scores(f, keys, model.Q, model.K)
    attn = rows.softmax(-1)
    route_logits = attn @ values
    scores_a = (pi[..., None] * rows).sum(1).softmax(-1)
    attention_a = (pi[..., None] * attn).sum(1)
    for read, expected in (('scores', scores_a), ('attention', attention_a)):
        logits, diagnostic = agg.predict(model, x, read)
        torch.testing.assert_close(diagnostic, expected, atol=1e-13, rtol=0)
        torch.testing.assert_close(logits, (expected[:, None] @ values).squeeze(1), atol=1e-13, rtol=0)
    assert not torch.allclose(scores_a, attention_a)
    channels = model._read_routes(f, keys, values, (pi @ model.Q)[:, None], (pi @ model.K)[:, None])
    torch.testing.assert_close(agg.predict(model, x, 'channels'), tuple(t.squeeze(1) for t in channels), atol=1e-13, rtol=0)
    route_probs = route_logits.softmax(-1)
    mixture, diagnostic = agg.predict(model, x, 'probability')
    torch.testing.assert_close(mixture.exp(), (pi[..., None] * route_probs).sum(1), atol=1e-13, rtol=0)
    torch.testing.assert_close(diagnostic, attention_a, atol=1e-13, rtol=0)
    assert not torch.allclose(mixture, agg.predict(model, x, 'attention')[0].log_softmax(-1))
    uniform, diagnostic = agg.predict(model, x, 'uniform')
    torch.testing.assert_close(uniform.exp(), route_probs.mean(1), atol=1e-13, rtol=0)
    torch.testing.assert_close(diagnostic, attn.mean(1), atol=1e-13, rtol=0)
    assert_same(agg.predict(model, x, 'uniform', gate_action='cycle'), (uniform, diagnostic))


def test_hard_cycle_maps_source_gate_slot_and_reads_one_branch():
    model, _ = agg.fork(warmed(), 19)
    x, _ = batch()
    with torch.no_grad():
        # Slots 1 and 3 tie. Native chooses 1, which must map to 2.
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(model.Q.new_tensor([0., 3., 0., 3.]))
    log_gate, logits, attention = latent.predict_all(model, x)
    assert (log_gate.argmax(1) == 1).all()
    torch.testing.assert_close(agg.predict(model, x, 'hard'), (logits[:, 1], attention[:, 1]), atol=1e-13, rtol=0)
    torch.testing.assert_close(agg.predict(model, x, 'hard', gate_action='cycle'),
                               (logits[:, 2], attention[:, 2]), atol=1e-13, rtol=0)
    pi = log_gate[:, [0, 3, 1, 2]].exp()
    observed, _ = agg.predict(model, x, 'probability', gate_action='cycle')
    torch.testing.assert_close(observed.exp(), (pi[..., None] * logits.softmax(-1)).sum(1), atol=1e-13, rtol=0)
    with torch.no_grad():
        model.Q[[0, 1, 3]] = float('nan')
    torch.testing.assert_close(agg.predict(model, x, 'hard', gate_action='cycle'),
                               (logits[:, 2], attention[:, 2]), atol=1e-13, rtol=0)


@pytest.mark.parametrize('parts,frozen', [('q', 'K'), ('k', 'Q')])
def test_expected_risk_routes_prior_gradient_and_preserves_frozen_moments(parts, frozen):
    model, state = agg.fork(warmed(), 19, parts=parts)
    x, y = batch()
    log_gate, f, keys, values = latent._inputs(model, x, None)
    q = model.Q if parts == 'q' else torch.ones_like(model.Q)
    k = model.K if parts == 'k' else torch.ones_like(model.K)
    logits, _ = model._read_routes(f, keys, values, q, k)
    log_y = logits.log_softmax(-1).gather(-1, y[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    expected = -(log_gate.exp() * log_y).sum(1).mean()
    bias_grad, active_grad = torch.autograd.grad(expected, (model.gate.head.bias, getattr(model, parts.upper())))
    getattr(state, frozen + '_m').fill_(.2)
    getattr(state, frozen + '_v').fill_(.3)
    previous = deepcopy(state.state_dict())
    weight = getattr(model, frozen).detach().clone()
    update = agg.step(model, state, x, y, rates=agg.RATES, read='expected', parts=parts, value='frozen')
    assert_same(update['loss'], expected.detach())
    torch.testing.assert_close(state.gate_bias_m, .1 * bias_grad)
    torch.testing.assert_close(getattr(state, parts.upper() + '_m')[1:], .1 * active_grad[1:])
    assert_same(getattr(model, frozen), weight)
    for suffix in ('_m', '_v'):
        assert_same(getattr(state, frozen + suffix), previous[frozen + suffix])
    assert state.qk_steps.tolist() == [0, 1, 1, 1]
    assert state.value_steps.item() == 0
    assert agg.deployment_read('expected') == agg.deployment_read('probability') == 'hard'
    assert agg.deployment_read('attention') == 'attention'


@pytest.mark.parametrize('parts', ['none', 'qk'])
def test_split_value_updates_only_private_banks_with_independent_clocks(parts):
    base = warmed()
    model, state = agg.fork(base, 19, parts=parts, value='split')
    x, y = batch()
    common_before = agg.predict(model, x, 'pick0', parts)
    objective = F.nll_loss(agg.predict(model, x, 'probability', parts)[0], y)
    gradient, = torch.autograd.grad(objective, model.private_value)
    assert (gradient.flatten(1).norm(dim=1) > 0).all()
    report = agg.step(model, state, x, y, rates=agg.RATES, read='probability', parts=parts, value='split')
    torch.testing.assert_close(report['loss'], objective.detach(), atol=1e-13, rtol=0)
    torch.testing.assert_close(model.private_value, -.004 * gradient / (gradient.abs() + 1e-8), atol=1e-13, rtol=0)
    assert_same(model.V, base.V)
    assert_same(agg.predict(model, x, 'pick0', parts), common_before)
    assert state.private_value_steps.tolist() == [1, 1, 1] and state.value_steps.item() == 0
    assert state.qk_steps.tolist() == ([0, 0, 0, 0] if parts == 'none' else [0, 1, 1, 1])
    budget = model.budget()
    assert budget['stored_parameters'] == sum(t.numel() for t in model.state_dict().values())
    assert budget['private_value_parameters'] == 3 * 16 * 16 and budget['frozen_value_parameters'] == 16 * 16
    assert budget['trainable_parameters'] == sum(t.numel() for t in model.parameters())


def test_hard_without_gate_objective_leaves_condition_state_and_updates_shared_value():
    model, state = agg.fork(warmed(), 19)
    x, y = batch()
    agg.step(model, state, x, y, rates=agg.RATES, read='probability')
    before = deepcopy(state.state_dict())
    gate = model.gate.head.weight.detach().clone()
    values = model.V.detach().clone()
    expected = F.cross_entropy(agg.predict(model, x, 'hard')[0], y)
    report = agg.step(model, state, x, y, rates=agg.RATES, read='hard')
    assert_same(report['loss'], expected.detach())
    assert_same(model.gate.head.weight, gate)
    assert_same(state.gate_weight_m, before['gate_weight_m'])
    assert_same(state.condition_steps, before['condition_steps'])
    assert state.value_steps.item() == 2 and not torch.equal(model.V, values)


@pytest.mark.parametrize('read,parts,value,write', [
    ('hard', 'q', 'shared', 'private'), ('expected', 'k', 'shared', 'both'),
    ('probability', 'qk', 'shared', 'mass'), ('probability', 'q', 'frozen', 'rotated'),
    ('probability', 'q', 'shared', 'unknown'),
])
def test_selective_write_rejects_unsupported_paths(read, parts, value, write):
    model, state = agg.fork(warmed(), 19, parts=parts, value=value)
    x, y = batch()
    with pytest.raises(AssertionError):
        agg.step(model, state, x, y, rates=agg.RATES, read=read, parts=parts, value=value, write=write)


def set_public_logit(model, public):
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.zero_()
        model.gate.head.bias[0] = public


@pytest.mark.parametrize('parts', ['q', 'k'])
@pytest.mark.parametrize('write', ['private', 'both', 'rotated', 'mass'])
def test_selective_write_with_no_skips_matches_native_exactly(parts, write):
    model, state = agg.fork(warmed(), 19, parts=parts)
    set_public_logit(model, 0.)
    native, native_state = deepcopy(model), deepcopy(state)
    x, y = batch()
    x, y = x.repeat(4, 1), y.repeat(4)
    step = dict(rates=agg.RATES, read='probability', parts=parts)
    for target in (y, y.roll(1)):
        expected = agg.step(native, native_state, x, target, **step)
        actual = agg.step(model, state, x, target, **step, write=write)
        assert actual['admitted'] == len(x)
        assert_same(actual['assigned_load'], expected['responsibility_mass'])
        assert_same({key: actual[key] for key in expected}, expected)
        assert_same(model.state_dict(), native.state_dict())
        assert_same(state.state_dict(), native_state.state_dict())
        assert state.qk_steps[1:].eq(state.value_steps.item()).all()


@pytest.mark.parametrize('parts', ['q', 'k'])
def test_rejected_batch_pauses_private_adam_and_both_also_pauses_gate(parts):
    model, state = agg.fork(warmed(), 19, parts=parts)
    x, y = batch()
    step = dict(rates=agg.RATES, read='probability', parts=parts)
    agg.step(model, state, x, y, **step)
    set_public_logit(model, 8.)
    before, previous = deepcopy(model.state_dict()), deepcopy(state.state_dict())
    private, private_state = deepcopy(model), deepcopy(state)
    native, native_state = deepcopy(model), deepcopy(state)
    ordinary = agg.step(native, native_state, x, y, **step)
    for arm, adam, write in ((model, state, 'both'), (private, private_state, 'private')):
        update = agg.step(arm, adam, x, y, **step, write=write)
        assert update['admitted'] == 0 and not update['assigned_load'].any()
        assert_same(update['loss'], ordinary['loss'])
        for name in ('Q', 'K'):
            assert not update['grad_norm'][name].any()
            assert_same(getattr(arm, name), before[name])
            for suffix in ('_m', '_v'):
                key = name + suffix
                assert_same(getattr(adam, key), previous[key])
        assert_same(adam.qk_steps, previous['qk_steps'])
        assert_same(arm.V, native.V)
        for name in ('V_m', 'V_v', 'value_steps'):
            assert_same(getattr(adam, name), getattr(native_state, name))
    assert_same(private_state.condition_steps, native_state.condition_steps)
    assert_same(private.gate.state_dict(), native.gate.state_dict())
    assert not model.gate.head.bias.equal(private.gate.head.bias)
    assert_same(state.condition_steps, previous['condition_steps'])
    for name in ('A', 'B', 'gate.head.weight', 'gate.head.bias'):
        assert_same(model.state_dict()[name], before[name])
    for name in latent.CONDITION:
        for suffix in ('_m', '_v'):
            assert_same(getattr(state, name + suffix), previous[name + suffix])
    set_public_logit(model, 0.)
    reference, reference_state = deepcopy(model), deepcopy(state)
    agg.step(reference, reference_state, x, y, **step)
    resumed = agg.step(model, state, x, y, **step, write='both')
    assert resumed['admitted'] == len(x)
    assert_same(state.qk_steps, previous['qk_steps'] + torch.tensor([0, 1, 1, 1]))
    assert_same(model.state_dict(), reference.state_dict())
    assert_same(state.state_dict(), reference_state.state_dict())


@pytest.mark.parametrize('write', ['private', 'both', 'rotated'])
def test_partial_write_uses_visible_mask_and_full_batch_gradient_denominator(write):
    model, state = agg.fork(warmed(), 19, parts='q')
    x, y = batch()
    x, y = x.repeat(32, 1)[:32], y.repeat(32)[:32]
    x[:, 42] = 71
    x[:9, 42] = 72
    with torch.no_grad():
        model.A.zero_()
        model.A[1, 0] = 1.
        model.B[:, 0] = 1.
        model.gate.head.weight.zero_()
        model.gate.head.weight[0, 0] = -8.
        model.gate.head.bias.zero_()
        model.gate.head.bias[0] = 8.
    admitted = torch.arange(len(x)) < 9
    if write == 'rotated':
        admitted = admitted.roll(17)
    log_gate, logits, _, _ = agg._read(model, x, 'probability', 'q', 'native')
    log_y = logits.log_softmax(-1).gather(-1, y[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    joint = log_gate + log_y
    posterior = joint.detach().softmax(1)
    credit = posterior * admitted[:, None]
    loss = -joint.logsumexp(1).mean()
    q_grad, = torch.autograd.grad(-(credit * log_y).sum() / len(x), model.Q, retain_graph=True)
    gate_loss = -(credit * log_gate).sum() / len(x) if write == 'both' else loss
    gate_grad, = torch.autograd.grad(gate_loss, model.gate.head.bias)
    update = agg.step(model, state, x, y, rates=agg.RATES, read='probability', parts='q', write=write)
    assert update['admitted'] == 9
    assert_same(update['loss'], loss.detach())
    assert_same(update['assigned_load'], credit.sum(0))
    torch.testing.assert_close(state.Q_m[1:], .1 * q_grad[1:])
    torch.testing.assert_close(state.gate_bias_m, .1 * gate_grad)


def test_mass_keeps_full_gradient_but_pauses_low_mass_expert_with_momentum():
    model, state = agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    x, y = x.repeat(4, 1), y.repeat(4)
    step = dict(rates=agg.RATES, read='probability', parts='k')
    set_public_logit(model, 0.)
    agg.step(model, state, x, y, **step)
    with torch.no_grad():
        model.gate.head.bias[2] = -20.
    assert state.qk_steps[2].item() == 1
    before, previous = deepcopy(model.state_dict()), deepcopy(state.state_dict())
    native, native_state = deepcopy(model), deepcopy(state)
    ordinary = agg.step(native, native_state, x, y, **step)
    update = agg.step(model, state, x, y, **step, write='mass')
    assert update['admitted'] == len(x)
    assert_same(update['loss'], ordinary['loss'])
    assert_same(update['grad_norm'], ordinary['grad_norm'])
    assert_same(update['assigned_load'], ordinary['responsibility_mass'])
    assert 0 < update['assigned_load'][2] < .5
    assert update['assigned_load'][[1, 3]].ge(.5).all()
    assert_same(model.K[2], before['K'][2])
    for key in ('K_m', 'K_v', 'qk_steps'):
        assert_same(getattr(state, key)[2], previous[key][2])
        assert_same(getattr(state, key)[[0, 1, 3]], getattr(native_state, key)[[0, 1, 3]])
    assert_same(model.K[[0, 1, 3]], native.K[[0, 1, 3]])
    assert_same(model.V, native.V)
    assert_same(model.gate.state_dict(), native.gate.state_dict())


@pytest.mark.parametrize('parts', ['q', 'k'])
@pytest.mark.parametrize('free_lr', [0., .02])
def test_private_match_sign_is_a_coordinate_change_through_adam(parts, free_lr):
    base = warmed()
    reference, ref_state = agg.fork(base, 19, parts=parts, free_lr=free_lr)
    signed, state = agg.fork(base, 19, parts=parts, free_lr=free_lr)
    agg.install_private_match(reference, 'wbase', parts, 19)
    info = agg.install_private_match(signed, 'wsign', parts, 19)
    rng = torch.Generator(device='cpu').manual_seed(info['w_seed'])
    active = getattr(signed, parts.upper())
    signs = (2 * torch.randint(2, (active.shape[1],), generator=rng) - 1).to(active)
    x, y = batch()
    for write in ('all', 'both'):
        options = dict(rates=agg.RATES, read='probability', parts=parts, write=write)
        expected = agg.step(reference, ref_state, x, y, **options)
        observed = agg.step(signed, state, x, y, **options)
        assert_same(observed, expected)
        assert_same(active[1:] * signs, getattr(reference, parts.upper())[1:])
        if free_lr > 0:
            assert_same(signed.D, reference.D)
            assert_same(state.D_m, ref_state.D_m)
            assert_same(state.D_v, ref_state.D_v)
        assert_same(agg.predict(signed, x, 'probability', parts), agg.predict(reference, x, 'probability', parts))
    assert active[1:].count_nonzero()


def test_private_match_reads_mixed_public_and_private_branches_and_cycles():
    model, _ = agg.fork(warmed(), 19, parts='q')
    agg.install_private_match(model, 'wperm', 'q', 19)
    x, _ = batch()
    x = x.repeat(4, 1)[:4]
    x[:, 42] = torch.arange(71, 75)
    with torch.no_grad():
        model.A.zero_()
        model.A[:4, :4].copy_(torch.eye(4, dtype=model.A.dtype))
        model.B.fill_(1.)
        model.gate.head.bias.zero_()
        model.gate.head.weight.zero_()
        model.gate.head.weight[:, :4].copy_(torch.eye(4, dtype=model.A.dtype))
        model.Q[1:].normal_(generator=torch.Generator().manual_seed(102))
    gate, f, keys, values = latent._inputs(model, x, None)
    expected = torch.stack([
        (keys @ ((f * q) @ matrix).unsqueeze(-1)).squeeze(-1).softmax(-1)
        for q, matrix in zip(model.Q, (model.W, *(model.Wprivate for _ in range(3))), strict=True)
    ], dim=1)
    rows = torch.arange(len(x))
    assert_same(gate.argmax(-1), rows)
    assert not torch.allclose(expected[:, 1], (keys @ ((f * model.Q[1]) @ model.W).unsqueeze(-1)).squeeze(-1).softmax(-1))
    for read, action, pick in (('hard', 'native', rows), ('hard', 'cycle', x.new_tensor(agg.CYCLE)),
                               ('pick0', 'native', torch.zeros_like(rows))):
        attention = expected[rows, pick]
        logits = (attention[:, None] @ values).squeeze(1)
        torch.testing.assert_close(agg.predict(model, x, read, 'q', action), (logits, attention))
    _, _, actual, _ = agg._read(model, x, 'probability', 'q', 'native')
    torch.testing.assert_close(actual, expected)
    with pytest.raises(AssertionError):
        agg.predict(model, x, 'channels', 'q')
    with pytest.raises(AssertionError):
        agg.predict(model, x, 'hard', 'qk')


@pytest.mark.parametrize('parts', ['q', 'k'])
@pytest.mark.parametrize('init', ['wbase', 'wperm', 'wblank'])
def test_free_matrices_realize_arbitrary_matching_with_zero_private_gains(parts, init):
    model, _ = agg.fork(warmed(), 19, parts=parts, free_lr=.02)
    agg.install_private_match(model, init, parts, 19)
    assert model.D.shape == (3, 32, 24) and not model.D.any()
    x, _ = batch()
    x = x.repeat(4, 1)[:4]
    x[:, 42] = torch.arange(71, 75)
    with torch.no_grad():
        model.A.zero_()
        model.A[:4, :4].copy_(torch.eye(4, dtype=model.A.dtype))
        model.B.fill_(1.)
        model.gate.head.bias.zero_()
        model.gate.head.weight.zero_()
        model.gate.head.weight[:, :4].copy_(torch.eye(4, dtype=model.A.dtype))
        model.D.normal_(generator=torch.Generator().manual_seed(42))
    gate, f, keys, values = latent._inputs(model, x, None)
    matrices = torch.cat((model.W[None], model.D), dim=0)
    expected = torch.einsum('bi,eij,brj->ber', f, matrices, keys).softmax(-1)
    logits = expected @ values
    rows = torch.arange(len(x))
    assert_same(gate.argmax(-1), rows)
    for read, action, pick in (('hard', 'native', rows), ('hard', 'cycle', x.new_tensor(agg.CYCLE)),
                               ('pick0', 'native', torch.zeros_like(rows))):
        torch.testing.assert_close(agg.predict(model, x, read, parts, action),
                                   (logits[rows, pick], expected[rows, pick]))
    for action, prior in (('native', gate), ('cycle', gate[:, agg.INVERSE_CYCLE])):
        mixture = (prior[..., None] + logits.log_softmax(-1)).logsumexp(1)
        attention = (prior.exp()[..., None] * expected).sum(1)
        torch.testing.assert_close(agg.predict(model, x, 'probability', parts, action), (mixture, attention))


@pytest.mark.parametrize('init', ['wbase', 'wblank'])
def test_free_matrix_gradient_and_adam_pause_preserve_full_value_credit(init):
    model, state = agg.fork(warmed(), 19, parts='q', free_lr=.02)
    agg.install_private_match(model, init, 'q', 19)
    set_public_logit(model, 0.)
    x, y = batch()
    options = dict(rates=agg.RATES, read='probability', parts='q')
    objective = F.nll_loss(agg.predict(model, x, 'probability', 'q')[0], y)
    gradient, = torch.autograd.grad(objective, model.D)
    update = agg.step(model, state, x, y, write='both', **options)
    assert update['D_steps'].tolist() == [1, 1, 1]
    torch.testing.assert_close(state.D_m, .1 * gradient)
    torch.testing.assert_close(state.D_v, .05 * gradient.square())
    torch.testing.assert_close(model.D, -.02 * gradient / (gradient.abs() + 1e-8))
    assert model.D.any() and state.D_m.any() and state.D_v.any()
    if init == 'wblank':
        assert not model.Q[1:].any() and not state.qk_steps.any()
    else:
        assert_same(state.D_steps, state.qk_steps[1:])

    set_public_logit(model, 8.)
    before, previous = model.D.detach().clone(), deepcopy(state.state_dict())
    ordinary, ordinary_state = deepcopy(model), deepcopy(state)
    agg.step(ordinary, ordinary_state, x, y, write='all', **options)
    blocked = agg.step(model, state, x, y, write='both', **options)
    assert blocked['admitted'] == 0 and not blocked['D_grad_norm'].any() and not blocked['D_delta_norm'].any()
    assert_same(model.D, before)
    for key in ('D_m', 'D_v', 'D_steps'):
        assert_same(state.state_dict()[key], previous[key])
    assert_same(model.V, ordinary.V)
    assert_same(state.V_m, ordinary_state.V_m)
    frozen = dict(options, rates=dict(agg.RATES, lr_q=0.))
    update = agg.step(model, state, x, y, **frozen)
    assert not update['lr_D'].any()
    assert_same(model.D, before)
    assert_same(state.D_steps, previous['D_steps'])
