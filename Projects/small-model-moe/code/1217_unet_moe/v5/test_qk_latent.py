import math
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

import qk_core as core
import qk_latent as latent
from test_qk_core import batch

SPEC = dict(scale=0., jitter=.02, p0=.75, split=True, read='hard', credit='soft')


def make(**options):
    warm = core.Head(7, 5, dtype=torch.float64)
    return warm, latent.Latent(warm, dict(SPEC, **options), seed=19)


@pytest.mark.parametrize('split', [True, False])
def test_local_initialization_and_router_prior(split):
    warm = core.Head(7, 5, dtype=torch.float64)
    spec = dict(SPEC, split=split, scale=.5)
    rng = torch.get_rng_state()
    left = latent.Latent(warm, spec, seed=19)
    right = latent.Latent(warm, spec, seed=19)
    other = latent.Latent(warm, spec, seed=20)
    torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
    torch.testing.assert_close(left.state_dict(), right.state_dict(), atol=0, rtol=0)
    assert not torch.equal(left.Q[1:], other.Q[1:])
    for name in ('A', 'B', 'V'):
        torch.testing.assert_close(getattr(left, name), getattr(warm, name), atol=0, rtol=0)
    torch.testing.assert_close(left.Q[:1], warm.Q, atol=0, rtol=0)
    torch.testing.assert_close(left.K, warm.K.expand_as(left.K), atol=0, rtol=0)
    probabilities = left.gate(torch.zeros(1, 5, dtype=torch.float64))
    probabilities = probabilities.exp() if split else probabilities.softmax(-1)
    torch.testing.assert_close(probabilities, torch.tensor([[.75, 1/12, 1/12, 1/12]], dtype=torch.float64))
    assert 'U' not in dict(left.named_parameters())
    budget = left.budget()
    assert budget['stored_parameters'] == budget['effective_parameters'] == sum(p.numel() for p in left.parameters())
    assert budget['router_parameters'] == 4 * 5 + 4


@pytest.mark.parametrize('split', [True, False])
def test_all_hard_and_mix_reads_match_independent_expert_paths(split):
    _, model = make(split=split)
    x, _ = batch()
    x = x[:9]
    f, keys, colors, a, b = core.cue_features(x, model.Q.dtype)
    raw = model.gate.head(model.A[a] * model.B[b])
    if split:
        p0 = raw[:, :1].sigmoid()
        gate = torch.cat((p0, (1 - p0) * raw[:, 1:].softmax(1)), dim=1)
    else:
        gate = raw.softmax(1)
    attention = torch.stack([
        (((keys @ model.K[e]) * (f @ model.Q[e])[:, None]).sum(-1) / math.sqrt(model.width)).softmax(1)
        for e in range(4)], dim=1)
    scores = (attention.unsqueeze(-1) * model.V[colors][:, None]).sum(2)
    log_gate, all_logits, all_attention = latent.predict_all(model, x)
    torch.testing.assert_close(log_gate.exp(), gate, atol=1e-13, rtol=0)
    torch.testing.assert_close((all_logits, all_attention), (scores, attention), atol=1e-13, rtol=0)
    i, selected = torch.arange(len(x)), gate.argmax(1)
    torch.testing.assert_close(latent.evaluate(model, x), (scores[i, selected], attention[i, selected]), atol=1e-13, rtol=0)
    mixed = deepcopy(model)
    mixed.spec['read'] = 'mix'
    logits, diagnostic = latent.evaluate(mixed, x)
    torch.testing.assert_close(logits.exp(), (gate[..., None] * scores.softmax(-1)).sum(1), atol=1e-13, rtol=0)
    torch.testing.assert_close(diagnostic, (gate[..., None] * attention).sum(1), atol=1e-13, rtol=0)
    assert mixed.budget()['forward_mac_per_example'] > model.budget()['forward_mac_per_example']
    assert model.budget()['train_qk_groups'] == 4
    # An unused bank must not be evaluated by the hard read.
    assert not selected.count_nonzero()
    with torch.no_grad():
        model.Q[1:].fill_(float('nan'))
    torch.testing.assert_close(latent.evaluate(model, x), (scores[i, selected], attention[i, selected]), atol=1e-13, rtol=0)


@pytest.mark.parametrize('split', [True, False])
@pytest.mark.parametrize('credit', ['soft', 'winner'])
def test_categorical_posterior_gate_gradient_and_expert_updates(split, credit):
    _, model = make(split=split, credit=credit)
    x, y = batch()
    state = latent.AdamState(model)
    log_gate, logits, _ = latent.predict_all(model, x)
    one_hot = F.one_hot(y, 16).to(logits.dtype)
    selected = (logits.softmax(-1) * one_hot[:, None]).sum(-1)
    joint = log_gate.exp() * selected
    marginal = joint.sum(-1)
    posterior = joint.detach() / marginal.detach()[:, None]
    true_loss = -marginal.log().mean()
    gate_parameters = (model.A, model.B, model.gate.head.weight, model.gate.head.bias)
    expected_gate = torch.autograd.grad(true_loss, gate_parameters, retain_graph=True)
    expert_weights = F.one_hot(posterior.argmax(1), 4).to(logits.dtype) if credit == 'winner' else posterior
    expert_loss = -(expert_weights * selected.log()).sum(1).mean()
    expected_experts = torch.autograd.grad(expert_loss, (model.Q, model.K, model.V))
    original = [p.detach().clone() for p in (model.Q, model.K, model.V)]
    rates = (.003, .006, .009, .012)
    got = latent.step(model, state, x, y, lr_q=rates, lr_c=.002, lr_v=.004)
    torch.testing.assert_close(got['loss'], true_loss.detach(), atol=1e-13, rtol=0)
    torch.testing.assert_close(got['responsibility_mass'], posterior.sum(0), atol=1e-13, rtol=0)
    torch.testing.assert_close(got['loads'], torch.bincount(posterior.argmax(1), minlength=4))
    torch.testing.assert_close(got['gate_loads'], torch.bincount(log_gate.argmax(1), minlength=4))
    torch.testing.assert_close(state.qk_steps, (expert_weights.sum(0) > 0).long())
    for name, gradient in zip(latent.CONDITION, expected_gate, strict=True):
        torch.testing.assert_close(getattr(state, name + '_m'), .1 * gradient, atol=1e-13, rtol=0)
    for name, before, gradient in zip(('Q', 'K', 'V'), original, expected_experts, strict=True):
        torch.testing.assert_close(getattr(state, name + '_m'), .1 * gradient, atol=1e-13, rtol=0)
        rate = gradient.new_tensor(rates)[:, None, None] if name != 'V' else .004
        expected = before - rate * gradient / (gradient.abs() + 1e-8)
        torch.testing.assert_close(getattr(model, name), expected, atol=1e-10, rtol=0)
    assert tuple(got['grad_norm']) == tuple(got['delta_norm']) == latent.PARAMETERS


def test_absent_winner_groups_keep_loaded_moments_and_weights():
    _, model = make(credit='winner', split=False)
    state = latent.AdamState(model)
    x, y = batch()
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(model.Q.new_tensor([20, 0, 0, 0]))
    latent.step(model, state, x, y, lr_q=.01, lr_c=0., lr_v=0.)
    with torch.no_grad():
        model.gate.head.bias.copy_(model.Q.new_tensor([0, 20, 0, 0]))
    weights = deepcopy(model.state_dict())
    moments = deepcopy(state.state_dict())
    report = latent.step(model, state, x, y, lr_q=.01, lr_c=0., lr_v=0.)
    assert report['loads'].tolist() == [0, 64, 0, 0]
    assert report['qk_steps'].tolist() == [1, 1, 0, 0]
    assert report['condition_steps'].item() == report['value_steps'].item() == 0
    absent = [0, 2, 3]
    for name in ('Q', 'K'):
        assert torch.equal(getattr(model, name)[absent], weights[name][absent])
        for suffix in ('_m', '_v'):
            assert torch.equal(getattr(state, name + suffix)[absent], moments[name + suffix][absent])
    for name in ('A', 'B', 'V', 'gate.head.weight', 'gate.head.bias'):
        assert torch.equal(model.state_dict()[name], weights[name])


def test_gate_air_gap_and_visible_prompt_override():
    _, model = make(read='mix')
    x, y = batch()
    keep = {2, 10, 18, 26, 4, 12, 20, 28, 7, 15, 23, 31, 37, 40, 42, 43}
    hidden = x.clone()
    hidden[:, [i for i in range(45) if i not in keep]] = 999
    expected = latent.predict_all(model, x)
    torch.testing.assert_close(latent.predict_all(model, hidden), expected, atol=0, rtol=0)
    changed = x.clone()
    changed[:, 42] = 71 + (x[:, 42] - 70) % 12
    log_gate, logits, attention = latent.predict_all(model, changed)
    assert not torch.equal(log_gate, expected[0])
    torch.testing.assert_close((logits, attention), expected[1:], atol=0, rtol=0)
    torch.testing.assert_close(latent.predict_with_cues(model, x, changed[:, 42:44]), latent.evaluate(model, changed), atol=0, rtol=0)
    changed_rows = x.clone()
    changed_rows[:, 7:32:8] = x[:, 7:32:8].flip(1)
    torch.testing.assert_close(latent.predict_all(model, changed_rows)[0], expected[0], atol=0, rtol=0)
    with pytest.raises(AssertionError, match='no training groups'):
        latent.step(model, latent.AdamState(model), x, y, group=y % 4, lr_q=.01, lr_c=.01, lr_v=.01)
    with pytest.raises(AssertionError, match='visible tokens only'):
        latent.evaluate(model, x, group=y % 4)


def test_strict_state_restore_replays_the_next_observed_update():
    warm, model = make()
    state = latent.AdamState(model)
    x, y = batch()
    rates = dict(lr_q=(.003, 0., .002, 0.), lr_c=.002, lr_v=.001)
    latent.step(model, state, x, y, **rates)
    resumed = latent.Latent(warm, model.spec, seed=99)
    resumed_state = latent.AdamState(resumed)
    resumed.load_state_dict(model.state_dict(), strict=True)
    resumed_state.load_state_dict(state.state_dict(), strict=True)
    a = latent.step(model, state, x, y.roll(1), **rates)
    b = latent.step(resumed, resumed_state, x, y.roll(1), **rates)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(state.state_dict(), resumed_state.state_dict(), atol=0, rtol=0)
