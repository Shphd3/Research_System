from copy import deepcopy
import math

import pytest
import torch
import torch.nn.functional as F

import qk_core as core
import qk_gain as gain
import qk_latent as latent
from test_qk_core import batch, head

SPEC = dict(scale=.5, jitter=.2, p0=.75, split=True, read='hard', credit='soft')
RATES = dict(lr_q=.003, lr_c=.002, lr_v=.004)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)


def oracle_channels(model, x, cues):
    f, keys, colors, _, _ = core.cue_features(x, model.Q.dtype)
    context = model.A[cues[:, 0] - 71] * model.B[cues[:, 1] - 83]
    z = F.linear(context, model.gate.head.weight, model.gate.head.bias)
    if model.spec['split']:
        p0 = z[:, :1].sigmoid()
        pi = torch.cat((p0, (1 - p0) * z[:, 1:].softmax(-1)), dim=1)
    else:
        pi = z.softmax(-1)
    gq = (pi[..., None] * model.Q[None]).sum(1)
    gk = (pi[..., None] * model.K[None]).sum(1)
    q = (f * gq) @ model.Q0
    k = (keys * gk[:, None]) @ model.K0
    attention = ((k * q[:, None]).sum(-1) / math.sqrt(model.width)).softmax(-1)
    logits = (attention[..., None] * model.V[colors]).sum(1)
    return pi, logits, attention


@pytest.mark.parametrize('split', [True, False])
@pytest.mark.parametrize('min_mass', [0., 10.])
def test_channels_single_read_and_ce_gradients(monkeypatch, split, min_mass):
    model = gain.Gain(head(), dict(SPEC, split=split, read='channels', min_mass=min_mass), 19, mode='gain')
    state = gain.AdamState(model)
    x, y = batch()
    with torch.no_grad():
        # Exercise both fused gain derivatives with independently varying banks.
        model.K[1:].add_(torch.linspace(-.2, .4, 24, dtype=model.K.dtype))
    pi, logits, attention = oracle_channels(model, x, x[:, 42:44])
    weights = dict(Q=model.Q, K=model.K, A=model.A, B=model.B, V=model.V,
                   gate_weight=model.gate.head.weight, gate_bias=model.gate.head.bias)
    loss = F.cross_entropy(logits, y)
    gradients = dict(zip(weights, torch.autograd.grad(loss, tuple(weights.values())), strict=True))
    assert gradients['gate_weight'].norm() > 0
    mass = pi.detach().sum(0)
    active = mass >= min_mass
    reads = []
    original = model._read_routes

    def record(f, keys, values, q, k):
        assert q.shape == (len(x), 1, 32) and k.shape == (len(x), 1, 24)
        reads.append(1)
        return original(f, keys, values, q, k)

    monkeypatch.setattr(model, '_read_routes', record)
    close(gain.evaluate(model, x), (logits, attention))
    assert len(reads) == 1
    cues = x[:, 42:44].roll(1, dims=0)
    close(latent.predict_with_cues(model, x, cues), oracle_channels(model, x, cues)[1:])
    assert len(reads) == 2
    group = torch.zeros_like(y)
    with pytest.raises(AssertionError, match='visible tokens only'):
        gain.evaluate(model, x, group)
    with pytest.raises(AssertionError, match='no training groups'):
        gain.step(model, state, x, y, group, **RATES)
    result = gain.step(model, state, x, y, **RATES)
    assert len(reads) == 3
    close(result['loss'], loss.detach())
    close(result['responsibility_mass'], mass)
    expected_loads = pi.detach().argmax(1).bincount(minlength=4)
    close(result['loads'], expected_loads)
    close(result['gate_loads'], expected_loads)
    close(result['gate_entropy'], -(pi.detach() * pi.detach().log()).sum(1).mean())
    assert state.qk_steps.tolist() == ([1, 1, 1, 1] if min_mass == 0 else [1, 0, 0, 0])
    for name, gradient in gradients.items():
        expected = .1 * gradient
        if name in ('Q', 'K'):
            expected = expected * active[:, None]
        close(getattr(state, name + '_m'), expected)


def test_channels_equal_public_initial_read_and_budget():
    warm = head()
    spec = dict(SPEC, scale=1., jitter=0.)
    hard = gain.Gain(warm, spec, 19, mode='gain')
    fused = gain.Gain(warm, dict(spec, read='channels'), 19, mode='gain')
    x, _ = batch()
    close(gain.evaluate(fused, x), core.evaluate(warm, x))
    close(gain.evaluate(hard, x), core.evaluate(warm, x))
    assert all(torch.equal(a, b) for a, b in zip(hard.state_dict().values(), fused.state_dict().values(), strict=True))
    budget = fused.budget()
    assert budget['stored_parameters'] == hard.budget()['stored_parameters']
    assert budget['channel_fusion_mac_per_example'] == 4 * (32 + 24)
    assert budget['forward_mac_per_example'] == budget['train_forward_mac_per_example'] == 928 + 20 + 224
    assert budget['attention_reads_per_example'] == budget['train_attention_reads_per_example'] == 1
    assert budget['selected_qk_groups'] == budget['train_qk_groups'] == 4
    assert budget['responsibility_mass_kind'] == 'prefix_prior'
    assert hard.budget()['train_forward_mac_per_example'] == 4 * 928 + 20


@pytest.mark.parametrize('split', [True, False])
def test_complete_channel_initialization_agrees_with_gain_and_can_leave_its_span(split):
    warm = head()
    spec = dict(SPEC, split=split)
    rng = torch.random.get_rng_state().clone()
    constrained = gain.Gain(warm, spec, 19, mode='gain')
    complete = latent.Latent(warm, dict(spec, init='channel'), 19)
    assert torch.equal(torch.random.get_rng_state(), rng)
    close(complete.gate.state_dict(), constrained.gate.state_dict())
    assert torch.equal(complete.Q, constrained.Q[..., None] * constrained.Q0)
    assert torch.equal(complete.K, constrained.K[..., None] * constrained.K0)
    x, y = batch()
    close(latent.predict_all(complete, x), latent.predict_all(constrained, x))
    close(latent.evaluate(complete, x), gain.evaluate(constrained, x))

    def outside_channel_span(value):
        base = constrained.Q0
        along = (value * base).sum(-1, keepdim=True) / base.square().sum(-1, keepdim=True)
        return value - along * base

    state = latent.AdamState(complete)
    initial = deepcopy(complete.state_dict())
    latent.step(complete, state, x, y, **RATES)
    assert outside_channel_span(state.Q_m).norm() > 1e-8
    assert outside_channel_span(complete.Q - initial['Q']).norm() > 1e-8
    gain.step(constrained, gain.AdamState(constrained), x, y, **RATES)
    close(outside_channel_span(constrained.Q[..., None] * constrained.Q0), torch.zeros_like(complete.Q))


def test_legacy_initialization_keeps_original_random_draw_and_hard_read():
    warm = head()
    model = latent.Latent(warm, SPEC, 19)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        latent.PrefixRouter(warm.cond_width, experts=3, kind='linear', split=True)
        noise = torch.randn(3, *warm.Q.shape[1:], dtype=warm.Q.dtype)
    assert torch.equal(model.Q[1:], SPEC['scale'] * warm.Q + SPEC['jitter'] * noise)
    x, _ = batch()
    log_gate, logits, attention = latent.predict_all(model, x)
    rows, chosen = torch.arange(len(x)), log_gate.argmax(1)
    close(latent.evaluate(model, x), (logits[rows, chosen], attention[rows, chosen]))


@pytest.mark.parametrize(('validator', 'changes'), [
    (latent.validate_spec, {'read': 'channels'}),
    (latent.validate_spec, {'init': 'unknown'}),
    (latent.validate_spec, {'init': 'channel', 'unexpected': 0}),
    (gain.validate_spec, {'init': 'channel'}),
    (gain.validate_spec, {'read': 'channels', 'credit': 'winner'}),
    (gain.validate_spec, {'read': 'mix'}),
    (gain.validate_spec, {'read': 'channels', 'min_mass': math.inf}),
])
def test_illegal_specs(validator, changes):
    with pytest.raises(AssertionError):
        validator(dict(SPEC, **changes))


def test_oracle_gain_rejects_channels():
    with pytest.raises(AssertionError):
        gain.Gain(head(), dict(SPEC, read='channels'), 19, mode='gain_oracle')
