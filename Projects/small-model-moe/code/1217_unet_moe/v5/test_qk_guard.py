from copy import deepcopy
import math

import pytest
import torch
import torch.nn.functional as F

import qk_core as core
import qk_gain as gain
import qk_latent as latent
import qk_prior as prior
import qk_run as run
from test_qk_core import batch

RATES = dict(lr_q=(.002, .003, .004, .005), lr_c=.01, lr_v=.004)
SPEC = dict(scale=.5, jitter=.1, p0=.75, split=False, read='hard', credit='soft')
PRIOR = dict(kind='causal', rate=.02, temperature=.2, coef=1.)


def same(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def fork(mode, credit, x):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        warm = core.Head(7, 5, dtype=torch.float64)
    trained, _, _ = prior.fit(x[None, :, 42:44], warm.A, warm.B, PRIOR, seed=17)
    tables = prior.condition_tables(warm.A, warm.B, trained, PRIOR)
    spec = dict(SPEC, credit=credit, read='mix' if mode == 'learned' and credit == 'soft' else 'hard')
    cfg = dict(seed=19, arm=dict(mode=mode, spec=spec, prior=PRIOR),
               condition_init_sha256=prior.condition_hash(*tables))
    model, state = run.start_arm(warm, cfg, prior_tables=tables)
    same((model.A, model.B), tables)
    return model, state, run.backend_for(mode).step


@pytest.mark.parametrize('minimum', [-.01, math.inf, -math.inf, math.nan])
@pytest.mark.parametrize('validate', [latent.validate_spec, gain.validate_spec])
def test_invalid_minimum_is_rejected(minimum, validate):
    with pytest.raises(AssertionError):
        validate(dict(SPEC, min_mass=minimum))


@pytest.mark.parametrize('mode', ['learned', 'gain'])
@pytest.mark.parametrize('credit', ['soft', 'winner'])
def test_explicit_zero_matches_legacy_step(mode, credit):
    x, y = batch()
    model, state, step = fork(mode, credit, x)
    explicit, explicit_state = deepcopy(model), deepcopy(state)
    explicit.spec['min_mass'] = 0.
    same(step(explicit, explicit_state, x, y, **RATES), step(model, state, x, y, **RATES))
    same(explicit.state_dict(), model.state_dict())
    same(explicit_state.state_dict(), state.state_dict())


def posterior_terms(model, x, y):
    log_gate, logits, _ = latent.predict_all(model, x)
    log_y = logits.log_softmax(-1).gather(-1, y[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    return log_gate, log_y


def set_gate_for_two_prompts(model):
    """Route common prompts strongly to slot 0 and rare prompts to slot 1."""
    with torch.no_grad():
        common, rare = model.A[:2] * model.B[0]
        difference = common - rare
        axis = difference / difference.square().sum()
        origin = rare @ axis
        head = model.gate.head
        head.weight.zero_()
        head.bias.zero_()
        head.weight[0].copy_(12 * axis)
        head.bias[0].copy_(-12 * origin)
        head.weight[1].copy_(-2 * axis)
        head.bias[1].copy_(2 + 2 * origin)


@pytest.mark.parametrize('mode', ['learned', 'gain'])
@pytest.mark.parametrize('credit', ['soft', 'winner'])
def test_mass_boundary_freezes_loaded_slot_and_resume_uses_preserved_moments(mode, credit):
    x, y = batch()
    model, state, step = fork(mode, credit, x)
    set_gate_for_two_prompts(model)
    x = x.clone()
    x[:, 42], x[:, 43] = 71, 83
    x[-1, 42] = 72
    rare = x.clone()
    rare[:, 42] = 72
    step(model, state, rare, y, **dict(RATES, lr_c=0., lr_v=0.))
    assert state.qk_steps[1].item() == 1
    assert state.Q_m[1].norm() > 0 and state.K_m[1].norm() > 0
    before, moments = deepcopy(model.state_dict()), deepcopy(state.state_dict())

    unguarded, control_state = deepcopy(model), deepcopy(state)
    control = step(unguarded, control_state, x, y, **RATES)
    assert control['loads'][1].item() == 1
    threshold = control['responsibility_mass'][1].item()
    assert 0. < threshold < 1.
    assert control['responsibility_mass'][0].item() > threshold
    assert control_state.qk_steps[1].item() == 2

    boundary, boundary_state = deepcopy(model), deepcopy(state)
    boundary.spec['min_mass'] = threshold
    step(boundary, boundary_state, x, y, **RATES)
    for name in ('Q', 'K'):
        same(boundary.state_dict()[name][1], unguarded.state_dict()[name][1])
        for suffix in ('_m', '_v'):
            key = name + suffix
            same(boundary_state.state_dict()[key][1], control_state.state_dict()[key][1])
    same(boundary_state.qk_steps[1], control_state.qk_steps[1])

    model.spec['min_mass'] = math.nextafter(threshold, math.inf)
    guarded = step(model, state, x, y, **RATES)
    for key in ('loss', 'grad_norm', 'loads', 'gate_loads', 'responsibility_mass', 'gate_entropy'):
        same(guarded[key], control[key])
    blocked = control['responsibility_mass'] < model.spec['min_mass']
    assert blocked[1] and not blocked[0]
    same(state.qk_steps[blocked], moments['qk_steps'][blocked])
    same(state.qk_steps[~blocked], control_state.qk_steps[~blocked])
    for name in ('Q', 'K'):
        same(model.state_dict()[name][blocked], before[name][blocked])
        same(model.state_dict()[name][~blocked], unguarded.state_dict()[name][~blocked])
        same(guarded['delta_norm'][name][blocked], torch.zeros_like(guarded['delta_norm'][name][blocked]))
        for suffix in ('_m', '_v'):
            key = name + suffix
            same(state.state_dict()[key][blocked], moments[key][blocked])
            same(state.state_dict()[key][~blocked], control_state.state_dict()[key][~blocked])
    for key, value in model.state_dict().items():
        if key not in ('Q', 'K'):
            same(value, unguarded.state_dict()[key])
    qk_state = {'qk_steps', 'Q_m', 'Q_v', 'K_m', 'K_v'}
    for key, value in state.state_dict().items():
        if key not in qk_state:
            same(value, control_state.state_dict()[key])

    log_gate, log_y = posterior_terms(model, rare, y)
    joint = log_gate + log_y
    responsibility = joint.detach().softmax(1)
    assert responsibility[:, 1].sum().item() >= model.spec['min_mass']
    credit_weights = responsibility if credit == 'soft' else F.one_hot(responsibility.argmax(1), 4).to(log_y.dtype)
    assert credit_weights[:, 1].sum() > 0
    grad = torch.autograd.grad(-(credit_weights * log_y).sum(1).mean(), (model.Q, model.K))
    beta1, beta2 = core.BETAS
    clock = state.qk_steps[1].item() + 1
    expected = {}
    for name, derivative in zip(('Q', 'K'), grad, strict=True):
        first = beta1 * getattr(state, name + '_m')[1] + (1 - beta1) * derivative[1]
        second = beta2 * getattr(state, name + '_v')[1] + (1 - beta2) * derivative[1].square()
        offset = RATES['lr_q'][1] * (first / (1 - beta1**clock)) / ((second / (1 - beta2**clock)).sqrt() + core.EPS)
        expected[name] = getattr(model, name)[1].detach() - offset, first, second
    step(model, state, rare, y, **RATES)
    assert state.qk_steps[1].item() == clock
    for name, wanted in expected.items():
        actual = getattr(model, name)[1], getattr(state, name + '_m')[1], getattr(state, name + '_v')[1]
        torch.testing.assert_close(actual, wanted, atol=1e-13, rtol=1e-12)
