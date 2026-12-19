from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import qk_gain as gain
import qk_latent as latent
import qk_run as run
from test_qk_core import batch, head


SPEC = dict(scale=-.3, jitter=.2, p0=.75, split=True, read='hard', credit='soft')
RATES = dict(lr_q=(0., .003, .004, .005), lr_c=.01, lr_v=.004)
SCOPES = ('qk', 'gate', 'both')


def make(cut, scope, power):
    warm = head()
    model = gain.Gain(warm, SPEC, seed=19, mode='gain')
    with torch.no_grad():
        model.A[:, 0] = torch.tensor([-1., 1.], dtype=model.A.dtype).repeat(6)
        model.B[:, 0] = 1.
        model.gate.head.weight[0].zero_()
        model.gate.head.weight[0, 0] = 2.
        model.gate.head.bias[0] = 0.
    spec = dict(SPEC, write=dict(cut=cut, scope=scope, prior_power=power))
    selected = gain.Gain(warm, spec, seed=19, mode='gain')
    selected.load_state_dict(model.state_dict(), strict=True)
    return selected, model


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize('cut', [1., .99])
def test_full_admission_with_unit_power_matches_legacy_step_exactly(cut):
    model, legacy = make(cut, 'both', 1.)
    state, old_state = gain.AdamState(model), gain.AdamState(legacy)
    x, y = batch()
    assert model.budget() == legacy.budget()
    exact(gain.evaluate(model, x), gain.evaluate(legacy, x))
    with patch.object(latent, 'predict_all', wraps=latent.predict_all) as predict:
        actual = gain.step(model, state, x, y, **RATES)
        assert predict.call_count == 1
    expected = gain.step(legacy, old_state, x, y, **RATES)
    exact(actual, expected)
    exact(model.state_dict(), legacy.state_dict())
    exact(state.state_dict(), old_state.state_dict())


@pytest.mark.parametrize('scope', SCOPES)
def test_all_excluded_preserves_protected_weights_moments_and_clocks(scope):
    model, legacy = make(.01, scope, 1.)
    x, y = batch()
    state = gain.AdamState(legacy)
    gain.step(legacy, state, x, y, **RATES)
    assert state.Q_m[1:].abs().sum() > 0 and state.K_m[1:].abs().sum() > 0
    assert state.gate_weight_m.abs().sum() > 0 and state.condition_steps.item() == 1
    model.load_state_dict(legacy.state_dict(), strict=True)
    selected_state = deepcopy(state)
    previous = {name: p.detach().clone() for name, p in latent._weights(model).items()}
    moments = deepcopy(state.state_dict())
    assert not (latent.predict_all(model, x)[0][:, 0].exp() < .01).any()
    actual = gain.step(model, selected_state, x, y.roll(1), **RATES)
    control = gain.step(legacy, state, x, y.roll(1), **RATES)
    expected = latent._weights(legacy)
    protected = set()
    if scope in ('qk', 'both'):
        protected.update(('Q', 'K'))
        exact(selected_state.qk_steps, moments['qk_steps'])
    if scope in ('gate', 'both'):
        protected.update(latent.CONDITION)
        exact(selected_state.condition_steps, moments['condition_steps'])
    for name, value in latent._weights(model).items():
        exact(value, previous[name] if name in protected else expected[name]) if name in protected or name == 'V' else None
        if name in protected or name == 'V':
            for suffix in ('_m', '_v'):
                key = name + suffix
                reference = moments[key] if name in protected else state.state_dict()[key]
                exact(selected_state.state_dict()[key], reference)
    assert not torch.equal(model.V, previous['V'])
    exact(selected_state.value_steps, state.value_steps)
    for key in ('loss', 'loads', 'gate_loads', 'gate_entropy', 'responsibility_mass'):
        exact(actual[key], control[key])
    for name in ('Q', 'K') if scope in ('qk', 'both') else ():
        assert not actual['grad_norm'][name].any() and not actual['delta_norm'][name].any()
    if scope in ('gate', 'both'):
        for name in ('A', 'B', 'gate'):
            assert not actual['grad_norm'][name].any() and not actual['delta_norm'][name].any()


def reference(model, x, y, scope, power, *, cut=.5):
    log_gate, logits, _ = latent.predict_all(model, x)
    rows = torch.arange(len(x))
    log_y = logits.log_softmax(-1)[rows[:, None], torch.arange(4), y[:, None]]
    joint = log_gate + log_y
    keep = torch.ones_like(y, dtype=torch.bool) if cut == 1 else log_gate.detach()[:, 0].exp() < cut
    posterior = joint.detach().softmax(-1)
    credit = (power * log_gate + log_y).softmax(-1).detach()
    keep_q = keep if scope in ('qk', 'both') else slice(None)
    keep_g = keep if scope in ('gate', 'both') else slice(None)
    params = latent._weights(model)
    names = ('Q', 'K', *latent.CONDITION)
    objective = -(credit[keep_q] * log_y[keep_q]).sum() / len(x)
    objective -= (credit[keep_g] * log_gate[keep_g]).sum() / len(x)
    loss = -joint.logsumexp(-1).mean()
    value, = torch.autograd.grad(loss, params['V'], retain_graph=True)
    grads = dict(zip(names, torch.autograd.grad(objective, [params[n] for n in names]), strict=True), V=value)
    return grads, posterior[keep_q].sum(0), posterior.sum(0), keep


@pytest.mark.parametrize('scope', SCOPES)
@pytest.mark.parametrize(('cut', 'saturate'), [(1., False), (.99, False), (1., True)])
def test_full_admission_with_lower_power_matches_tempered_gradients(scope, cut, saturate):
    model, legacy = make(cut, scope, .3)
    x, y = batch()
    if saturate:
        with torch.no_grad():
            model.gate.head.weight[0, 0] = 80.
        legacy.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            assert (latent.predict_all(model, x)[0][:, 0].exp() == 1).any()
    expected, load, mass, keep = reference(model, x, y, scope, .3, cut=cut)
    assert keep.all()
    state, legacy_state = gain.AdamState(model), gain.AdamState(legacy)
    with patch.object(latent, '_apply_adam', wraps=latent._apply_adam) as adam:
        with patch.object(latent, 'predict_all', wraps=latent.predict_all) as predict:
            row = gain.step(model, state, x, y, **RATES)
            assert predict.call_count == 1
        assert adam.call_count == 1
        actual, actual_load = adam.call_args.args[2:4]
        control = gain.step(legacy, legacy_state, x, y, **RATES)
        original = adam.call_args.args[2]
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    exact(actual_load, load)
    exact(row['responsibility_mass'], mass)
    for name in ('Q', 'K'):
        assert not torch.allclose(actual[name][1:], original[name][1:])
    assert not torch.allclose(actual['gate_weight'], original['gate_weight'])
    exact(actual['V'], original['V'])
    exact(model.V, legacy.V)
    exact((state.V_m, state.V_v, state.value_steps), (legacy_state.V_m, legacy_state.V_v, legacy_state.value_steps))
    for key in ('loss', 'loads', 'gate_loads', 'gate_entropy', 'responsibility_mass'):
        exact(row[key], control[key])


@pytest.mark.parametrize('scope', SCOPES)
@pytest.mark.parametrize('power', [0., .4, 1.])
def test_partial_admission_matches_detached_full_denominator_reference(scope, power):
    model, legacy = make(.5, scope, power)
    x, y = batch()
    expected, load, mass, keep = reference(model, x, y, scope, power)
    assert keep.any() and not keep.all()
    state = gain.AdamState(model)
    with patch.object(latent, '_apply_adam', wraps=latent._apply_adam) as adam:
        row, elapsed = run.update_batch(model, state, x, y, y, y.roll(1), RATES)
        assert elapsed >= 0 and adam.call_count == 1
        actual, admitted_load = adam.call_args.args[2:4]
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    torch.testing.assert_close(admitted_load, load, atol=1e-13, rtol=0)
    exact(row['responsibility_mass'], mass)
    assert int(row['loads'].sum()) == len(x)
    assert run.record_update(row, elapsed, RATES, parameters=gain.PARAMETERS)['qk_groups'] == 4
    old_state = gain.AdamState(legacy)
    gain.step(legacy, old_state, x, y, **RATES)
    exact(model.V, legacy.V)
    exact(state.V_m, old_state.V_m)
    exact(state.V_v, old_state.V_v)
    if scope in ('qk', 'both'):
        changed_y = torch.where(keep, y, (y + 1) % 4)
        untouched, _ = make(.5, scope, power)
        other, _, _, _ = reference(untouched, x, changed_y, scope, power)
        exact(tuple(expected[name] for name in ('Q', 'K')), tuple(other[name] for name in ('Q', 'K')))


@pytest.mark.parametrize('update', [dict(cut=0.), dict(cut=1.1), dict(cut=float('nan')), dict(scope='v'),
                                    dict(prior_power=-.1), dict(prior_power=1.1), dict(prior_power=float('inf'))])
def test_invalid_write_options(update):
    with pytest.raises(AssertionError):
        gain.validate_spec(dict(SPEC, write=dict(dict(cut=.5, scope='both', prior_power=1.), **update)))


@pytest.mark.parametrize('update', [dict(read='channels'), dict(credit='winner'), dict(min_mass=0.), dict(init='channel')])
def test_invalid_combined_spec(update):
    with pytest.raises(AssertionError):
        gain.validate_spec(dict(SPEC, write=dict(cut=.5, scope='both', prior_power=1.), **update))


def test_write_rejects_oracle_labels_and_nonzero_public_rate():
    model, _ = make(.5, 'both', 1.)
    state = gain.AdamState(model)
    x, y = batch()
    with pytest.raises(AssertionError):
        gain.validate_spec(model.spec, mode='gain_oracle')
    with pytest.raises(AssertionError, match='no training groups'):
        gain.step(model, state, x, y, y, **RATES)
    with pytest.raises(AssertionError, match='frozen QK slot 0'):
        gain.step(model, state, x, y, **dict(RATES, lr_q=(.001, .003, .004, .005)))
