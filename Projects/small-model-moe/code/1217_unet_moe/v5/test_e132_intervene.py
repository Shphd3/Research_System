import numpy as np
import pytest
import torch

import e132_intervene as run


def arm(lr=.002):
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 2, bias=False)
    weight = model.lm_head.weight
    with torch.no_grad():
        weight.fill_(1.)
    opt = torch.optim.AdamW([weight], lr=torch.tensor(lr), betas=run.optimizer.BETAS)
    opt.param_groups[0]['scale'] = 1.
    opt.state[weight].update(step=torch.tensor(2048.), exp_avg=torch.full_like(weight, .2),
                             exp_avg_sq=torch.full_like(weight, .4))
    return model, opt, weight, opt.state[weight]


@torch.no_grad()
def native_pulse(model, opt, pulse, *, lr):
    weight = model.lm_head.weight
    state = opt.state[weight]
    opt.param_groups[0]['lr'].fill_(lr)
    weight.grad = torch.full_like(weight, .3)
    state['step'].add_(1)
    state['exp_avg'].fill_(.25)
    state['exp_avg_sq'].mul_(.95).add_(weight.grad.square(), alpha=.05)
    weight.add_(.5)
    return pulse


@pytest.mark.parametrize('mode,gain', [('native', 1.), ('scale', 2.), ('beta', .98)])
def test_pulse_uses_post_step_moment_and_pre_step_variance(mode, gain):
    model, opt, weight, state = arm()
    receipt = {'arm': 'skip'}
    apply = run.pulse_update(native_pulse, mode, gain)
    assert apply(model, opt, receipt, lr=.01) is receipt
    native_v = .95 * .4 + .05 * .3 ** 2
    new_v = gain * .4 + (1 - gain) * .3 ** 2 if mode == 'beta' else native_v
    native = -.01 * .25 / (native_v ** .5 + 1e-8)
    desired = -.01 * .25 / (new_v ** .5 + 1e-8)
    if mode == 'scale':
        desired *= gain
    torch.testing.assert_close(weight, torch.full_like(weight, 1.5 + desired - native))
    torch.testing.assert_close(state['exp_avg_sq'], torch.full_like(weight, new_v))
    assert state['step'] == 2049


@pytest.mark.parametrize('delay', [0, 2])
def test_first_eligible_review_step_and_arm_local_lr(monkeypatch, delay):
    base = run.base
    common = base.review.common
    calls = []

    @torch.no_grad()
    def native(cfg, model, opt, x, y, lr, guard=None):
        opt.state[model.lm_head.weight]['step'].add_(1)
        return y

    def original_factory(mode):
        assert mode == 'mixed'
        return native

    def continue_arm(out, context, model, opt, bundle, active, tail, plan, name, record):
        step = common.iteration_for('mixed')
        assert common.iteration_for('mixed') is step
        calls.append(step)
        weight = model.lm_head.weight
        state = opt.state[weight]
        before = weight.detach().clone()
        for _ in range(delay):
            assert step(None, model, opt, None, name, None) == name
            assert torch.equal(weight, before)
        step(None, model, opt, None, name, None)
        assert state['step'] == 2050 + delay
        rate = opt.param_groups[0]['lr']
        expected = before - rate * state['exp_avg'] / (state['exp_avg_sq'].sqrt() + 1e-8)
        torch.testing.assert_close(weight, expected)
        return name

    monkeypatch.setattr(common, 'iteration_for', original_factory)
    monkeypatch.setattr(base, 'continue_arm', continue_arm)
    original = base.ARMS, base.prepare.open_prepared, base.pulse.native.apply_pulse, base.snapshot_code, run.u.seal
    policy = run.options('e115', 'native', 'scale', 1., 2., delay)
    with pytest.raises(RuntimeError, match='probe'):
        with run.patched_engine('e115', policy, True):
            assert base.ARMS == ('X', 'Y', 'skip')
            assert base.pulse.VARIANTS == run.e115.VARIANTS
            for i, name in enumerate(base.ARMS, 1):
                model, opt, _, state = arm(lr=.004 * i)
                state['step'].fill_(2049)
                assert base.continue_arm(None, {}, model, opt, None, None, None, None, name, {}) == name
                assert common.iteration_for is original_factory
            raise RuntimeError('probe')
    assert len(set(calls)) == 3
    assert (base.ARMS, base.prepare.open_prepared, base.pulse.native.apply_pulse, base.snapshot_code, run.u.seal) == original
    assert base.continue_arm is continue_arm


def test_beta_review_continues_pulse_variance_at_k1():
    model, opt, weight, state = arm()
    beta = .98
    run.pulse_update(native_pulse, 'beta', beta)(model, opt, {'arm': 'X'}, lr=.002)
    previous = state['exp_avg_sq'].clone()

    def native(cfg, model, opt, x, y, lr, guard=None):
        return native_pulse(model, opt, y, lr=lr)

    review = run.review_update(native, 'beta', beta, 0)
    review(None, model, opt, None, 'step', .002)
    assert state['step'] == 2050
    torch.testing.assert_close(state['exp_avg_sq'], beta * previous + (1. - beta) * weight.grad.square())


@pytest.mark.parametrize('changes', [dict(pairs='other'), dict(pulse_gain=2.), dict(delay=-1), dict(delay=2049),
                                     dict(after='scale', gain=float('inf')), dict(after='floor', gain=0.),
                                     dict(pulse='beta', pulse_gain=.98),
                                     dict(pulse='beta', after='beta', pulse_gain=.98, gain=.99),
                                     dict(pulse='beta', after='beta', pulse_gain=.98, gain=.98, delay=1),
                                     dict(pulse='beta', after='beta', pulse_gain=1., gain=1.)])
def test_invalid_options(changes):
    args = dict(pairs='e120', pulse='native', after='native', pulse_gain=1., gain=1., delay=0)
    with pytest.raises(AssertionError):
        run.options(**dict(args, **changes))


def panel():
    n, main = run.e120.TOTAL_LIMIT, run.e120.MAIN_LIMIT
    prefixes = np.zeros((n, 2, 2, 4), dtype=np.uint16)
    prefixes[..., -2] = [11, 12]
    prefixes[..., -1] = 13
    cross = prefixes[:, 1].copy()
    cross[..., -2] = [12, 11]
    return dict(prefixes=prefixes, b_cross=cross, fixed_last=np.arange(n) < main,
                cue_bpe_width=np.full((n, 2), 2))


@pytest.mark.parametrize('bad', ['mask', 'width', 'last', 'penultimate', 'prefix', 'unmatched_last'])
def test_fixed_last_panel_requires_exact_swap(bad):
    data = panel()
    assert run.fixed_last_indices(data) == list(range(64))
    if bad == 'mask':
        data['fixed_last'][0] = False
    elif bad == 'width':
        data['cue_bpe_width'][0, 0] = 3
    elif bad == 'unmatched_last':
        data['prefixes'][0, 1, 0, -1] += 1
        data['b_cross'][0, 0, -1] += 1
    else:
        position = {'last': -1, 'penultimate': -2, 'prefix': 0}[bad]
        data['b_cross'][0, 0, position] += 1
    with pytest.raises(AssertionError):
        run.fixed_last_indices(data)


def test_fixed_last_summary_preserves_full_panel(tmp_path):
    group = np.arange(256)[None, None, :, None]
    original = np.broadcast_to(group + 1, (1, 1, 256, 2))
    crossed = 1 - group + np.zeros_like(original)
    np.savez(tmp_path / 'contrasts.npz', D_B=original, D_B_cross=crossed, metric_names=['nll'])
    row = dict(local=1, step=2050, tokens=123, metrics={'nll': {'long_context': 1.}})
    run.u.save(tmp_path / 'summary.json', dict(estimates=[row], denominator=dict(groups=256)))
    indices = run.fixed_last_indices(panel())
    run.add_fixed_last_summary(tmp_path, indices)
    saved = run.u.read(tmp_path / 'summary.json')
    assert saved['estimates'] == [row] and saved['denominator'] == {'groups': 256}
    fixed = saved['fixed_last']
    assert fixed['group_indices'] == indices and fixed['sites'] == 128
    assert fixed['estimates'][0]['metrics']['nll'] == dict(D_B=32.5, D_B_cross=-30.5, swap_even=1., swap_odd=31.5)
