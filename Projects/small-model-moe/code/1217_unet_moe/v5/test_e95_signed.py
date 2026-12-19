from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import e1_train as train
import e32_sparse as sparse
import e4_profile as profile
import e95_signed as signed
from test_e76_focus import TOKENS, one_thread, pair
from test_e82_policy import config as policy_config


def config(method):
    return dict(policy_config('policy_frequency'), mix=1024, review=64,
                eval_steps=[0, 1024, 1088], query_basis=method)


@pytest.mark.parametrize('method', signed.METHODS)
def test_formula_equal_norm_and_finite_gradients(method):
    logits = torch.tensor([-1000., -100., -4., -1., 0., 1., 4., 100., 1000.], requires_grad=True)
    g = logits.sigmoid()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        a0, a1 = signed.coefficients(logits, g, method)
    assert a0.dtype == a1.dtype == torch.float32
    torch.testing.assert_close(a0.square() + a1.square(), (1. - g).square() + g.square(), atol=2e-7, rtol=0.)
    torch.testing.assert_close(a0, a0.flip(0), atol=0., rtol=0.)
    if method == 'rotate':
        native = torch.stack((1. - g, g), dim=-1)
        basis = torch.tensor([[1., -1.], [1., 1.]]) / np.sqrt(2.)
        torch.testing.assert_close(native @ basis, torch.stack((a0, a1), dim=-1))
    else:
        p = logits[2:-2].double().sigmoid()
        torch.testing.assert_close(a0[2:-2].double(), (2. * p * (1. - p)).sqrt(), atol=1e-7, rtol=0.)
        expected = 2. * g - 1.
        torch.testing.assert_close(a1, expected if method == 'signed' else expected.abs(), atol=0., rtol=0.)
    sign = 1 if method == 'absolute' else -1
    torch.testing.assert_close(a1, sign * a1.flip(0), atol=2e-7, rtol=0.)
    grad, = torch.autograd.grad((a0 + a1).sum(), logits)
    assert grad.isfinite().all() and grad[3:6].count_nonzero()


@pytest.mark.parametrize('method', signed.METHODS)
def test_sample_statistics_and_audit(method):
    x = torch.tensor([[2, 3, 2, 4, 5, 2], [2, 3, 3, 2, 4, 2]])
    y = torch.tensor([[3, 2, 3, 2, 1, 4], [3, 3, 2, 3, 5, 4]])
    keep = torch.ones_like(y, dtype=torch.bool)
    common = torch.arange(6) < 2
    logits = torch.tensor([[-5., .9, 5., 2., 0., -2.], [-5., 0., 2., 4., 3., -3.]])
    g = logits.sigmoid()
    a0, a1 = signed.coefficients(logits, g, method)
    fields = signed.diagnostics((g, a0, a1), x, y, keep, common, train.echo_mask(x, y))
    groups = {name: [] for name in signed.GROUPS}
    for doc, (row, labels) in enumerate(zip(x.tolist(), y.tolist(), strict=True)):
        for pos, target in enumerate(labels):
            if common[target]:
                continue
            prefix = row[:pos + 1]
            if target not in prefix:
                group = 'a'
            elif (prefix[-1], target) in zip(prefix[:-1], prefix[1:]):
                group = 'c'
            else:
                group = 'b'
            groups[group].append((a0[doc, pos].item(), a1[doc, pos].item()))
    for group, values in groups.items():
        assert fields[f'qb_{group}_n'] == len(values) > 0
        assert [fields[f'qb_{group}_{axis}'] for axis in ('a0', 'a1')] == pytest.approx(np.mean(values, axis=0))
    dots = [a * c + b * d for a, b in groups['a'] for c, d in groups['c']]
    assert fields['qb_ac_dot'] == pytest.approx(np.mean(dots), abs=1e-7)
    assert fields['qb_ac_negative'] == pytest.approx(np.mean(np.array(dots) < 0.))
    tails = sum(map(len, groups.values()))
    assert signed.audit(fields, config(method), 1, tails) == fields
    with pytest.raises(AssertionError):
        signed.audit(dict(fields, qb_ac_dot=fields['qb_ac_dot'] + .01), config(method), 1, tails)
    zeros = dict.fromkeys(signed.FIELDS, 0)
    assert signed.audit(zeros, config(method), 2, tails) == zeros
    assert signed.audit(zeros, config(method), 1025, 0) == zeros
    empty = signed.diagnostics((g, a0, a1), x, y, keep, torch.ones_like(common), train.echo_mask(x, y))
    assert empty == dict(zeros, qb_sample=1, qb_max_norm_sq_error=fields['qb_max_norm_sq_error'])


@pytest.mark.parametrize('method', signed.METHODS)
def test_config_model_causality_and_checkpoint(method):
    cfg = config(method)
    train.validate_config(cfg)
    for wrong in (dict(lm='e70b'), dict(mix=512), dict(v_scale=1.), dict(q_fallback='ce'),
                  dict(detail_write='pc'), dict(credit_path='body'), dict(ffn_split='plain'),
                  dict(focus=dict(cfg['focus'], teacher='echo')), dict(query_basis='other')):
        with pytest.raises(AssertionError):
            train.validate_config(cfg | wrong)
    native_cfg = {key: value for key, value in cfg.items() if key != 'query_basis'}
    _, native = pair(native_cfg)
    _, model = pair(cfg)
    native.eval()
    model.eval()
    train.verify_tree(model.state_dict(), native.state_dict())
    assert train.parameter_budget(model) == train.parameter_budget(native)
    focus = model.adapters[4].focus
    with torch.no_grad():
        train.verify_tree(model(TOKENS), native(TOKENS))
        focus.projection.weight.copy_(torch.arange(focus.projection.weight.numel()).reshape_as(focus.projection.weight) * .02)
        focus.b.fill_(.4)
        full = sparse.forward(model, TOKENS, cache=())
        changed = TOKENS.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % model.base.vocab
        torch.testing.assert_close(model(changed)['logits'][:, :3], full['logits'][:, :3])
        current = sparse.forward(model, TOKENS[:, :2], cache=())
        parts = [current['logits']]
        for i in range(2, TOKENS.shape[1]):
            current = sparse.forward(model, TOKENS[:, i:i + 1], cache=current['cache'])
            parts.append(current['logits'])
        torch.testing.assert_close(torch.cat(parts, 1), full['logits'], atol=2e-6, rtol=2e-5)
        _, restored = pair(cfg)
        restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
        train.verify_tree(restored.eval()(TOKENS), model(TOKENS))
    assert focus._basis_capture is None


def test_sampled_update_cost_and_review():
    cfg = config('signed')
    _, model = pair(cfg)
    base = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    clocks = [0] * model.base.depth
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 1] + [2] * (model.base.vocab - 2)), y.device, cfg)
    control, control_base, control_adapters = deepcopy((model, base, adapters))
    with FlopCounterMode(display=False) as sampled_cost:
        first = train.update(model, base, adapters, TOKENS, y, keep, 1, cfg, clocks, groups=groups)
    control_clocks = [0] * model.base.depth
    with FlopCounterMode(display=False) as ordinary_cost:
        ordinary = train.update(control, control_base, control_adapters, TOKENS, y, keep, 2, cfg,
                                control_clocks, groups=groups)
    assert sampled_cost.get_total_flops() == ordinary_cost.get_total_flops()
    assert first['qb_sample'] == 1 and not any(ordinary[key] for key in signed.FIELDS)
    train.verify_tree(model.state_dict(), control.state_dict())
    train.verify_tree(base.state_dict(), control_base.state_dict())
    train.verify_tree(adapters.state_dict(), control_adapters.state_dict())
    review = train.update(model, base, adapters, TOKENS, y, y < 2, 1025, cfg, clocks, groups=groups)
    assert signed.audit(review, cfg, 1025, 0) == dict.fromkeys(signed.FIELDS, 0)
    assert model.adapters[4].focus._basis_capture is None
    trace = [dict(step=step, phase='mix' if step <= 1024 else 'review', probe_layer='',
                  qb_sample=int(signed.sampled(cfg, step))) for step in range(1, 1089)]
    assert sum(row['qb_sample'] for row in trace) == 32
    assert profile.sample_steps(trace, cfg, 6) == ({(-1, True): 1, (-1, False): 1025}, {1, 1025})
