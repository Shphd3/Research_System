from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_train as train
import e4_profile as profile
import e82_policy as policy
import e89_credit as credit
from test_e76_focus import TOKENS, one_thread, pair
from test_e82_policy import config as policy_config


@pytest.mark.parametrize('path', credit.PATHS)
@pytest.mark.parametrize('bf16', (False, True))
@pytest.mark.parametrize('has_tail', (False, True))
def test_conditional_adjoint(path, bf16, has_tail):
    hidden = (torch.arange(24).reshape(3, 2, 4).transpose(0, 1).float() / 16).requires_grad_()
    weight = ((torch.arange(20).reshape(5, 4) % 7).float() / 8).requires_grad_()
    labels = torch.tensor([[4, -100, 0], [2, -100, 4]]) if has_tail else torch.tensor([[1, -100, 0], [1, -100, 0]])
    rows = labels.flatten().ne(-100).nonzero(as_tuple=True)[0]
    common = torch.tensor([True, True, False, True, False])
    tail = (~common).nonzero(as_tuple=True)[0]
    groups = common, common.nonzero(as_tuple=True)[0], tail
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        logits = F.linear(hidden, weight)
        args = (logits, labels, rows, groups, 'policy_frequency', .05)
        ce, lm, fields = policy.loss(*args, adjoint=(hidden, weight, path))
        base_ce, base_lm, base_fields = policy.loss(*args)
    train.verify_tree((ce, lm, fields), (base_ce, base_lm, base_fields))
    train.verify_tree(torch.autograd.grad(ce, (hidden, weight), retain_graph=True),
                      torch.autograd.grad(base_ce, (hidden, weight), retain_graph=True))
    base = torch.autograd.grad(base_ce, (hidden, weight), retain_graph=True)
    actual = torch.autograd.grad(lm, (hidden, weight, logits), retain_graph=True)
    torch.testing.assert_close(actual[2], torch.autograd.grad(base_ce, logits, retain_graph=True)[0], atol=0, rtol=0)
    if not has_tail:
        train.verify_tree(actual[:2], base)
        return
    positions = rows[~common[labels.flatten()[rows]]]
    factual = logits.detach().flatten(0, 1)[positions[:, None], tail].float().requires_grad_()
    target = torch.searchsorted(tail, labels.flatten()[positions])
    denominator = rows.numel() * fields[2].clamp_min(policy.MASS_FLOOR)
    extra = .05 * (F.cross_entropy(factual, target, reduction='sum') / denominator)
    delta, = torch.autograd.grad(extra, factual)
    h = hidden.flatten(0, 1)[positions].detach().to(logits.dtype).requires_grad_()
    w = weight[tail].detach().to(logits.dtype).requires_grad_()
    ref_h = h.detach() if path == 'head' else h
    ref_w = w.detach() if path == 'body' else w
    grad_h, grad_w = torch.autograd.grad(F.linear(ref_h, ref_w), (h, w), delta.to(logits.dtype), allow_unused=True)
    expected_h, expected_w = torch.zeros_like(hidden.contiguous()), torch.zeros_like(weight)
    if grad_h is not None:
        expected_h.flatten(0, 1)[positions] = grad_h.float()
    if grad_w is not None:
        expected_w[tail] = grad_w.float()
    torch.testing.assert_close(actual[0], base[0] + expected_h)
    torch.testing.assert_close(actual[1], base[1] + expected_w)


def test_config_scope():
    for path in credit.PATHS:
        train.validate_config(dict(policy_config('policy_frequency'), credit_path=path))
        for rule in ('soft_detach', 'rec_match_half'):
            cfg = policy_config('policy_frequency', focus=False)
            train.validate_config(dict(cfg, reuse_gate=rule, credit_path=path))
        del cfg['reuse_gate']
        train.validate_config(dict(cfg, mode='standard', adapter_lr=0., credit_path=path))
    cfg = dict(policy_config('policy_frequency'), credit_path='head')
    for extra in (dict(credit_path=None), dict(ffn_split='prefix'), dict(mix_credit='policy_flat'),
                  dict(review_credit='within_common'), dict(row_scale=1.), dict(head_write={})):
        with pytest.raises(AssertionError):
            train.validate_config(cfg | extra)


def test_update_capture_and_review(one_thread):
    control_cfg = policy_config('policy_frequency')
    cfg = dict(control_cfg, credit_path='head')
    _, model = pair(cfg)
    base = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 1] + [2] * (model.base.vocab - 2)), y.device, cfg)
    gates = [0] * model.base.depth
    with patch.object(model.base.lm_head, 'forward', wraps=model.base.lm_head.forward) as forward:
        mix = train.update(model, base, adapters, TOKENS, y, keep, 1, cfg, gates, groups=groups)
        assert forward.call_count == 1
    assert mix['credit_count'] == int((y >= 2).sum()) > 0
    assert mix[credit.WIDTH_FIELD] == groups[2].numel()
    reference, ref_base, ref_adapters = deepcopy((model, base, adapters))
    review_step = cfg['mix'] + 1
    with patch.object(credit, 'capture', side_effect=AssertionError('review must skip capture')):
        actual = train.update(model, base, adapters, TOKENS, y, y < 2, review_step, cfg, gates.copy(), groups=groups)
    expected = train.update(reference, ref_base, ref_adapters, TOKENS, y, y < 2, review_step,
                            control_cfg, gates.copy(), groups=groups)
    assert actual.pop(credit.WIDTH_FIELD) == 0 and actual == expected
    train.verify_tree(model.state_dict(), reference.state_dict())
    train.verify_tree(base.state_dict(), ref_base.state_dict())
    train.verify_tree(adapters.state_dict(), ref_adapters.state_dict())


def test_checkpoint_progress_matches_training_tree_order():
    totals = dict.fromkeys(profile.report.COUNTERS, 0)
    progress = dict(step=1, **totals, base_steps=train.PARENT_STEPS + 1, adapter_steps=[1, 1],
                    probe_by_layer=[dict.fromkeys(train.PROBE_COUNTS, 0) for _ in range(2)],
                    update_cuda_seconds=.125, update_wall_seconds=.25)
    cumulative = [None, {key: value for key, value in progress.items() if key != 'probe_by_layer'}]
    got = profile.mix_checkpoint_progress(cumulative, [{'es_enabled': '1'}], 1, 2)
    train.verify_tree(got, progress)


def test_profile_samples_and_cost_use_actual_rectangle():
    cfg = dict(mode='continuous', mix=2, credit_path='both')
    trace = [dict(step=i, phase='mix' if i <= 2 else 'review', probe_layer='', probe_admitted='0',
                  credit_count=n, inputs=8, answers=8, step_cuda_seconds=1., step_wall_seconds=2.,
                  e89_tail_width=5 if n else 0) for i, n in enumerate((2, 3, 0), 1)]
    classes, sampled = profile.sample_steps(trace, cfg, 6)
    assert sampled == {1, 3}
    assert profile.credit_matrix_flops(trace[0], dict(cfg, credit_path='head'), 4) == 80
    profiles = {1: dict(matrix_attention_flops=1160, e89_credit_matrix_flops=160),
                3: dict(matrix_attention_flops=900, e89_credit_matrix_flops=0)}
    rows = list(profile.budget_rows('fixture', trace, classes, profiles, cfg=cfg, dim=4))
    assert [row['update_flops'] for row in rows] == [1160, 1240, 900]
    assert [row['e89_credit_matrix_flops'] for row in rows] == [160, 240, 0]
