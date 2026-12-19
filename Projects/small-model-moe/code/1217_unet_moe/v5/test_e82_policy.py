from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e82_policy as policy
from test_e76_focus import TOKENS, one_thread, pair
from test_e77_query import query_config


GROUPS = np.array([0, 1, 2, 3, 2])


def config(method=None, focus=True):
    cfg = dict(query_config(), row_source='input', row_scope='all', row_scale=4.)
    if not focus:
        del cfg['focus']
    if method is not None:
        cfg.update(mix_credit=method, mix_extra=.05)
    return cfg


def weights(p, method):
    if method == 'policy_frequency':
        return p.new_tensor([0., 0., 1., 1., 1.]).expand_as(p)
    if method == 'policy_uncertain':
        return 1. / (1. + 256. * p)
    return torch.ones_like(p)


@pytest.mark.parametrize('method', policy.METHODS)
@pytest.mark.parametrize('has_tail', (False, True))
@pytest.mark.parametrize('extreme', (False, True))
def test_gradient_and_audit(method, has_tail, extreme):
    scores = torch.tensor([[[2., -1., .5, .25, -2.], [1., 3., -.5, 1., -3.],
                            [1., 0., -2., .7, 2.], [-1., 4., .5, 3., 1.]]])
    if extreme:
        scores = torch.tensor([[[1e8, 1e8, 0., -1000., -1001.], [3., -5., 2e4, 2e4, -2e4],
                                [0., 1., 2., 3., 4.], [-2e4, 2e4, -2e4, -2e4, -2e4]]])
    logits = scores.requires_grad_()
    y = torch.tensor([[3, 4, -100, 1]] if has_tail else [[1, 0, -100, 1]])
    keep = y != -100
    cfg = config(method)
    groups = train.credit_groups(GROUPS, logits.device, cfg)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        ce, lm, fields = train.credit_loss(logits, y, keep, groups, method, .05)
        _, _, relabeled = train.credit_loss(logits, torch.zeros_like(y), keep, groups, method, .05)
    assert ce.dtype == lm.dtype == torch.float32
    active = logits.detach()[keep].double()
    p = active.softmax(-1)
    w = weights(p, method)
    z = (p * w).sum(-1).mean()
    target = y[keep]
    one_hot = F.one_hot(target, logits.shape[-1])
    gold_weight = (w * one_hot).sum(-1)
    q_logits = active + w.log()
    q = q_logits.softmax(-1)
    n = len(target)
    expected = ((p - one_hot) + .05 * gold_weight[:, None] * (q - one_hot) / z.clamp_min(.05)) / n
    actual, = torch.autograd.grad(lm, logits)
    torch.testing.assert_close(actual[keep].double(), expected, atol=2e-8, rtol=2e-5)
    assert not actual[~keep].count_nonzero()
    positive = gold_weight > 0
    expected_raw = (gold_weight[positive] * F.cross_entropy(q_logits[positive], target[positive],
                                                           reduction='none')).sum() / (n * z.clamp_min(.05))
    torch.testing.assert_close(ce, train.masked_ce(logits, y, keep))
    torch.testing.assert_close(lm, ce + .05 * expected_raw.float())
    assert fields['ep_mass'] == relabeled['ep_mass'] == pytest.approx(float(z), abs=1e-7)
    assert fields['ep_observed'] == pytest.approx(float(gold_weight.mean()), abs=1e-7)
    assert fields['credit_count'] == int(positive.sum())
    exposure = dict(answers=n, tails=int((target >= 2).sum()))
    row = dict(fields, ce=float(ce.detach()))
    assert report.audit_credit(row, exposure, cfg, 'mix') == fields
    for bad in (dict(credit_count=n + 1), dict(ep_mass=-1.), dict(ep_multiplier=2.)):
        with pytest.raises(AssertionError):
            report.audit_credit(dict(row, **bad), exposure, cfg, 'mix')
    if method == 'policy_frequency':
        with pytest.raises(AssertionError):
            report.audit_credit(dict(row, ep_observed=.5), exposure, cfg, 'mix')
    if method == 'policy_flat':
        with pytest.raises(AssertionError):
            report.audit_credit(dict(row, ce=row['ce'] + 1.), exposure, cfg, 'mix')


@pytest.mark.parametrize('method', policy.METHODS)
def test_auxiliary_gradient_has_zero_expectation_under_factual_probabilities(method):
    logits = torch.tensor([[[.4, -.8, 2., -1., 1.]]], requires_grad=True)
    p = logits.detach().softmax(-1)[0, 0]
    cfg = config(method)
    groups = train.credit_groups(GROUPS, logits.device, cfg)
    expected = torch.zeros_like(logits)
    for label, probability in enumerate(p):
        y = torch.tensor([[label]])
        ce, lm, _ = train.credit_loss(logits, y, torch.ones_like(y, dtype=torch.bool), groups, method, .05)
        gradient, = torch.autograd.grad(lm - ce, logits)
        expected += probability * gradient
    torch.testing.assert_close(expected, torch.zeros_like(expected), atol=2e-8, rtol=0.)


def test_config_and_policy_metadata():
    train.validate_config(config())
    train.validate_config(query_config('echo'))
    for method in policy.METHODS:
        for parent in train.E70_SEEDS:
            train.validate_config(dict(config(method), lm=parent))
        cfg = config(method, focus=False)
        for gate in ('soft_detach', 'rec_match_half'):
            train.validate_config(dict(cfg, reuse_gate=gate))
        standard = {key: value for key, value in cfg.items() if key != 'reuse_gate'}
        train.validate_config(dict(standard, mode='standard', adapter_lr=0.))
        settings = policy.settings(cfg)
        assert settings['steps'] == cfg['mix'] and settings['coefficient'] == .05
        assert 'mean_i Z_i' in settings['normalization'] and 'n*M' in settings['objective']
    cfg = config('policy_uncertain')
    for options in (dict(lm='legacy'), dict(row_source='output'), dict(row_scope='tail'),
                    dict(row_scale=2.), dict(v_scale=1.), dict(qk_scale=.5), dict(ffn_execution=None),
                    dict(mix_extra=.1), dict(review_credit='within_common'), dict(ffn_velocity='fresh'),
                    dict(new_option=True), dict(reuse_gate='rec_match_half')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    for key in ('row_scale', 'mix_extra'):
        with pytest.raises(AssertionError):
            train.validate_config({name: value for name, value in cfg.items() if name != key})
    for options in (dict(teacher='echo'), dict(gain=1), dict(head=2), dict(writer='same')):
        for spec in (cfg, config()):
            with pytest.raises(AssertionError):
                train.validate_config(dict(spec, focus=dict(spec['focus'], **options)))
    legacy = query_config()
    assert report.audit_credit({}, {}, legacy, 'mix') == {}
    with pytest.raises(AssertionError):
        report.audit_credit({'ep_mass': 0.}, {}, legacy, 'review')


@pytest.mark.parametrize('method', policy.METHODS)
def test_query_focus_forward_displacement_and_review_clock(method):
    cfg = config(method)
    native = query_config()
    _, model = pair(cfg)
    _, reference = pair(native)
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 1] + [2] * (model.base.vocab - 2)), TOKENS.device, cfg)
    train.verify_tree(model.state_dict(), reference.state_dict())
    with torch.no_grad():
        train.verify_tree(model(TOKENS), reference(TOKENS))
    base_opt = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapter_opt = train.adapter_optimizer(model, cfg['adapter_lr'])
    control, control_base, control_adapter = deepcopy((model, base_opt, adapter_opt))
    clocks = [0] * model.base.depth
    weight = model.base.tok_emb.weight
    before = weight.detach().clone()
    unscaled = dict(cfg, row_scale=1.)
    with patch.object(model, 'forward', wraps=model.forward) as forward, patch.object(
            base_opt, 'step', wraps=base_opt.step) as step:
        mix = train.update(model, base_opt, adapter_opt, TOKENS, y, keep, 1, cfg, clocks, groups=groups)
        assert forward.call_count == step.call_count == 1
    reference_mix = train.update(control, control_base, control_adapter, TOKENS, y, keep, 1, unscaled,
                                 clocks.copy(), groups=groups)
    train.verify_tree(weight, before + 4. * (control.base.tok_emb.weight - before))
    train.verify_tree(base_opt.state_dict(), control_base.state_dict())
    assert mix == reference_mix and clocks == [1] * model.base.depth
    assert mix['objective'] == pytest.approx(mix['ce'] + train.BALANCE * mix['aux'] + mix['credit_weighted'])
    assert not any(mix[key] for key in train.QUERY_FIELDS)

    control, control_base, control_adapter = deepcopy((model, base_opt, adapter_opt))
    control_clocks = clocks.copy()
    review_keep = y <= 1
    with patch.object(policy, 'loss', side_effect=AssertionError('review must use native CE')):
        review = train.update(model, base_opt, adapter_opt, TOKENS, y, review_keep, 2, cfg, clocks, groups=groups)
    reference_review = train.update(control, control_base, control_adapter, TOKENS, y, review_keep, 2, native,
                                    control_clocks)
    n = int(review_keep.sum())
    credit = report.audit_credit(review, dict(answers=n, tails=0), cfg, 'review')
    assert credit['credit_denominator'] == n and all(not value for key, value in credit.items()
                                                    if key != 'credit_denominator')
    assert {key: value for key, value in review.items() if key not in credit} == reference_review
    train.verify_tree(model.state_dict(), control.state_dict())
    train.verify_tree(adapter_opt.state_dict(), control_adapter.state_dict())
    assert clocks == control_clocks == [2] * model.base.depth
    train.clock(base_opt, model.base.parameters(), 2)
    train.clock(adapter_opt, model.adapter_parameters(4), 2)
