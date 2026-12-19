from copy import deepcopy
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_report as report
import e1_train as train
from test_e4_path import base_model, one_thread
from test_e5_objective import config
from test_e12_content import config as content_config


METHODS = ('first_tail', 'first_choice')
VOCAB_GROUPS = np.array([0, 1, 2, 3, 2])
X = torch.tensor([[2, 2, 3, 4], [4, 0, 2, 3]])
Y = torch.tensor([[3, 2, 4, -100], [2, 1, 2, 3]])
KEEP = Y.ne(-100)


@pytest.mark.parametrize('method', METHODS)
def test_first_credit_matches_hand_loss_and_gradient(method):
    masses = torch.tensor([2., 3., 5., 7., 11.])
    logits = masses.log().expand(*Y.shape, len(masses)).clone().requires_grad_()
    cfg = dict(config(), mix_credit=method, mix_extra=.7)
    groups = train.credit_groups(VOCAB_GROUPS, X.device, cfg)
    ce, lm, fields = train.credit_loss(logits, Y, KEEP, groups, method, .7, x=X)
    candidate_sets = ((2, 3, 4),) * 3 if method == 'first_tail' else ((3, 4), (4,), (2, 3))
    gradient = torch.zeros_like(logits)
    expected = 0.
    for (doc, pos, target), candidates in zip(((0, 0, 3), (0, 2, 4), (1, 0, 2)), candidate_sets, strict=True):
        mass = masses[list(candidates)]
        expected += math.log(float(mass.sum() / masses[target])) / 7
        gradient[doc, pos, list(candidates)] = mass / mass.sum()
        gradient[doc, pos, target] -= 1.
    assert fields['credit_denominator'] == 7 and fields['credit_count'] == 3
    assert fields['credit_raw'] == pytest.approx(expected)
    torch.testing.assert_close(ce, train.masked_ce(logits, Y, KEEP), rtol=0., atol=0.)
    torch.testing.assert_close(lm, ce + .7 * expected)
    extra, = torch.autograd.grad(lm - ce, logits, retain_graph=True)
    torch.testing.assert_close(extra, gradient * (.7 / 7))
    native, = torch.autograd.grad(ce, logits)
    assert native[0, 0, 2] > 0 and native[0, 0, 0] > 0
    if method == 'first_choice':
        assert extra[0, 0, 2] == 0.
    else:
        assert extra[0, 0, 2] > 0.
    assert not extra[0, 1].any() and not extra[1, 2:].any()

    batch = tuple(value.numpy() for value in (X, Y, KEEP)) + (VOCAB_GROUPS,)
    exposure = dict(answers=7, tails=6)
    assert report.audit_credit(fields, exposure, cfg, 'mix', batch=batch) == fields
    with pytest.raises(AssertionError):
        report.audit_credit(dict(fields, credit_count=6), exposure, cfg, 'mix', batch=batch)


@pytest.mark.parametrize('method', METHODS)
def test_future_and_other_documents_cannot_change_first_credit(method):
    x = torch.tensor([[2, 2, 2], [0, 0, 0]])
    changed = torch.tensor([[2, 3, 4], [3, 4, 3]])
    y = torch.tensor([[3, -100, -100], [-100, -100, -100]])
    keep = y.ne(-100)
    # Large common logits must not affect normalization over the tail subset.
    logits = torch.tensor([1e8, 1e8, 0., -1000., -1000.]).expand(2, 3, 5).clone().requires_grad_()
    groups = train.credit_groups(VOCAB_GROUPS, x.device, dict(mix_credit=method))
    ce, lm, fields = train.credit_loss(logits, y, keep, groups, method, .5, x=x)
    other_ce, other_lm, other_fields = train.credit_loss(logits, y, keep, groups, method, .5, x=changed)
    assert fields == other_fields and fields['credit_count'] == 1
    assert fields['credit_raw'] == pytest.approx(math.log(2.) if method == 'first_choice' else 1000.)
    torch.testing.assert_close(ce, other_ce, rtol=0., atol=0.)
    torch.testing.assert_close(lm, other_lm, rtol=0., atol=0.)


@pytest.mark.parametrize('method', METHODS)
def test_no_first_targets_returns_the_native_ce_and_gradient(method):
    x = torch.tensor([[2, 2, 0]])
    y = torch.tensor([[2, 0, 4]])
    keep = torch.tensor([[True, True, False]])
    logits = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5).requires_grad_()
    groups = train.credit_groups(VOCAB_GROUPS, x.device, dict(mix_credit=method))
    ce, lm, fields = train.credit_loss(logits, y, keep, groups, method, .5, x=x)
    assert lm is ce
    assert fields == dict(credit_raw=0., credit_coefficient=.5, credit_weighted=0.,
                          credit_count=0, credit_denominator=2)
    actual, = torch.autograd.grad(lm, logits)
    native, = torch.autograd.grad(train.masked_ce(logits, y, keep), logits)
    torch.testing.assert_close(actual, native, rtol=0., atol=0.)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('side', (None, 'source_content', 'read_content'))
def test_real_update_keeps_model_start_and_native_review(method, side):
    baseline = config() if side is None else content_config('split', side)
    cfg = dict(baseline, mix_credit=method, mix_extra=.5)
    train.validate_config(cfg)
    base = base_model()
    model = train.build_model(deepcopy(base), cfg)
    reference = train.build_model(deepcopy(base), baseline)
    train.verify_tree(model.state_dict(), reference.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(model(X)['logits'], reference(X)['logits'], rtol=0., atol=0.)
    optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    gates = [] if adapters is None else [0] * base.depth
    banks = None if adapters is None else gates.copy()
    vocab_groups = np.array([0, 1] + [2] * (base.vocab - 2))
    groups = train.credit_groups(vocab_groups, X.device, cfg)
    with (patch.object(model, 'forward', wraps=model.forward) as forward,
          patch.object(optimizer, 'step', wraps=optimizer.step) as step):
        mixed = train.update(model, optimizer, adapters, X, Y, KEEP, 1, cfg, gates, banks, groups=groups)
        assert forward.call_count == step.call_count == 1
        assert mixed['credit_count'] == 3 and mixed['credit_denominator'] == 7
        assert mixed['probe_sites'] == 0 and mixed['credit_weighted'] > 0.
        assert mixed['objective'] == pytest.approx(mixed['ce'] + train.BALANCE * mixed['aux'] + mixed['credit_weighted'])
        review_keep = KEEP & (Y <= 1)
        reviewed = train.update(model, optimizer, adapters, X, Y, review_keep, 2, cfg, gates, banks, groups=groups)
        assert forward.call_count == step.call_count == 2
    assert reviewed['objective'] == pytest.approx(reviewed['ce'] + train.BALANCE * reviewed['aux'])
    assert report.audit_credit(reviewed, dict(answers=1, tails=0), cfg, 'review') == dict(
        credit_raw=0., credit_coefficient=0., credit_weighted=0., credit_count=0, credit_denominator=1)
    train.clock(optimizer, model.base.parameters(), 2)


def test_new_credit_requires_coefficient_and_preserves_combination_limits():
    train.validate_config(dict(config(), corpus='dclm_e2e', train_start=303970, test_start=566114,
                               mix_credit='first_choice', mix_extra=.5))
    for options in (dict(mix_credit='first_choice'), dict(mix_credit='first_tail', mix_extra=0.),
                    dict(mode='split', mix_credit='first_choice', mix_extra=.5),
                    dict(task_method='aligned', task_coefficient=.5, mix_credit='first_choice', mix_extra=.5)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(config(), **options))
    for side in ('source_content', 'read_content'):
        cfg = content_config('continuous', side)
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, mix_credit='within_tail', mix_extra=.5))
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, mix_credit='first_choice', mix_extra=.5, review_credit='within_common'))
