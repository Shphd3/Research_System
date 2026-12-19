import math

import pytest
import torch

import e1_report as report
import e1_train as train
from test_e15_credit import KEEP, VOCAB_GROUPS, X, Y
from test_e5_objective import config


METHODS = ('first_raw', 'first_ready', 'first_unready', 'first_rotate')
SITES = ((0, 0), (0, 2), (1, 0))


@pytest.mark.parametrize('site', ('ffn_proxy', 'ffn_gain'))
def test_e22_routes_accept_e23_credit(site):
    for method in METHODS:
        train.validate_config(dict(config(), mode='continuous', reuse_gate=site,
                                   mix_credit=method, mix_extra=.5))


def example_logits():
    masses = torch.ones(*Y.shape, len(VOCAB_GROUPS))
    masses[0, 0] = torch.tensor([12., 10., 2., 3., 5.])
    masses[0, 2] = torch.tensor([2., 3., 13., 4., 8.])
    masses[1, 0] = torch.tensor([3., 8., 6., 2., 7.])
    return masses.log()


def credit(logits, method, *, x=X, y=Y, keep=KEEP):
    groups = train.credit_groups(VOCAB_GROUPS, logits.device, dict(mix_credit=method))
    return train.credit_loss(logits, y, keep, groups, method, .5, x=x)


def extra_gradient(logits, method, **inputs):
    ce, loss, fields = credit(logits, method, **inputs)
    grad, = torch.autograd.grad(loss - ce, logits)
    return grad, fields


@pytest.mark.parametrize('method', METHODS)
def test_hand_loss_and_gradient(method):
    logits = example_logits().requires_grad_()
    masses = logits.detach().exp()
    candidates = list(range(len(VOCAB_GROUPS))) if method == 'first_raw' else [2, 3, 4]
    tail_mass = torch.stack([masses[d, t, 2:].sum() / masses[d, t].sum() for d, t in SITES])
    if method == 'first_raw':
        weights = torch.ones(3)
    else:
        score = 1. - tail_mass if method == 'first_unready' else tail_mass
        weights = (score + .1) / (score + .1).mean()
        if method == 'first_rotate':
            weights = weights[[2, 0, 1]]
    expected = 0.
    gradient = torch.zeros_like(logits)
    for (doc, pos), weight in zip(SITES, weights, strict=True):
        gold = Y[doc, pos]
        mass = masses[doc, pos, candidates]
        expected += float(weight) * math.log(float(mass.sum() / masses[doc, pos, gold])) / 7
        gradient[doc, pos, candidates] = weight * mass / mass.sum()
        gradient[doc, pos, gold] -= weight
    ce, loss, fields = credit(logits, method)
    assert fields['credit_count'] == 3 and fields['credit_denominator'] == 7
    assert fields['credit_raw'] == pytest.approx(expected)
    torch.testing.assert_close(ce, train.masked_ce(logits, Y, KEEP), atol=0., rtol=0.)
    torch.testing.assert_close(loss, ce + .5 * expected)
    actual, = torch.autograd.grad(loss - ce, logits)
    torch.testing.assert_close(actual, gradient * (.5 / 7))
    if method != 'first_raw':
        assert not actual[..., :2].any()
    cfg = dict(config(), mix_credit=method, mix_extra=.5)
    train.validate_config(cfg)
    batch = (X.numpy(), Y.numpy(), KEEP.numpy(), VOCAB_GROUPS)
    assert report.audit_credit(fields, dict(answers=7, tails=6), cfg, 'mix', batch=batch) == fields


@pytest.mark.parametrize('method', METHODS)
def test_row_translation_and_ignored_future_are_invariant(method):
    logits = example_logits()
    expected, fields = extra_gradient(logits.clone().requires_grad_(), method)
    offset = torch.arange(Y.numel(), dtype=logits.dtype).reshape(*Y.shape, 1) * 4.
    changed_x, changed_y = X.clone(), Y.clone()
    changed_x[0, 3] = 3
    changed_y[0, 3] = 99
    shifted, recorded = extra_gradient((logits + offset).requires_grad_(), method, x=changed_x, y=changed_y)
    torch.testing.assert_close(shifted, expected, atol=2e-7, rtol=2e-6)
    assert recorded == pytest.approx(fields)


@pytest.mark.parametrize('method', ('first_ready', 'first_unready'))
def test_weights_follow_positions_under_document_permutation(method):
    logits = example_logits()
    expected, _ = extra_gradient(logits.clone().requires_grad_(), method)
    actual, _ = extra_gradient(logits.flip(0).requires_grad_(), method,
                               x=X.flip(0), y=Y.flip(0), keep=KEEP.flip(0))
    torch.testing.assert_close(actual, expected.flip(0))


@pytest.mark.parametrize('method', METHODS)
def test_empty_selection_returns_native_objective(method):
    keep = KEEP & (Y < 2)
    ce, loss, fields = credit(example_logits().requires_grad_(), method, keep=keep)
    assert loss is ce
    assert fields['credit_count'] == fields['credit_raw'] == fields['credit_weighted'] == 0
    assert fields['credit_denominator'] == int(keep.sum()) == 1


@pytest.mark.parametrize('method', ('first_ready', 'first_unready', 'first_rotate'))
def test_one_selected_target_matches_first_tail_exactly(method):
    keep = (KEEP & (Y < 2)).clone()
    keep[0, 0] = True
    logits = example_logits()
    expected = extra_gradient(logits.clone().requires_grad_(), 'first_tail', keep=keep)
    actual = extra_gradient(logits.requires_grad_(), method, keep=keep)
    train.verify_tree(actual, expected)
    assert actual[1]['credit_count'] == 1
    assert actual[1]['credit_denominator'] == int(keep.sum()) == 2


@pytest.mark.parametrize('method', ('first_ready', 'first_unready', 'first_rotate'))
def test_gold_identity_does_not_enter_weight(method):
    logits = example_logits()
    alternate = Y.clone()
    alternate[0, 0] = 4
    expected, _ = extra_gradient(logits.clone().requires_grad_(), method)
    actual, _ = extra_gradient(logits.requires_grad_(), method, y=alternate)
    torch.testing.assert_close(actual[0, 0, 2], expected[0, 0, 2], atol=0., rtol=0.)
    torch.testing.assert_close(actual[1], expected[1], atol=0., rtol=0.)
