import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from test_e5_objective import config
from test_e61_credit import KEEP, MATCH, X, Y


VOCAB = 5


def hand_candidates():
    expected = torch.zeros((*X.shape, VOCAB), dtype=torch.bool)
    entries = (((), (1,), (1,), (), (1, 2), (1, 2)),
               ((), (), (), (2,), (3,), ()))
    for row, sets in enumerate(entries):
        for position, ids in enumerate(sets):
            expected[row, position, list(ids)] = True
    return expected


def test_candidate_sets_deduplicate_and_read_only_visible_inputs():
    expected = hand_candidates()
    actual = train.echo_candidates(X, VOCAB)
    assert torch.equal(actual, expected)
    assert not actual[:, 0].any()
    assert actual[0, -1, 1]  # The final input is the successor of the preceding input.
    for stop in range(1, X.shape[1] + 1):
        assert torch.equal(train.echo_candidates(X[:, :stop], VOCAB), expected[:, :stop])
    changed = X.clone()
    changed[:, 4:] = 4
    assert torch.equal(train.echo_candidates(changed, VOCAB)[:, :4], expected[:, :4])


@pytest.mark.parametrize('method', train.ECHO_ADJUST_METHODS)
@pytest.mark.parametrize('c', (.25, .5, .75))
@pytest.mark.parametrize('selection', ('sparse', 'misses_only', 'hits_only'))
def test_adjusted_loss_and_gradient_match_explicit_logit_shift(method, c, selection):
    candidates = hand_candidates()
    if method == 'echo_adjust_roll':
        candidates = candidates.roll(1, dims=0)
    hit = candidates.gather(-1, Y.unsqueeze(-1)).squeeze(-1)
    keep = {'sparse': KEEP, 'misses_only': ~hit & candidates.any(dim=-1), 'hits_only': hit}[selection]
    logits = torch.randn(*Y.shape, VOCAB, generator=torch.Generator().manual_seed(63)).requires_grad_()
    ce, lm, fields = train.credit_loss(logits, Y, keep, None, method, c, x=X)
    shift = math.log1p(-c) * candidates[keep]
    weights = torch.where(hit[keep], 1. - c, 1.)
    weighted = F.cross_entropy(logits[keep] + shift, Y[keep], reduction='none') * weights
    expected = weighted.sum() / weights.sum()
    torch.testing.assert_close(ce, train.masked_ce(logits, Y, keep), atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(lm, expected, atol=3e-7, rtol=1e-6)
    actual_grad, = torch.autograd.grad(lm, logits)
    expected_grad, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(actual_grad, expected_grad, atol=3e-8, rtol=2e-6)
    assert not actual_grad[~keep].any()
    n = int(keep.sum())
    count = int((hit & keep).sum())
    assert fields['credit_count'] == count and fields['credit_denominator'] == n
    assert fields['credit_weighted'] == pytest.approx(float((lm - ce).detach()))
    if selection == 'misses_only':
        assert count == 0 and fields['credit_raw'] < 0.
    if selection == 'hits_only':
        assert count == n and fields['credit_raw'] > 0.
    cfg = dict(mix_credit=method, mix_extra=c)
    batch = (X.numpy(), Y.numpy(), keep.numpy(), None)
    assert report.audit_credit(fields, dict(answers=n), cfg, 'mix', batch=batch) == fields
    with pytest.raises(AssertionError):
        report.audit_credit(dict(fields, credit_count=count + 1), dict(answers=n), cfg, 'mix', batch=batch)


def test_roll_uses_receiving_target_and_legacy_roll_keeps_donor_labels():
    candidates = hand_candidates().roll(1, dims=0)
    hit = candidates.gather(-1, Y.unsqueeze(-1)).squeeze(-1)
    legacy = MATCH.roll(1, dims=0)
    assert (hit & KEEP).sum() == 1 and (legacy & KEEP).sum() == 3
    logits = torch.zeros((*Y.shape, VOCAB))
    for method, count in (('echo_adjust_roll', 1), ('echo_roll', 3)):
        _, _, fields = train.credit_loss(logits, Y, KEEP, None, method, .5, x=X)
        assert fields['credit_count'] == count
        cfg = dict(mix_credit=method, mix_extra=.5)
        batch = X.numpy(), Y.numpy(), KEEP.numpy(), None
        assert report.audit_credit(fields, dict(answers=9), cfg, 'mix', batch=batch) == fields


@pytest.mark.parametrize('rule', (None, 'soft_detach', 'rec_match_half'))
@pytest.mark.parametrize('method', train.ECHO_ADJUST_METHODS)
def test_config_and_settings_leave_review_native(rule, method):
    cfg = dict(config(), mode='standard' if rule is None else 'continuous',
               ffn_execution='selected', adapter_lr=0. if rule is None else .0006,
               mix_credit=method, mix_extra=.5)
    if rule is not None:
        cfg['reuse_gate'] = rule
    train.validate_config(cfg)
    assert train.credit_settings(cfg) == dict(mix_credit=method, mix_extra=.5)
    definition = train.echo_adjust_definition(method)
    assert 'one FP32 log-softmax' in definition and 'Review and evaluation use native CE' in definition
    assert ('receiving row' in definition) == (method == 'echo_adjust_roll')
    for value in (0., 1., -.25, float('inf')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, mix_extra=value))
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, review_credit='within_common'))
    assert train.credit_spec(cfg, 'mix') == (method, .5)
    groups = train.credit_groups(np.array([0, 1, 2, 2, 2]), X.device, cfg)
    logits = torch.zeros((*Y.shape, VOCAB))
    ce, review, fields = train.credit_loss(logits, Y, KEEP, groups, *train.credit_spec(cfg, 'review'), x=X)
    assert ce is review and fields['credit_coefficient'] == fields['credit_raw'] == fields['credit_count'] == 0
    assert report.audit_credit(fields, dict(answers=9), cfg, 'review') == fields
