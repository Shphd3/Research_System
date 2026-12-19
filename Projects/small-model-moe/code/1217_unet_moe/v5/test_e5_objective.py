from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from per_layer import PerLayer


GROUPS = np.array([0, 2, 1, 3, 2])


def fixtures():
    logits = torch.tensor([[[.2, 1., -.5, 2., .4], [1., .4, 2., -1., .2],
                            [.1, .8, .3, -.2, .9]]], requires_grad=True)
    keep = torch.tensor([[True, True, False]])
    groups = train.credit_groups(GROUPS, logits.device, dict(review_credit='within_common'))
    return logits, keep, groups


@pytest.mark.parametrize('method', ('raw_tail', 'within_tail'))
def test_tail_credit_uses_all_valid_positions_and_ignores_masked_labels(method):
    logits, keep, groups = fixtures()
    y = torch.tensor([[1, 0, 4]])
    ce, lm, fields = train.credit_loss(logits, y, keep, groups, method, .7)
    candidates = logits[0, :1] if method == 'raw_tail' else logits[0, :1, [1, 3, 4]]
    expected = F.cross_entropy(candidates, torch.tensor([1 if method == 'raw_tail' else 0])) / 2
    torch.testing.assert_close(ce, train.masked_ce(logits, y, keep))
    torch.testing.assert_close(lm, ce + .7 * expected)
    assert fields['credit_denominator'] == 2 and fields['credit_count'] == 1
    assert fields['credit_raw'] == pytest.approx(float(expected))
    extra_grad, = torch.autograd.grad(lm - ce, logits)
    assert not extra_grad[0, 1:].any()
    assert extra_grad[0, 0, 1] != 0.
    if method == 'within_tail':
        assert not extra_grad[0, 0, [0, 2]].any()
    changed = torch.tensor([[1, 0, -100]])
    other_ce, other_lm, other_fields = train.credit_loss(logits, changed, keep, groups, method, .7)
    torch.testing.assert_close(other_ce, ce, atol=0., rtol=0.)
    torch.testing.assert_close(other_lm, lm, atol=0., rtol=0.)
    assert other_fields == fields


def test_review_decomposition_and_exact_outside_class_gradient():
    logits, keep, groups = fixtures()
    y = torch.tensor([[0, 2, -100]])
    ce, lm, fields = train.credit_loss(logits, y, keep, groups, 'within_common', 1.)
    flat = logits[0, :2]
    within = F.cross_entropy(flat[:, [0, 2]], torch.tensor([0, 1]))
    group_nll = (flat.logsumexp(-1) - flat[:, [0, 2]].logsumexp(-1)).mean()
    torch.testing.assert_close(ce, within + group_nll)
    torch.testing.assert_close(lm, within)
    assert fields['credit_raw'] == pytest.approx(-float(group_nll))
    assert fields['credit_count'] == fields['credit_denominator'] == 2
    lm.backward()
    assert not logits.grad[0, :, [1, 3, 4]].any() and not logits.grad[0, 2].any()
    assert logits.grad[0, :2, [0, 2]].count_nonzero() == 4
    with pytest.raises(AssertionError, match='review supervision'):
        train.credit_loss(logits, torch.tensor([[0, 4, 0]]), keep, groups, 'within_common', 1.)


@pytest.mark.parametrize('method', ('raw_tail', 'within_tail'))
def test_empty_tail_credit_and_all_tail_denominator(method):
    logits, keep, groups = fixtures()
    ce, lm, fields = train.credit_loss(logits, torch.tensor([[0, 2, 1]]), keep, groups, method, .5)
    torch.testing.assert_close(ce, lm, atol=0., rtol=0.)
    assert fields['credit_count'] == fields['credit_raw'] == fields['credit_weighted'] == 0
    assert fields['credit_denominator'] == 2
    _, _, full = train.credit_loss(logits, torch.tensor([[1, 3, 1]]), keep, groups, method, .5)
    assert full['credit_count'] == full['credit_denominator'] == 2 and full['credit_raw'] > 0.
    with pytest.raises(AssertionError):
        train.credit_loss(logits, torch.tensor([[0, 2, 1]]), torch.zeros_like(keep), groups, method, .5)


def config():
    return dict(lm='fixture', corpus='dclm_extra', train_start=train.sae.EXTRA_TRAIN[0],
                test_start=train.sae.EXTRA_DEV[0], test_rows=1, batch=16, mix=1, review=1, eval_steps=[0, 1, 2],
                mode='standard', seed=1, lr=.001, adapter_lr=.001, spread=.25, offset=-.25,
                public=.55, cut=.95, stride=4)


def test_config_accepts_independent_phase_options_and_rejects_probes():
    cfg = config()
    for options in ({}, dict(mix_credit='raw_tail', mix_extra=.5), dict(review_credit='within_common'),
                    dict(mode='continuous', mix_credit='within_tail', mix_extra=2.),
                    dict(mode='split', path_grad='ste', path_only=True, review_credit='within_common')):
        train.validate_config(dict(cfg, **options))
    for options in (dict(mix_credit='raw_tail'), dict(mix_extra=1.), dict(mix_credit='other', mix_extra=1.),
                    dict(mix_credit='raw_tail', mix_extra=float('inf')), dict(mix_credit='raw_tail', mix_extra=0.),
                    dict(review_credit='other'), dict(mode='split', review_credit='within_common')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))


def test_native_and_inactive_credit_have_exact_same_update():
    base = PerLayer(vocab=5, dim=8, heads=2, span=4, experts=3, hidden=8, depth=2,
                    balance='aux', rotary=True)
    cfg = config()
    native = train.build_model(base, cfg)
    credit_cfg = dict(cfg, mix_credit='within_tail', mix_extra=.5)
    credit = deepcopy(native)
    x = torch.tensor([[1, 0, 3]])
    y = torch.tensor([[2, 1, 0]])
    keep = torch.tensor([[True, False, True]])
    expected, actual = (torch.optim.AdamW(model.parameters(), lr=cfg['lr']) for model in (native, credit))
    row = train.update(native, expected, None, x, y, keep, 2, cfg, [])
    groups = train.credit_groups(GROUPS, x.device, credit_cfg)
    modified = train.update(credit, actual, None, x, y, keep, 2, credit_cfg, [], groups=groups)
    assert modified == dict(row, credit_raw=0., credit_coefficient=0., credit_weighted=0.,
                            credit_denominator=2, credit_count=0)
    train.verify_tree(credit.state_dict(), native.state_dict())
    train.verify_tree(actual.state_dict(), expected.state_dict())
    assert report.audit_credit({key: str(value) for key, value in modified.items()},
                               dict(answers=2, tails=0), credit_cfg, 'review')['credit_coefficient'] == 0.
    events = []
    sink = SimpleNamespace(log=lambda *args, **kwargs: events.append(kwargs))
    train.log_update(sink, dict(modified, step=2, answers=2, answers_total=5), cfg['lr'])
    assert events[0]['guide'] == {'credit': (0., 0.)}
