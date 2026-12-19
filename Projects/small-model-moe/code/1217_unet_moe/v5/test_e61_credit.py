import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from test_e5_objective import config


X = torch.tensor([[1, 1, 1, 2, 1, 1], [1, 2, 3, 1, 2, 4]])
Y = torch.tensor([[1, 1, 2, 1, 1, 2], [2, 3, 1, 2, 4, 0]])
MATCH = torch.tensor([[0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]], dtype=torch.bool)
KEEP = torch.tensor([[1, 1, 1, 1, 0, 1], [1, 0, 1, 0, 1, 1]], dtype=torch.bool)


def test_echo_mask_uses_only_the_input_prefix_and_its_own_answer():
    assert torch.equal(train.echo_mask(X, Y), MATCH)
    assert not train.echo_mask(X[:, :1], Y[:, :1]).any()
    for stop in range(1, X.shape[1] + 1):
        assert torch.equal(train.echo_mask(X[:, :stop], Y[:, :stop]), MATCH[:, :stop])
    x, y = X.clone(), Y.clone()
    x[0, 3:] = 4
    y[0, 0] = 4
    actual = train.echo_mask(x, y)
    assert actual[0, 1] and not actual[0, 2]
    assert torch.equal(actual[1], MATCH[1])


@pytest.mark.parametrize('method,count', [('echo_cut', 2), ('echo_roll', 3)])
@pytest.mark.parametrize('c', [.25, .5, .75])
@pytest.mark.parametrize('selected_logit', [-3., 3.])
def test_weighted_objective_gradient_and_independent_recount(method, count, c, selected_logit):
    chosen = MATCH if method == 'echo_cut' else MATCH.roll(1, dims=0)
    selected = chosen & KEEP
    assert int(selected.sum()) == count and int(KEEP.sum()) == 9
    scores = torch.zeros((*Y.shape, 5))
    correct = torch.where(selected, selected_logit, 0.)
    logits = scores.scatter_(-1, Y.unsqueeze(-1), correct.unsqueeze(-1)).requires_grad_()
    native, loss, fields = train.credit_loss(logits, Y, KEEP, None, method, c, x=X)
    per_target = F.cross_entropy(logits[KEEP], Y[KEEP], reduction='none')
    weights = 1. - c * selected[KEEP].float()
    expected = (per_target * weights).sum() / weights.sum()
    torch.testing.assert_close(native, train.masked_ce(logits, Y, KEEP))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(expected, logits)[0])
    assert fields['credit_count'] == count and fields['credit_denominator'] == 9
    assert fields['credit_coefficient'] == c
    assert fields['credit_raw'] * selected_logit > 0.
    assert fields['credit_weighted'] == pytest.approx(float((expected - native).detach()), abs=5e-7)
    cfg = dict(mix_credit=method, mix_extra=c)
    batch = (X.numpy(), Y.numpy(), KEEP.numpy(), None)
    exposure = dict(answers=9)
    assert report.audit_credit(fields, exposure, cfg, 'mix', batch=batch) == fields
    with pytest.raises(AssertionError):
        report.audit_credit(dict(fields, credit_count=count + 1), exposure, cfg, 'mix', batch=batch)


@pytest.mark.parametrize('method', train.ECHO_CREDIT_METHODS)
@pytest.mark.parametrize('all_selected', [False, True])
def test_zero_and_full_selection_return_native_ce(method, all_selected):
    mask = MATCH if method == 'echo_cut' else MATCH.roll(1, dims=0)
    keep = mask if all_selected else ~mask
    logits = torch.randn(*Y.shape, 5, generator=torch.Generator().manual_seed(61)).requires_grad_()
    native, loss, fields = train.credit_loss(logits, Y, keep, None, method, .75, x=X)
    assert loss is native
    torch.testing.assert_close(native, train.masked_ce(logits, Y, keep), atol=0., rtol=0.)
    assert fields['credit_count'] == (int(keep.sum()) if all_selected else 0)
    assert fields['credit_weighted'] == fields['credit_raw'] == 0.
    bad = dict(fields, credit_raw=-.1, credit_weighted=.75 * -.1)
    with pytest.raises(AssertionError):
        report.audit_credit(bad, dict(answers=int(keep.sum())), dict(mix_credit=method, mix_extra=.75),
                            'mix', batch=(X.numpy(), Y.numpy(), keep.numpy(), None))


@pytest.mark.parametrize('mode', ['standard', 'continuous'])
@pytest.mark.parametrize('method', train.ECHO_CREDIT_METHODS)
def test_development_config_coefficients_and_native_review(mode, method):
    cfg = dict(config(), corpus='dclm_e2e', train_start=303970, test_start=566114, test_rows=64,
               mix=1024, review=4, eval_steps=[0, 1024, 1028], mode=mode, ffn_execution='selected',
               adapter_lr=0. if mode == 'standard' else .0006, mix_credit=method, mix_extra=.5)
    if mode == 'continuous':
        cfg['reuse_gate'] = 'soft_detach'
    for c in (.25, .5, .75):
        arm = dict(cfg, mix_extra=c)
        train.validate_config(arm)
        assert train.credit_spec(arm, 'mix') == (method, c)
    for c in (-.1, 0., 1., 1.25, float('nan')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, mix_extra=c))
    groups = train.credit_groups(np.array([0, 1, 2, 2, 2]), X.device, cfg)
    logits = torch.zeros((*Y.shape, 5))
    native, review, fields = train.credit_loss(logits, Y, KEEP, groups, *train.credit_spec(cfg, 'review'), x=X)
    assert review is native
    assert fields['credit_raw'] == fields['credit_coefficient'] == fields['credit_count'] == 0
    assert report.audit_credit(fields, dict(answers=9), cfg, 'review') == fields


def test_legacy_raw_tail_keeps_its_additive_credit_and_coefficient_range():
    cfg = dict(config(), mix_credit='raw_tail', mix_extra=1.25)
    train.validate_config(cfg)
    groups = train.credit_groups(np.array([0, 1, 2, 2, 2]), X.device, cfg)
    logits = torch.zeros((*Y.shape, 5))
    native, loss, fields = train.credit_loss(logits, Y, KEEP, groups, *train.credit_spec(cfg, 'mix'), x=X)
    tail_count = int((KEEP & (Y >= 2)).sum())
    assert fields['credit_count'] == tail_count
    torch.testing.assert_close(loss, native + 1.25 * native * (tail_count / int(KEEP.sum())))
    assert report.audit_credit(fields, dict(answers=9, tails=tail_count), cfg, 'mix') == fields
