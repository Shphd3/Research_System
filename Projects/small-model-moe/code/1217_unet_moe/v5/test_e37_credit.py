from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_train as train
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import TOKENS


def config(rule='hist_pair'):
    return dict(recipe(rule, None), ffn_execution='selected', mix_credit='first_tail', mix_extra=.3)


def reference(logits, x, y, keep, common, coefficient):
    full, within, first = [], [], []
    for doc, pos in keep.nonzero().tolist():
        token = y[doc, pos]
        scores = logits[doc, pos].float()
        ce = F.cross_entropy(scores, token)
        group = common == common[token]
        conditional = F.cross_entropy(scores[group], token - (~group[:token]).sum())
        full.append(ce)
        within.append(conditional)
        if not common[token] and token not in x[doc, :pos + 1]:
            first.append(conditional)
    ce = torch.stack(full).mean()
    conditional = torch.stack(within).mean()
    first_loss = sum(first, ce * 0.) / len(full)
    return dict(mass=ce - conditional, within=conditional + coefficient * first_loss,
                lm=ce + coefficient * first_loss, first=first_loss)


def test_config_scope():
    for rule in ('hist_pair', 'hist_weight', 'hist_all'):
        for method in train.ROUTER_CREDIT_METHODS:
            cfg = dict(config(rule), router_credit=method)
            train.validate_config(cfg)
            assert cfg['router_credit'] == method
    cfg = dict(config(), router_credit='mass')
    for options in (dict(router_credit=None), dict(router_credit='other'), dict(mode='standard'),
                    dict(mode='split'), dict(ffn_execution=None), dict(reuse_gate='hist_static'),
                    dict(reuse_gate='hist_lag'), dict(mix_credit='within_tail'),
                    dict(review_credit='within_common')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    del cfg['mix_credit'], cfg['mix_extra']
    with pytest.raises(AssertionError):
        train.validate_config(cfg)


@pytest.mark.parametrize('empty_first', (False, True))
def test_bf16_losses_use_gold_group_and_all_valid_positions(empty_first):
    logits = torch.tensor([[[2., -2., 1., 0.], [0., 2., 1., 3.], [-4., 2., 3., -1.], [1., 0., 2., 3.]]],
                          dtype=torch.bfloat16, requires_grad=True)
    x = torch.tensor([[0, 1, 0, 2]])
    y = torch.tensor([[1, -100, 1 if empty_first else 3, 0]])
    keep = torch.tensor([[True, False, True, True]])
    groups = train.credit_groups(np.array([0, 2, 1, 3]), x.device, config())
    coefficient = .3
    _, lm, fields = train.credit_loss(logits, y, keep, groups, 'first_tail', coefficient, x=x)
    expected = reference(logits, x, y, keep, groups[0], coefficient)
    assert fields['credit_count'] == (1 if empty_first else 2)
    for method in train.ROUTER_CREDIT_METHODS:
        actual = train.router_credit_loss(logits, x, y, keep, groups, lm, method, 'mix')
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected[method])
        grad, = torch.autograd.grad(actual, logits, retain_graph=True)
        assert not grad[~keep].any()


def test_first_empty_is_differentiable_zero():
    logits = torch.randn(1, 2, 4, requires_grad=True)
    x = torch.tensor([[1, 0]])
    y = torch.tensor([[1, 0]])
    keep = torch.ones_like(x, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 2, 1, 3]), x.device, config())
    loss = train.router_credit_loss(logits, x, y, keep, groups, train.masked_ce(logits, y, keep), 'first', 'mix')
    grad, = torch.autograd.grad(loss, logits)
    assert loss.item() == 0. and not grad.any()


@pytest.mark.parametrize('step', (1, 2))
@pytest.mark.parametrize('method', train.ROUTER_CREDIT_METHODS)
def test_update_replaces_only_gate_gradients(step, method):
    plain = config()
    cfg = dict(plain, router_credit=method)
    actual = train.build_model(base_model(), cfg)
    legacy, independent = deepcopy(actual), deepcopy(actual)
    x = TOKENS
    y = TOKENS.roll(-1, 1)
    vocab_groups = 2 * (np.arange(actual.base.vocab) % 2)
    groups = train.credit_groups(vocab_groups, x.device, cfg)
    keep = torch.ones_like(x, dtype=torch.bool) if step == 1 else groups[0][y]
    logits = independent(x)['logits']
    expected = reference(logits, x, y, keep, groups[0], plain['mix_extra'] if step == 1 else 0.)
    params = tuple(independent.adapters.parameters())
    target = 'within' if step == 2 and method == 'first' else method
    for param, grad in zip(params, torch.autograd.grad(expected[target], params), strict=True):
        param.grad = grad
    torch.nn.utils.clip_grad_norm_(params, 1., foreach=True, error_if_nonfinite=True)

    updates = []
    for active, options in ((legacy, plain), (actual, cfg)):
        optimizer = torch.optim.AdamW(active.base.parameters(), lr=cfg['lr'], foreach=False)
        adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
        steps = [0] * active.base.depth
        with (patch.object(active, 'forward', wraps=active.forward) as forward,
              patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as vjp):
            updates.append(train.update(active, optimizer, adapters, x, y, keep, step, options, steps, groups=groups))
        assert forward.call_count == 1 and vjp.call_count == int(active is actual)
        if active is actual:
            assert vjp.call_args.kwargs == {'retain_graph': True}
            for received, gate in zip(vjp.call_args.args[1], active.adapters.parameters(), strict=True):
                assert received is gate
        assert steps == [1] * active.base.depth
        train.clock(adapters, active.adapters.parameters(), 1)
    old, new = updates
    assert {k: v for k, v in new.items() if k != 'adapter_grad_norm'} == {
        k: v for k, v in old.items() if k != 'adapter_grad_norm'}
    train.verify_tree(actual.base.state_dict(), legacy.base.state_dict())
    for a, b in zip(actual.base.parameters(), legacy.base.parameters(), strict=True):
        train.verify_tree(a.grad, b.grad)
    for a, b in zip(actual.adapters.parameters(), params, strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-5)
