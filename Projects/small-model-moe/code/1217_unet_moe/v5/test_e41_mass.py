from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_train as train
import e32_sparse as sparse
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import SEEN, TOKENS


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


@pytest.mark.parametrize('rule', model.MASS_GATES)
@torch.no_grad()
def test_config_and_exact_zero_gate(rule):
    cfg = config(rule)
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None),
                    dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg)
    native = model.E1(base, 'standard', ffn_execution='selected')
    assert active.adapters[0].out_features == base.experts
    assert rule in model.SELECTED_ONLY_FFN_GATES and rule not in model.HISTORY_FFN_GATES
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(active, TOKENS, trace=True), sparse.forward(native, TOKENS, trace=True))


@pytest.mark.parametrize('rule', model.MASS_GATES)
def test_selection_coefficients_and_native_balance(rule):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.ones(1, 2, base.dim)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.5, .2, .1, -.8])
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([0., -1., 1., 0.]))
    history = torch.tensor([[rule in ('mass_all', 'mass_fixed_all'), True]])
    changed = [0, 2] if rule in ('mass_pair', 'mass_all') else [0, 1]
    expected = torch.tensor([[changed if history[0, 0] else [0, 1], changed]])
    native = layer.router(x)
    shift = .5 * gate.bias.tanh() * history.unsqueeze(-1)
    selected = shift.gather(-1, expected)
    expected_weights = native.gather(-1, expected).softmax(-1) + .25 * (selected - selected.flip(-1))

    with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        output, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule, history=history)
    dispatch.assert_called_once()
    assert dispatch.call_args.args[1] is x and not dispatch.call_args.kwargs
    train.verify_tree(routes, expected)
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 2))
    expected_counts = expected.flatten().bincount(minlength=base.experts)
    assert counts == (expected_counts.tolist(),) and sum(counts[0]) == 2 * x.shape[1]
    torch.testing.assert_close(loads, expected_counts.float() / (2 * x.shape[1]))
    torch.testing.assert_close(aux, base.experts * (loads * native.softmax(-1).mean((0, 1))).sum())
    assert torch.autograd.grad(aux, gate.bias, allow_unused=True) == (None,)
    hidden = F.gelu(torch.einsum('btd,btsdh->btsh', x, layer.expert_w1[expected]))
    values = torch.einsum('btsh,btshd->btsd', hidden, layer.expert_w2[expected])
    torch.testing.assert_close(output, (values * expected_weights.unsqueeze(-1)).sum(-2), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('bias', (0., 1.))
def test_tiny_native_partner_keeps_gate_derivative_and_can_be_negative(bias):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.ones(1, 1, base.dim)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([20., 0., -1., -2.])
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([bias, -bias, 0., 0.]))
    _, _, _, routes, weights, _ = sparse.sparse_ffn(
        layer, x, gate, 'mass_fixed_all', history=torch.ones(1, 1, dtype=torch.bool))
    assert routes.tolist() == [[[0, 1]]]
    native_partner = layer.router(x)[..., :2].softmax(-1)[0, 0, 1]
    assert 0. < native_partner < 1e-8
    partner = weights[0, 0, 1]
    torch.testing.assert_close(partner, native_partner - .25 * gate.bias[0].tanh())
    assert bool(partner < 0) == bool(bias)
    grad, = torch.autograd.grad(partner, gate.bias)
    expected = .125 * (1. - gate.bias[0].tanh().square()) * grad.new_tensor([-1., 1., 0., 0.])
    torch.testing.assert_close(grad, expected)
    assert grad[1] > .05


@pytest.mark.parametrize('rule', model.MASS_GATES)
def test_training_and_incremental_mask(rule):
    cfg = config(rule)
    active = train.build_model(base_model(), cfg)
    optimizer = torch.optim.AdamW(active.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    clocks = [0] * active.base.depth
    row = train.update(active, optimizer, adapters, TOKENS, TOKENS.roll(-1, 1), torch.ones_like(SEEN),
                       1, cfg, clocks)
    assert row['trial_positions'] == 0 and clocks == [1] * active.base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    assert all(p.grad.isfinite().all() and p.grad.count_nonzero() for p in active.adapters.parameters())

    uses_prefix = rule in ('mass_pair', 'mass_weight')
    mask = SEEN if uses_prefix else torch.ones_like(SEEN)
    active.eval()
    with torch.no_grad(), patch.object(sparse, 'sparse_ffn', wraps=sparse.sparse_ffn) as ffn:
        full = sparse.forward(active, TOKENS, trace=True)
        for call in ffn.call_args_list:
            train.verify_tree(call.kwargs['history'], mask)
        pieces = []
        cache = ()
        for pos in range(TOKENS.shape[1]):
            ffn.reset_mock()
            current = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=cache, trace=True)
            for call in ffn.call_args_list:
                train.verify_tree(call.kwargs['history'], mask[:, pos:pos + 1])
            cache = current['cache']
            if uses_prefix:
                assert isinstance(cache, sparse.HistoryCache)
                train.verify_tree(cache.tokens, TOKENS[:, :pos + 1])
            else:
                assert type(cache) is tuple and len(cache) == active.base.depth
            pieces.append(current)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([piece[key] for piece in pieces], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
