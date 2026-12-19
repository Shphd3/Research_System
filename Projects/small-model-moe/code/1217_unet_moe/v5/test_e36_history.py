from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import LAG, SEEN, TOKENS


def expected_mask(rule):
    if rule == 'hist_all':
        return torch.ones_like(TOKENS, dtype=torch.bool)
    return LAG if rule == 'hist_lag' else SEEN


@pytest.mark.parametrize('rule', model.HISTORY_FFN_GATES)
@torch.no_grad()
def test_prefix_mask_config_budget_and_exact_zero_gate(rule):
    mask = expected_mask(rule)
    for end in range(1, TOKENS.shape[1] + 1):
        train.verify_tree(sparse.history_ffn_mask(TOKENS[:, :end], rule), mask[:, :end])
    plain = recipe(rule, None)
    cfg = dict(plain, ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (plain, dict(cfg, mode='standard'), dict(cfg, mode='split'),
                    dict(cfg, ffn_execution='dense'), dict(cfg, gate_signal='constant')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
        with pytest.raises(AssertionError):
            train.build_model(base_model(), invalid)
    base = base_model()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    gated = train.build_model(base, cfg).eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(gated)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * 4 * (base.dim + 1)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(gated(TOKENS), native(TOKENS))
            train.verify_tree(sparse.forward(gated, TOKENS, trace=True), sparse.forward(native, TOKENS, trace=True))


@pytest.mark.parametrize('rule', model.HISTORY_FFN_GATES)
def test_nonzero_history_ffn_selects_and_mixes_once_with_native_balance(rule):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.ones(*TOKENS.shape, base.dim, requires_grad=True)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.5, .2, .1, -.8])
        gate.weight.zero_()
        gate.weight[2, 0] = .3
        gate.bias.copy_(torch.tensor([0., -.8, .8, 0.]))
    history = expected_mask(rule)
    native = F.linear(x, layer.router.weight)
    if rule == 'hist_static':
        gate_logits = gate.bias
    else:
        gate_logits = gate.bias + gate.weight.sum(-1) / (1. + 1e-6) ** .5
    corrected = native + history.unsqueeze(-1) * (.5 * gate_logits.tanh())
    top = (native if rule == 'hist_weight' else corrected).topk(2, sorted=True).indices
    expected_weights = corrected.gather(-1, top).softmax(-1)

    banks = {bank[expert].data_ptr(): (expert, projection)
             for projection, bank in enumerate((layer.expert_w1, layer.expert_w2))
             for expert in range(base.experts)}
    calls = []
    original = torch.Tensor.__matmul__

    def matmul(left, right):
        calls.append((*banks[right.data_ptr()], left.shape[0]))
        return original(left, right)

    with (patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch,
          patch.object(torch.Tensor, '__matmul__', matmul)):
        output, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule, history=history)
    dispatch.assert_called_once()
    train.verify_tree(routes, top)
    torch.testing.assert_close(weights, expected_weights)
    active_order = {
        'hist_pair': (2, 0),
        'hist_weight': (0, 1),
        'hist_static': (0, 2),
        'hist_lag': (2, 0),
        'hist_all': (2, 0),
    }[rule]
    active_routes, inactive_routes = routes[history], routes[~history]
    train.verify_tree(active_routes, routes.new_tensor(active_order).expand_as(active_routes))
    train.verify_tree(inactive_routes, routes.new_tensor((0, 1)).expand_as(inactive_routes))
    train.verify_tree(weights[~history], native[..., :2].softmax(-1)[~history])
    actual_counts = top.flatten().bincount(minlength=base.experts)
    assert counts == (actual_counts.tolist(),) and sum(counts[0]) == 2 * TOKENS.numel()
    assert calls == [(expert, projection, rows) for expert, rows in enumerate(counts[0]) if rows
                     for projection in (0, 1)]
    train.verify_tree(loads, actual_counts.float() / (2 * TOKENS.numel()))
    train.verify_tree(aux, float(base.experts) * (loads * native.softmax(-1).mean((0, 1))).sum())
    assert torch.autograd.grad(aux, tuple(gate.parameters()), allow_unused=True) == (None, None)
    hidden = F.gelu(torch.einsum('btd,btsdh->btsh', x, layer.expert_w1[top]))
    values = torch.einsum('btsh,btshd->btsd', hidden, layer.expert_w2[top])
    torch.testing.assert_close(output, (values * expected_weights.unsqueeze(-1)).sum(-2), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', model.HISTORY_FFN_GATES)
@torch.no_grad()
def test_history_cache_carries_token_ids_and_lag_across_prefill(rule):
    active = model.E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for layer, gate in zip(active.base.layers, active.adapters, strict=True):
        layer.router.weight.zero_()
        gate.bias.copy_(torch.tensor([.3, -.2, .1, -.4]))
    mask = expected_mask(rule)
    length = TOKENS.shape[1]
    with patch.object(sparse, 'history_ffn_mask', wraps=sparse.history_ffn_mask) as get_mask:
        full = sparse.forward(active, TOKENS, trace=True)
    get_mask.assert_called_once_with(TOKENS, rule)
    assert 'cache' not in full
    prefill = sparse.forward(active, TOKENS[:, :2], cache=(), trace=True)
    assert isinstance(prefill['cache'], sparse.HistoryCache)
    train.verify_tree(prefill['cache'].tokens, TOKENS[:, :2])
    parts = [prefill]
    for position in range(2, length):
        with patch.object(sparse, 'sparse_ffn', wraps=sparse.sparse_ffn) as ffn:
            part = sparse.forward(active, TOKENS[:, position:position + 1], cache=parts[-1]['cache'], trace=True)
        assert ffn.call_count == active.base.depth
        for call in ffn.call_args_list:
            train.verify_tree(call.kwargs['history'], mask[:, position:position + 1])
        train.verify_tree(part['cache'].tokens, TOKENS[:, :position + 1])
        parts.append(part)
    torch.testing.assert_close(torch.cat([part['logits'] for part in parts], dim=1), full['logits'],
                               atol=2e-6, rtol=2e-5)
    for key in ('routes', 'weights'):
        train.verify_tree(torch.cat([part[key] for part in parts], dim=2), full[key])
    for (key, value), (early_key, early_value) in zip(parts[-1]['cache'].layers, prefill['cache'].layers, strict=True):
        assert key.shape[-2] == value.shape[-2] == length
        train.verify_tree((key[..., :2, :], value[..., :2, :]), (early_key, early_value))


@pytest.mark.parametrize('rule', model.HISTORY_FFN_GATES)
def test_history_full_network_update(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    active = train.build_model(base_model(), cfg)
    base = active.base
    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    clocks = [0] * base.depth
    row = train.update(active, optimizer, adapters, TOKENS, TOKENS.roll(-1, 1),
                       torch.ones_like(TOKENS, dtype=torch.bool), 1, cfg, clocks)
    assert row['probe_sites'] == row['trial_positions'] == 0
    assert clocks == [1] * base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    for layer, gate in zip(base.layers, active.adapters, strict=True):
        for param in (layer.router.weight, layer.expert_w1, layer.expert_w2, layer.attn.o_proj.weight, gate.bias):
            assert torch.isfinite(param.grad).all() and param.grad.count_nonzero()
        assert torch.isfinite(gate.weight.grad).all()
        assert bool(gate.weight.grad.count_nonzero()) == (rule != 'hist_static')
        assert bool(gate.weight.count_nonzero()) == (rule != 'hist_static')
