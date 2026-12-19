from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', model.SUPPLY_GATES)
def test_supply_formula_and_gradients(rule):
    x = torch.tensor([[[.3, -.4, .5]]], requires_grad=True)
    residual = torch.tensor([[[1., 2., -3.]]], requires_grad=True)
    read = torch.tensor([[[-2., 3., 1.]]], requires_grad=True)
    routes = torch.tensor([[[2, 0]]])
    probabilities = torch.tensor([[[.75, .25]]], requires_grad=True)
    gate = torch.nn.Linear(3, 4)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.2, -.3, .4], [1., 1., 1.], [-.1, .4, .6], [2., 2., 2.]]))
        gate.bias.copy_(torch.tensor([.1, .2, -.3, .4]))

    def normalize(vector):
        return vector / (vector.square().sum(-1, keepdim=True) / 3 + 1e-6).sqrt()

    if rule == 'supply_static':
        signal = torch.ones_like(residual)
    else:
        signal = normalize((read if rule == 'supply_self' else residual).detach())
    primary = .5 * (signal @ gate.weight[2] + gate.bias[2]).tanh()
    partner = .5 * (signal @ gate.weight[0] + gate.bias[0]).tanh()
    mean = .75 * primary + .25 * partner
    direction = normalize(x if rule == 'supply_mix' else read)
    offsets = (mean, mean) if rule == 'supply_shared' else (primary - mean, partner - mean)
    expected = torch.stack([x + offset[..., None] * direction for offset in offsets], dim=-2)
    actual = sparse.supply_expert_inputs(x, residual, read, routes, probabilities, gate, rule)
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(actual[..., 0, :], x)
    weighted_input = (actual * probabilities.detach().unsqueeze(-1)).sum(-2)
    if rule == 'supply_shared':
        train.verify_tree(actual[..., 0, :], actual[..., 1, :])
        torch.testing.assert_close(weighted_input, x + mean[..., None] * direction)
    else:
        torch.testing.assert_close(weighted_input, x)

    parameters = (x, residual, read, probabilities, gate.weight, gate.bias)
    actual_grad = torch.autograd.grad(actual[..., 0, :].sum(), parameters, allow_unused=True)
    expected_grad = torch.autograd.grad(expected[..., 0, :].sum(), parameters, allow_unused=True)
    for actual_part, expected_part in zip(actual_grad, expected_grad, strict=True):
        if expected_part is None:
            assert actual_part is None
        else:
            torch.testing.assert_close(actual_part, expected_part)
    assert actual_grad[1] is None and actual_grad[3] is None
    assert actual_grad[4][[2, 0]].count_nonzero() and actual_grad[5][[2, 0]].count_nonzero() == 2
    assert not actual_grad[4][[1, 3]].any() and not actual_grad[5][[1, 3]].any()


@pytest.mark.parametrize('rule', model.SUPPLY_GATES)
@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_zero_supply_matches_native_selected_exactly(rule, bf16):
    base = base_model()
    native = model.E1(base, 'standard', ffn_execution='selected')
    gated = model.E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected')
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = sparse.forward(native, X, trace=True)
        actual = sparse.forward(gated, X, trace=True)
        train.verify_tree(gated(X)['logits'], expected['logits'])
    train.verify_tree(actual, expected)


@pytest.mark.parametrize('rule', model.SUPPLY_GATES)
@torch.no_grad()
def test_supply_dispatches_two_slots_with_native_router_and_balance(rule):
    base = base_model()
    gated = model.E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected')
    layer, gate = base.layers[0], gated.adapters[0]
    residual = base.tok_emb(X)
    read = residual.roll(1, -1)
    x = layer.norm2(residual + read)
    gate.weight.copy_(torch.linspace(-.5, .5, gate.weight.numel()).reshape_as(gate.weight))
    gate.bias.copy_(torch.tensor([.1, -.1, .2, -.2]))
    native = sparse.sparse_ffn(layer, x, None, None)
    original = torch.Tensor.__matmul__
    banks = {bank[expert].data_ptr(): (expert, projection)
             for projection, bank in enumerate((layer.expert_w1, layer.expert_w2))
             for expert in range(layer.experts)}
    calls = []

    def matmul(left, right):
        calls.append((*banks[right.data_ptr()], left.shape[0]))
        return original(left, right)

    with (patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch,
          patch.object(torch.Tensor, '__matmul__', matmul)):
        actual = sparse.sparse_ffn(layer, x, gate, rule, residual=residual, read=read)
    output, _, _, routes, weights, counts = actual
    train.verify_tree(actual[1:], native[1:])
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs == {'per_slot': True}
    assert len(counts) == 1 and sum(counts[0]) == 2 * X.numel()
    assert calls == [(expert, projection, rows) for expert, rows in enumerate(counts[0]) if rows
                     for projection in (0, 1)]
    inputs = dispatch.call_args.args[1]
    expected_values = []
    for slot in range(2):
        ids = routes[..., slot]
        hidden = torch.nn.functional.gelu(torch.einsum('btd,btdh->bth', inputs[..., slot, :], layer.expert_w1[ids]))
        expected_values.append(torch.einsum('bth,bthd->btd', hidden, layer.expert_w2[ids]))
    expected = (torch.stack(expected_values, dim=-2) * weights.unsqueeze(-1)).sum(-2)
    torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
    assert not torch.equal(output, native[0])


@pytest.mark.parametrize('rule', model.SUPPLY_GATES)
def test_supply_config_training_and_cached_decode(rule):
    plain = recipe(rule, None)
    cfg = dict(plain, ffn_execution='selected', row_source='input', row_scope='all', row_scale=1.5,
               mix_credit='first_tail', mix_extra=.25)
    train.validate_config(cfg)
    for invalid in (plain, dict(cfg, mode='standard'), dict(cfg, mode='split'),
                    dict(cfg, ffn_execution='dense'), dict(cfg, gate_signal='constant')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
        with pytest.raises(AssertionError):
            train.build_model(base_model(), invalid)
    assert rule not in (*model.VECTOR_GATES, *model.PRIMARY_EXPERT_GATES)
    assert train.ffn_execution_settings(cfg)['dispatch'] == ['Native Top-2 dispatches 2N assignments in one pass.']
    assert 'scores all four experts' in train.selected_ffn_budget(cfg)
    assert train.reuse_gate_settings(cfg)['signal']['signal'] == rule
    active = train.build_model(base_model(), cfg)
    base = active.base
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate='ffmix_value')
    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    groups = train.credit_groups(np.arange(base.vocab) % 3, X.device, cfg)
    steps = [0] * base.depth
    row = train.update(active, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                       1, cfg, steps, groups=groups)
    assert steps == [1] * base.depth and row['credit_count'] > 0
    for layer, gate in zip(base.layers, active.adapters, strict=True):
        for param in (gate.weight, gate.bias, layer.router.weight, layer.attn.o_proj.weight,
                      layer.expert_w1, layer.expert_w2):
            assert torch.isfinite(param.grad).all() and param.grad.count_nonzero()
        assert gate.weight.count_nonzero()

    active.eval()
    with torch.no_grad():
        full = sparse.forward(active, X, trace=True)
        prefix = sparse.forward(active, X[:, :2], cache=(), trace=True)
        pieces = [prefix]
        for position in range(2, X.shape[1]):
            pieces.append(sparse.forward(active, X[:, position:position + 1], cache=pieces[-1]['cache'], trace=True))
    for key, axis in (('logits', 1), ('weights', 2)):
        torch.testing.assert_close(torch.cat([part[key] for part in pieces], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
    train.verify_tree(torch.cat([part['routes'] for part in pieces], dim=2), full['routes'])
    for (key, value), (prefix_key, prefix_value) in zip(pieces[-1]['cache'], prefix['cache'], strict=True):
        assert key.shape[-2] == value.shape[-2] == X.shape[1]
        train.verify_tree((key[..., :2, :], value[..., :2, :]), (prefix_key, prefix_value))
