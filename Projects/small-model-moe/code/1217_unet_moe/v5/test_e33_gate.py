import math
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


@pytest.mark.parametrize('rule', model.VECTOR_GATES)
def test_selected_only_and_full_gate_budget(rule):
    plain = recipe(rule, None)
    cfg = dict(plain, ffn_execution='selected', row_source='input', row_scope='all', row_scale=1.5,
               mix_credit='first_tail', mix_extra=.25)
    train.validate_config(cfg)
    active = train.build_model(base_model(), cfg)
    assert rule not in model.PRIMARY_EXPERT_GATES
    for invalid in (plain, dict(cfg, mode='standard'), dict(cfg, mode='split'),
                    dict(cfg, ffn_execution='dense'), dict(cfg, gate_signal='constant')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
        with pytest.raises(AssertionError):
            train.build_model(base_model(), invalid)
    base = active.base
    arch = {name: getattr(base, name) for name in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    relative = train.build_model(base, dict(cfg, reuse_gate='ffn_relative_read'))
    budget = train.parameter_budget(active)
    assert budget == train.parameter_budget(relative) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * 4 * (base.dim + 1)
    assert train.ffn_execution_settings(cfg)['dispatch'] == ['Native Top-2 dispatches 2N assignments in one pass.']
    assert 'two selected gate rows per token' in train.selected_ffn_budget(cfg)
    assert train.reuse_gate_settings(cfg)['signal']['signal'] == rule


@pytest.mark.parametrize('rule', model.VECTOR_GATES)
@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_zero_gate_matches_native_selected_exactly(rule, bf16):
    base = base_model()
    native = model.E1(base, 'standard', ffn_execution='selected')
    gated = model.E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected')
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = sparse.forward(native, X, trace=True)
        actual = sparse.forward(gated, X, trace=True)
        torch.testing.assert_close(gated(X)['logits'], expected['logits'], atol=0., rtol=0.)
    for key in ('logits', 'routes', 'loads', 'aux', 'dispatch_counts'):
        train.verify_tree(actual[key], expected[key])
    train.verify_tree(actual['weights'], expected['weights'].unsqueeze(-1).expand_as(actual['weights']))


@pytest.mark.parametrize('rule', model.VECTOR_GATES)
def test_mixture_formula_and_detached_signals(rule):
    routes = torch.tensor([[[2, 0]]])
    scores = torch.tensor([[[.3, -.4]]], requires_grad=True)
    x = torch.tensor([[[1., 2., -3.]]], requires_grad=True)
    values = torch.tensor([[[[1., -2., 3.], [4., 1., -2.]]]], requires_grad=True)
    gate = torch.nn.Linear(3, 4)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.2, -.3, .4], [1., 1., 1.], [-.1, .4, .6], [2., 2., 2.]]))
        gate.bias.copy_(torch.tensor([.1, .2, -.3, .4]))
    weights = sparse.vector_mix_weights(scores, routes, x, values, gate, rule)
    expected_logits = []
    for slot, expert in enumerate((2, 0)):
        signal = [1., 1., 1.]
        if rule != 'ffmix_bias':
            raw = x[0, 0].tolist() if rule == 'ffmix_input' else values[0, 0, slot].tolist()
            rms = math.sqrt(sum(value * value for value in raw) / 3 + 1e-6)
            signal = [value / rms for value in raw]
        terms = [weight * value for weight, value in zip(gate.weight[expert].tolist(), signal, strict=True)]
        if rule == 'ffmix_scalar':
            terms = [sum(terms) / math.sqrt(3)] * 3
        bias = gate.bias[expert].item()
        expected_logits.append([scores[0, 0, slot].item() + .5 * math.tanh(term + bias) for term in terms])
    expected = torch.tensor(expected_logits).softmax(dim=0)
    assert weights.shape == values.shape and weights.dtype == torch.float32
    torch.testing.assert_close(weights[0, 0], expected)
    d_x, d_values, d_scores, d_gate, d_bias = torch.autograd.grad(
        weights[..., 0, 0].sum(), (x, values, scores, gate.weight, gate.bias), allow_unused=True)
    assert d_x is None and d_values is None
    assert d_scores.count_nonzero() == 2
    assert d_gate[[2, 0]].count_nonzero() and d_bias[[2, 0]].count_nonzero() == 2
    assert not d_gate[[1, 3]].any() and not d_bias[[1, 3]].any()


@pytest.mark.parametrize('rule', model.VECTOR_GATES)
def test_one_dispatch_and_native_balance_with_nonzero_gate(rule):
    base = base_model()
    gated = model.E1(base, 'continuous', reuse_gate=rule, ffn_execution='selected')
    layer, gate = base.layers[0], gated.adapters[0]
    x = layer.norm2(base.tok_emb(X))
    with torch.no_grad():
        gate.weight.copy_(torch.linspace(-.5, .5, gate.weight.numel()).reshape_as(gate.weight))
        gate.bias.copy_(torch.tensor([.1, -.1, .2, -.2]))
    native = sparse.sparse_ffn(layer, x, None, None)
    dispatched = []
    original = sparse.dispatch

    def record(layer, x, routes):
        values, counts = original(layer, x, routes)
        dispatched.append(values)
        return values, counts

    with patch.object(sparse, 'dispatch', side_effect=record) as dispatch:
        output, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule)
    dispatch.assert_called_once()
    (values,) = dispatched
    train.verify_tree((aux, loads, routes, counts), (*native[1:4], native[5]))
    assert len(counts) == 1 and sum(counts[0]) == 2 * X.numel()
    train.verify_tree(dispatch.call_args.args[-1], routes)
    train.verify_tree(output, (values * weights).sum(dim=-2))
    assert not torch.equal(output, native[0])


@pytest.mark.parametrize('rule', model.VECTOR_GATES)
def test_training_update_and_cached_decode(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected', mix_credit='first_tail', mix_extra=.25,
               row_source='input', row_scope='all', row_scale=1.5)
    active = train.build_model(base_model(), cfg)
    base = active.base
    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    groups = train.credit_groups(np.arange(base.vocab) % 3, X.device, cfg)
    steps = [0] * base.depth
    row = train.update(active, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                       1, cfg, steps, groups=groups)
    assert steps == [1] * base.depth and row['credit_count'] > 0
    for layer, gate in zip(base.layers, active.adapters, strict=True):
        for parameter in (gate.weight, gate.bias, layer.router.weight, layer.expert_w1, layer.expert_w2):
            assert torch.isfinite(parameter.grad).all() and parameter.grad.count_nonzero()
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
    for (key, value), (early_key, early_value) in zip(pieces[-1]['cache'], prefix['cache'], strict=True):
        assert key.shape[-2] == value.shape[-2] == X.shape[1]
        train.verify_tree((key[..., :2, :], value[..., :2, :]), (early_key, early_value))
