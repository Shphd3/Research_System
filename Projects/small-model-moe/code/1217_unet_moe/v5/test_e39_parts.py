import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e39_parts as parts
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


@pytest.mark.parametrize('rule', model.PART_GATES)
@torch.no_grad()
def test_config_and_bitwise_zero_gate(rule):
    cfg = config(rule)
    train.validate_config(cfg)
    for options in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal='constant'), dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    base = base_model()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    active = train.build_model(base, cfg).eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert rule not in model.SELECTED_ONLY_FFN_GATES
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            expected = sparse.forward(native, X, trace=True)
            actual = sparse.forward(active, X, trace=True)
        for name in ('logits', 'aux', 'loads'):
            train.verify_tree(actual[name], expected[name])
        for name in ('routes', 'weights', 'dispatch_counts'):
            train.verify_tree(actual[name], expected[name].expand_as(actual[name]) if name == 'dispatch_counts'
                              else expected[name].unsqueeze(-2).expand_as(actual[name]))


def expanded_reference(layer, x, gate, rule):
    features = x.detach() / (x.detach().square().mean(-1, keepdim=True) + 1e-6).sqrt()
    left, right = features.chunk(2, dim=-1)
    if rule == 'part_cross':
        left, right = (left + right) / math.sqrt(2.), (left - right) / math.sqrt(2.)
    native = F.linear(x, layer.router.weight)
    delta = torch.stack([.5 * (feature @ weight.T + gate.bias).tanh()
                         for feature, weight in zip((left, right), gate.weight.chunk(2, dim=-1), strict=True)], dim=-2)
    if rule == 'part_tied':
        delta = delta.mean(-2, keepdim=True).expand_as(delta)
    scores = native.unsqueeze(-2) + delta
    ranking = native.unsqueeze(-2).expand_as(scores) if rule == 'part_weight' else scores
    routes = ranking.topk(2, sorted=True).indices
    weights = scores.gather(-1, routes).softmax(-1)
    outputs = []
    for group, (w1, w2) in enumerate(zip(layer.expert_w1.chunk(2, dim=-1),
                                         layer.expert_w2.chunk(2, dim=1), strict=True)):
        hidden = F.gelu(torch.einsum('btd,edh->bteh', x, w1))
        values = torch.einsum('bteh,ehd->bted', hidden, w2)
        selected = values.gather(2, routes[..., group, :].unsqueeze(-1).expand(-1, -1, -1, x.shape[-1]))
        outputs.append((selected * weights[..., group, :].unsqueeze(-1)).sum(-2))
    return outputs[0] + outputs[1], routes, weights


@pytest.mark.parametrize('rule', model.PART_GATES)
def test_split_dispatch_matches_expanded_value_and_gradient(rule):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.linspace(.8, 1.2, 4).view(1, 4, 1).expand(-1, -1, base.dim).clone().requires_grad_()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.6, .4, .35, -.9])
        gate.bias.zero_()
        gate.weight.zero_()
        gate.weight[1, 0], gate.weight[2, 0] = -1., 1.
        gate.weight[1, base.dim // 2], gate.weight[2, base.dim // 2] = 1., -1.
    expected, routes, weights = expanded_reference(layer, x, gate, rule)
    expected_pairs = {
        'part_split': [[2, 0], [1, 0]],
        'part_tied': [[0, 1], [0, 1]],
        'part_weight': [[0, 1], [0, 1]],
        'part_cross': [[2, 0], [0, 1]],
    }
    assert routes[0, 0].tolist() == expected_pairs[rule]
    with patch.object(parts, 'dispatch_pairs', wraps=parts.dispatch_pairs) as dispatch:
        output, aux, loads, actual_routes, actual_weights, counts = sparse.sparse_ffn(layer, x, gate, rule)
    dispatch.assert_called_once()
    train.verify_tree(actual_routes, routes)
    torch.testing.assert_close(actual_weights, weights)
    expected_counts = F.one_hot(routes, base.experts).sum((0, 1, 3))
    assert counts == expected_counts.tolist() and [sum(group) for group in counts] == [8, 8]
    torch.testing.assert_close(loads, expected_counts.float().mean(0) / 8)
    native = F.linear(x, layer.router.weight).softmax(-1)
    torch.testing.assert_close(aux, base.experts * (loads * native.mean((0, 1))).sum())
    torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
    params = (x, layer.router.weight, layer.expert_w1, layer.expert_w2, gate.weight, gate.bias)
    upstream = torch.linspace(-.3, .4, output.numel()).reshape_as(output)
    actual_grads = torch.autograd.grad(output, params, upstream)
    expected_grads = torch.autograd.grad(expected, params, upstream)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', model.PART_GATES)
def test_training_and_single_token_cache(rule):
    cfg = config(rule)
    active = train.build_model(base_model(), cfg)
    optimizer = torch.optim.AdamW(active.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    clocks = [0] * active.base.depth
    row = train.update(active, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                       1, cfg, clocks)
    assert row['trial_positions'] == 0 and clocks == [1] * active.base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    assert all(param.grad.isfinite().all() and param.grad.count_nonzero() for param in active.adapters.parameters())
    active.eval()
    with torch.no_grad():
        full = sparse.forward(active, X, trace=True)
        current = sparse.forward(active, X[:, :1], cache=(), trace=True)
        cached = [current]
        for position in range(1, X.shape[1]):
            current = sparse.forward(active, X[:, position:position + 1], cache=current['cache'], trace=True)
            cached.append(current)
    depth, batch = active.base.depth, X.shape[0]
    for step in cached:
        assert step['routes'].shape == step['weights'].shape == (depth, batch, 1, 2, 2)
        assert step['dispatch_counts'].shape == (depth, 2, active.base.experts)
        assert step['dispatch_counts'].sum(-1).eq(2 * batch).all()
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([step[key] for step in cached], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
