from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e50_feature import feature_scores
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', model.FEATURE_GATES)
@torch.no_grad()
def test_config_budget_zero_start_and_single_dispatch(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(active)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * base.experts * (base.dim + 1)
    assert 'one dispatch of 2N assignments' in train.selected_ffn_budget(cfg)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    assert all(not parameter.any() for parameter in active.adapters.parameters())
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            expected = sparse.forward(native, X, trace=True)
            with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
                actual = sparse.forward(active, X, trace=True)
            assert dispatch.call_count == base.depth
            assert actual['dispatch_counts'].sum(-1).eq(2 * X.numel()).all()
            train.verify_tree(actual, expected)


@pytest.mark.parametrize('rule', model.FEATURE_GATES)
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_feature_scores_dispatch_and_gradients_match_expanded_reference(rule, dtype):
    base = base_model().to(dtype=dtype)
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts, dtype=dtype)
    x = torch.ones(1, 3, base.dim, dtype=dtype, requires_grad=True)
    residual = torch.linspace(.6, 1.4, x.numel(), dtype=dtype).reshape_as(x).requires_grad_()
    read = torch.linspace(.8, 1.2, x.numel(), dtype=dtype).reshape_as(x).requires_grad_()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = x.new_tensor([.6, .4, .35, -.9])
        gate.weight.fill_(.01)
        gate.weight[2, 0] = .3
        gate.bias.copy_(x.new_tensor([.03, -.05, .17, -.02]))

    def normalize(value):
        value = value.detach().float()
        return (value * (value.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).to(dtype)

    v = normalize(read)
    u = torch.ones_like(v) if rule == 'feat_static' else normalize(read if rule == 'feat_self' else residual)
    w, b = gate.weight, gate.bias
    if rule == 'feat_shared':
        w, b = w.mean(0).expand_as(w), b.mean().expand_as(b)
    y = x.unsqueeze(-2) + 4. * (u.unsqueeze(-2) * w + b[:, None]) * v.unsqueeze(-2)
    native = layer.router(x)
    scores = (y * layer.router.weight).sum(-1)
    ranking = native if rule == 'feat_fixed' else scores
    routes = ranking.topk(2, sorted=True).indices
    if rule in ('feat_pair', 'feat_fixed'):
        assert routes[0, 0].tolist() == ([2, 0] if rule == 'feat_pair' else [0, 1])
    weights = scores.gather(-1, routes).softmax(-1)
    selected = x.unsqueeze(-2).expand(-1, -1, 2, -1) if rule == 'feat_select' else y.gather(
        -2, routes.unsqueeze(-1).expand(*routes.shape, base.dim))
    hidden = F.gelu(torch.einsum('btsd,btsdh->btsh', selected, layer.expert_w1[routes]))
    values = torch.einsum('btsh,btshd->btsd', hidden, layer.expert_w2[routes])
    expected = (values * weights.unsqueeze(-1)).sum(-2)

    actual_scores, _ = feature_scores(native, layer.router.weight, residual, read, gate, rule)
    torch.testing.assert_close(actual_scores, scores)
    with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        actual, aux, loads, actual_routes, actual_weights, counts = sparse.sparse_ffn(
            layer, x, gate, rule, residual=residual, read=read)
    dispatch.assert_called_once()
    if rule == 'feat_select':
        assert dispatch.call_args.args[1] is x and not dispatch.call_args.kwargs
    else:
        assert dispatch.call_args.kwargs == {'per_slot': True}
        torch.testing.assert_close(dispatch.call_args.args[1], selected)
    train.verify_tree(actual_routes, routes)
    torch.testing.assert_close(actual_weights, weights)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    expected_counts = routes.flatten().bincount(minlength=base.experts)
    assert counts == (expected_counts.tolist(),)
    torch.testing.assert_close(loads, expected_counts.to(dtype) / (2 * x.shape[0] * x.shape[1]))
    torch.testing.assert_close(aux, base.experts * (loads * native.softmax(-1).mean((0, 1))).sum())
    assert torch.autograd.grad(aux, (gate.weight, gate.bias), allow_unused=True, retain_graph=True) == (None, None)
    params = (x, layer.router.weight, gate.weight, gate.bias, layer.expert_w1, layer.expert_w2, residual, read)
    grads = torch.autograd.grad(actual.square().sum(), params, allow_unused=True)
    reference = torch.autograd.grad(expected.square().sum(), params, allow_unused=True)
    for got, want in zip(grads[:-2], reference[:-2], strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    assert grads[-2:] == reference[-2:] == (None, None)
    assert all(grad.count_nonzero() for grad in grads[:4])


@pytest.mark.parametrize('rule', model.FEATURE_GATES)
@torch.no_grad()
def test_feature_gate_is_causal_and_reuses_native_kv_cache(rule):
    active = model.E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.weight.copy_(torch.linspace(-.025, .025, gate.weight.numel()).reshape_as(gate.weight))
        gate.bias.copy_(torch.tensor([.02, -.03, .04, -.01]))
    with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
        full = sparse.forward(active, X, trace=True)
    assert sdpa.call_count == active.base.depth
    part = sparse.forward(active, X[:, :2], cache=(), trace=True)
    parts = [part]
    for pos in range(2, X.shape[1]):
        assert type(part['cache']) is tuple and len(part['cache']) == active.base.depth
        part = sparse.forward(active, X[:, pos:pos + 1], cache=part['cache'], trace=True)
        parts.append(part)
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % active.base.vocab
    future = sparse.forward(active, changed, trace=True)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        cached = torch.cat([piece[key] for piece in parts], dim=axis)
        torch.testing.assert_close(cached, full[key], atol=2e-6, rtol=2e-5)
        train.verify_tree(future[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3))
