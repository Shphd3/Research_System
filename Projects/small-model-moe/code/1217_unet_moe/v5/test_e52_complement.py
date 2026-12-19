from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import COMPLEMENT_GATES, E1
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', COMPLEMENT_GATES)
@torch.no_grad()
def test_config_budget_zero_start_and_tied_routes(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for change in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                   dict(gate_signal=None), dict(ffn_write='native'), dict(router_credit='lm')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **change))
    base = base_model()
    for layer in base.layers:
        layer.router.weight.zero_()
    model = train.build_model(base, cfg).eval()
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(model) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert train.parameter_budget(model)['adapter_total'] == base.depth * base.experts * (base.dim + 1)
    assert all(not p.any() for p in model.adapters.parameters())
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 2
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            expected = sparse.forward(native, X, trace=True)
            actual = sparse.forward(model, X, trace=True)
        for key in ('routes', 'weights', 'loads', 'aux'):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        tolerance = dict(atol=2e-3, rtol=2e-3) if bf16 else dict(atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual['logits'], expected['logits'], **tolerance)
        counts = actual['dispatch_counts']
        assert counts.shape == (base.depth, 2, base.experts)
        assert counts.sum(-1).eq(X.numel()).all()
        torch.testing.assert_close(counts.sum(1), expected['dispatch_counts'].squeeze(1))


@pytest.mark.parametrize('rule', COMPLEMENT_GATES)
def test_nonzero_partner_increment_and_gradients_match_explicit_reference(rule):
    layer = base_model().layers[0]
    gate = torch.nn.Linear(layer.dim, layer.experts)
    x = torch.linspace(.8, 1.2, 3 * layer.dim).reshape(1, 3, layer.dim).requires_grad_()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.6, .4, .35, -.9])
        gate.weight.copy_(torch.linspace(-.02, .02, gate.weight.numel()).reshape_as(gate.weight))
        gate.bias.copy_(torch.tensor([.03, -.08, .32, -.02]))
    fixed = rule in ('cmp_fixed', 'cmp_input_fixed')
    partner = 1 if fixed else 2

    def expert(index):
        return F.gelu(x @ layer.expert_w1[index]) @ layer.expert_w2[index]

    first, second = expert(0), expert(partner)
    if rule == 'cmp_static':
        u = torch.ones_like(x)
    else:
        signal = (x if rule in ('cmp_input', 'cmp_input_fixed') else first).detach()
        u = signal / (signal.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    d = 4. * (u * gate.weight[partner] + gate.bias[partner])
    native = F.linear(x, layer.router.weight)
    scored = ((1. + d) * x * layer.router.weight[partner]).sum(-1)
    p = torch.stack((native[..., 0], scored), -1).softmax(-1)
    delta = .25 * (4. * d).tanh() * second
    if rule == 'cmp_atten':
        delta = delta * p[..., 1:]
    expected = first * p[..., :1] + second * p[..., 1:] + delta

    original_matmul = torch.Tensor.__matmul__
    rows = []

    def matmul(left, right):
        rows.append(left.shape[0])
        return original_matmul(left, right)

    with patch.object(torch.Tensor, '__matmul__', new=matmul), patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        actual, aux, loads, routes, weights, counts = sparse.sparse_ffn(layer, x, gate, rule)
    assert dispatch.call_count == 2
    assert rows == [x.shape[1]] * 4
    assert all(call.args[1] is x and not call.kwargs for call in dispatch.call_args_list)
    assert routes[..., 0].eq(0).all() and routes[..., 1].eq(partner).all()
    assert native.topk(2).indices[..., 1].eq(1).all()
    assert counts == tuple(torch.bincount(slot.flatten(), minlength=layer.experts).tolist() for slot in routes.unbind(-1))
    torch.testing.assert_close(loads, F.one_hot(routes, layer.experts).float().mean((0, 1, 2)))
    torch.testing.assert_close(aux, layer.experts * (loads * native.softmax(-1).mean((0, 1))).sum())
    torch.testing.assert_close(weights, p)
    torch.testing.assert_close(actual, expected)
    params = (x, layer.router.weight, gate.weight, gate.bias, layer.expert_w1, layer.expert_w2)
    grads = torch.autograd.grad(actual.square().sum(), params)
    ref = torch.autograd.grad(expected.square().sum(), params)
    for got, want in zip(grads, ref, strict=True):
        assert got.count_nonzero()
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', COMPLEMENT_GATES)
def test_full_forward_and_cached_decode_agree_with_nonzero_gate(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    with torch.no_grad():
        for gate in model.adapters:
            gate.weight.copy_(torch.linspace(-.025, .025, gate.weight.numel()).reshape_as(gate.weight))
            gate.bias.copy_(torch.tensor([.02, -.03, .04, -.01]))
        with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
            full = sparse.forward(model, X, trace=True)
        assert sdpa.call_count == model.base.depth
        torch.testing.assert_close(model(X)['logits'], full['logits'], atol=0, rtol=0)
        pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
        for t in range(2, X.shape[1]):
            pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
    assert all(type(piece['cache']) is tuple and len(piece['cache']) == model.base.depth for piece in pieces)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        actual = torch.cat([piece[key] for piece in pieces], dim=axis)
        torch.testing.assert_close(actual, full[key], atol=2e-6, rtol=2e-5)
