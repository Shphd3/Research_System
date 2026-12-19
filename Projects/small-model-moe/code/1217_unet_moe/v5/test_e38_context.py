from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('rule', model.CONTEXT_FFN_GATES)
@torch.no_grad()
def test_config_and_zero_gate_match_selected_native(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for options in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal='constant'), dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    base = base_model()
    native = model.E1(base, 'standard', ffn_execution='selected')
    active = train.build_model(base, cfg)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert train.reuse_gate_settings(cfg)['delay'] == (2 if rule == 'ctx_lag' else 1)
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(active, X, trace=True), sparse.forward(native, X, trace=True))


@pytest.mark.parametrize('rule', model.CONTEXT_FFN_GATES)
def test_context_formula_dispatch_balance_and_gradients(rule):
    base = base_model()
    layer = base.layers[0]
    gate = torch.nn.Linear(base.dim, base.experts)
    x = torch.ones(1, 4, base.dim, requires_grad=True)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.5, .4, .35, -.8])
        gate.weight.fill_(.01)
        gate.bias.copy_(torch.tensor([.0, -1., 1., .2]))
    delay = 2 if rule == 'ctx_lag' else 1
    prior = torch.cat((torch.zeros_like(x[:, :delay]), x[:, :-delay]), dim=1)
    features = x.detach() / (x.detach().square().mean(-1, keepdim=True) + 1e-6).sqrt()
    alpha = .5 * F.linear(features, gate.weight, gate.bias).tanh()
    if rule == 'ctx_share':
        alpha = alpha.mean(-1, keepdim=True).expand_as(alpha)
    native = F.linear(x, layer.router.weight)
    inputs = x.unsqueeze(-2) + alpha.unsqueeze(-1) * prior.unsqueeze(-2)
    contextual = (inputs * layer.router.weight).sum(-1)
    ranking = native if rule in ('ctx_weight', 'ctx_input') else contextual
    routes = ranking.topk(2, sorted=True).indices
    if rule in ('ctx_pair', 'ctx_gate', 'ctx_lag'):
        assert routes[0, delay].tolist() == [0, 2]
    scores = native if rule == 'ctx_input' else contextual
    weights = scores.gather(-1, routes).softmax(-1)
    if rule == 'ctx_gate':
        inputs = x.unsqueeze(-2).expand_as(inputs)
    selected = inputs.gather(-2, routes.unsqueeze(-1).expand(*routes.shape, base.dim))
    hidden = F.gelu(torch.einsum('btsd,btsdh->btsh', selected, layer.expert_w1[routes]))
    values = torch.einsum('btsh,btshd->btsd', hidden, layer.expert_w2[routes])
    expected = (values * weights.unsqueeze(-1)).sum(-2)

    with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        output, aux, loads, actual_routes, actual_weights, counts = sparse.sparse_ffn(layer, x, gate, rule)
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs == {'per_slot': True}
    torch.testing.assert_close(dispatch.call_args.args[1], selected)
    train.verify_tree(actual_routes, routes)
    torch.testing.assert_close(actual_weights, weights)
    assert counts == (routes.flatten().bincount(minlength=base.experts).tolist(),)
    assert sum(counts[0]) == 2 * x.shape[1]
    torch.testing.assert_close(loads, native.new_tensor(counts[0]) / (2 * x.shape[1]))
    torch.testing.assert_close(aux, base.experts * (loads * native.softmax(-1).mean((0, 1))).sum())
    torch.testing.assert_close(output, expected)
    params = (x, layer.router.weight, gate.weight, gate.bias)
    actual = torch.autograd.grad(output[:, delay].sum(), params, allow_unused=True)
    reference = torch.autograd.grad(expected[:, delay].sum(), params, allow_unused=True)
    for got, want in zip(actual, reference, strict=True):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    assert actual[0][:, 0].count_nonzero() and actual[2].count_nonzero()


@pytest.mark.parametrize('rule', model.CONTEXT_FFN_GATES)
def test_update_and_one_token_prefill(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    active = train.build_model(base_model(), cfg)
    optimizer = torch.optim.AdamW(active.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(active, cfg['adapter_lr'])
    steps = [0] * active.base.depth
    row = train.update(active, optimizer, adapters, X, X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool),
                       1, cfg, steps)
    assert row['trial_positions'] == 0 and steps == [1] * active.base.depth
    train.clock(adapters, active.adapters.parameters(), 1)
    assert all(param.grad.isfinite().all() and param.grad.count_nonzero() for param in active.adapters.parameters())

    active.eval()
    with torch.no_grad():
        full = sparse.forward(active, X, trace=True)
        current = sparse.forward(active, X[:, :1], cache=(), trace=True)
        parts = [current]
        for position in range(1, X.shape[1]):
            current = sparse.forward(active, X[:, position:position + 1], cache=current['cache'], trace=True)
            parts.append(current)
        changed = X.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % active.base.vocab
        future = sparse.forward(active, changed, trace=True)
    delay = 2 if rule == 'ctx_lag' else 1
    for end, part in enumerate(parts, 1):
        cache = part['cache']
        assert isinstance(cache, sparse.ContextCache)
        assert len(cache.ffn) == active.base.depth
        for ffn in cache.ffn:
            for tensor in ffn:
                assert tensor.shape[1] == min(delay, end)
                assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([part[key] for part in parts], dim=axis), full[key], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(future[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3), atol=0., rtol=0.)
