from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import E1, EVIDENCE_FFN_GATES
from e53_match import soft_match, soft_read
from e65_evidence import evidence_direction, evidence_mixture, evidence_scores, evidence_weights
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def test_direction_projects_actual_difference_in_fp32_and_detaches():
    a = torch.tensor([[[[1., 3.]], [[2., 1.]]]], requires_grad=True)
    b = (a + torch.tensor([[[[2., -1.]], [[0., 1.]]]])).requires_grad_()
    w = torch.diag(torch.tensor([1., 2., 3., 4.])).requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        u = evidence_direction(a, b, w)
    expected = torch.tensor([[[2., -2., 0., 4.]]])
    torch.testing.assert_close(u, expected / expected.norm(dim=-1, keepdim=True))
    assert u.dtype == torch.float32 and not u.requires_grad
    assert not evidence_direction(a, a, w).any()


@pytest.mark.parametrize('rule', EVIDENCE_FFN_GATES)
def test_mixture_and_arbitrary_output_gradient(rule):
    outputs = torch.tensor([[[[3., -1., 2.], [0., 2., 4.]]]], requires_grad=True)
    p = torch.tensor([[[.75, .25]]], requires_grad=True)
    q = torch.tensor([[[.25, .75]]], requires_grad=True)
    u = torch.tensor([[[.6, .8, 0.]]], requires_grad=True)
    grad = torch.tensor([[[2., -3., 4.]]])
    axis = u.detach().roll(1, dims=-1) if rule == 'ev_rotate' else u.detach()
    if rule == 'ev_scalar':
        parallel = grad
        expected = (outputs * q.unsqueeze(-1)).sum(-2)
    else:
        parallel = axis * (grad * axis).sum(-1, keepdim=True)
        projection = axis.unsqueeze(-2) * (outputs * axis.unsqueeze(-2)).sum(-1, keepdim=True)
        expected = ((outputs - projection) * p.unsqueeze(-1) + projection * q.unsqueeze(-1)).sum(-2)
    actual = evidence_mixture(outputs, p, q, u, rule)
    torch.testing.assert_close(actual, expected)
    got, dp, dq, du = torch.autograd.grad(actual, (outputs, p, q, u), grad, allow_unused=True)
    expected_grad = p.unsqueeze(-1) * (grad - parallel).unsqueeze(-2) + q.unsqueeze(-1) * parallel.unsqueeze(-2)
    torch.testing.assert_close(got, expected_grad)
    torch.testing.assert_close(dp, (outputs * (grad - parallel).unsqueeze(-2)).sum(-1))
    torch.testing.assert_close(dq, (outputs * parallel.unsqueeze(-2)).sum(-1))
    assert du is None
    if rule != 'ev_scalar':
        native = (outputs * p.unsqueeze(-1)).sum(-2)
        torch.testing.assert_close(evidence_mixture(outputs, p, q, torch.zeros_like(u), rule), native, atol=0., rtol=0.)


@pytest.mark.parametrize('rule', EVIDENCE_FFN_GATES)
def test_router_keeps_primary_and_dispatches_only_the_selected_pair(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected')
    layer, gate = model.base.layers[0], model.adapters[0].evidence
    x = torch.ones(1, 1, layer.dim, requires_grad=True)
    u = F.one_hot(torch.tensor([[0]]), layer.dim).float().requires_grad_()
    mass = torch.tensor([[.8]], requires_grad=True)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([.6, .4, .3, -.9])
        gate.bias.copy_(torch.tensor([-1., -.1, .9, -.3]))
    native = F.linear(x, layer.router.weight)
    corrected = evidence_scores(native, x, gate, u, mass, rule)
    torch.testing.assert_close(corrected, native + .8 * gate.bias.tanh())
    inputs = (x, u, mass)
    dx, du, dm = torch.autograd.grad(corrected.sum(), inputs, allow_unused=True)
    torch.testing.assert_close(dx, layer.router.weight.sum(0).view_as(x))
    assert du is dm is None
    with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
        output, aux, loads, routes, traced, counts = sparse.sparse_ffn(layer, x, gate, rule, evidence=(u, mass))
    dispatch.assert_called_once()
    partner = 1 if rule == 'ev_fixed' else 2
    assert routes.tolist() == [[[0, partner]]] and tuple(map(sum, counts)) == (2,)
    p, q = evidence_weights(native, corrected, routes)
    torch.testing.assert_close(traced, p)
    assert not torch.equal(p, q)
    torch.testing.assert_close(aux, 4 * (loads * native.softmax(-1).mean((0, 1))).sum())
    values, _ = sparse.dispatch(layer, x, routes)
    torch.testing.assert_close(output, evidence_mixture(values, p, q, u, rule))
    probe = torch.arange(1, x.numel() + 1, dtype=x.dtype).view_as(x)
    grads = torch.autograd.grad((output * probe).sum(), (x, gate.weight, gate.bias, layer.expert_w2, u, mass),
                                allow_unused=True)
    assert grads[-2:] == (None, None)
    assert all(g.isfinite().all() and g.count_nonzero() for g in grads[:4])
    assert not grads[3][[i for i in range(4) if i not in (0, partner)]].any()


@pytest.mark.parametrize('rule', EVIDENCE_FFN_GATES)
@torch.no_grad()
def test_config_budget_zero_start_and_cached_prefix(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected', v_scale=.5)
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(ffn_execution=None), dict(ffn_write='native'),
                    dict(gate_signal='prior_read'), dict(mix_credit='echo_cut', mix_extra=.5)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    rng = torch.get_rng_state()
    model = train.build_model(base, cfg).eval()
    reference = E1(base, 'continuous', reuse_gate='soft_detach', ffn_execution='selected').eval()
    assert torch.equal(rng, torch.get_rng_state())
    assert all(not param.any() and param.dtype == torch.float32 for param in model.adapters.parameters())
    assert all('evidence' not in key for key in reference.state_dict())
    for gate, old in zip(model.adapters, reference.adapters, strict=True):
        gate.bias.fill_(.45)
        old.bias.copy_(gate.bias)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] - train.parameter_budget(reference)['adapter_total'] == base.depth * base.experts * (base.dim + 1)
    settings = train.reuse_gate_settings(cfg)
    assert settings['read_rule'] == 'soft_detach' and 'Trace weights report p' in settings['mixture_weights']
    assert 'additional FP32 D-by-D' in train.selected_ffn_budget(cfg)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    optimizer = train.adapter_optimizer(model, cfg['adapter_lr'])
    for i, group in enumerate(optimizer.param_groups):
        assert set(group['params']) == set(model.adapters[i].parameters()) and group['lr'] == cfg['adapter_lr']
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(model, X, trace=True), sparse.forward(reference, X, trace=True))
    for gate in model.adapters:
        gate.evidence.bias.copy_(torch.tensor([-.3, .4, -.15, .1]))
    clone = train.build_model(base_model(), cfg).eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    with (patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
          patch.object(sparse, 'soft_read', wraps=soft_read) as reading,
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa):
        full = sparse.forward(model, X, cache=(), trace=True)
    matching.assert_called_once()
    assert matching.call_args.args[1:] == (0, 'soft_detach')
    assert reading.call_count == sdpa.call_count == base.depth
    assert all(call.args[4] == 'soft_detach' for call in reading.call_args_list)
    assert full['dispatch_counts'].shape == (base.depth, 1, base.experts)
    assert full['dispatch_counts'].sum(-1).eq(2 * X.numel()).all()
    train.verify_tree(full['logits'], clone(X)['logits'])
    changed = X.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
    other = sparse.forward(model, changed, trace=True)
    pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
    for t in range(2, X.shape[1]):
        pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
        assert torch.equal(pieces[-1]['cache'].tokens, X[:, :t + 1])
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(other[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(torch.cat([part[key] for part in pieces], dim=axis), full[key], atol=2e-6, rtol=2e-5)
