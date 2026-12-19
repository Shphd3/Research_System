from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import DEMAND_GATES, E1
from e53_match import soft_match, soft_read
from e67_demand import DemandPatch, demand_features, demand_read
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('full,roll', ((False, False), (False, True), (True, False)))
def test_teacher_sign_scale_and_batch_alignment(full, roll):
    delta = torch.tensor([-2., 0., 3., -4., 5., -6., 7., 0., -1., 2., -3., 4.]).reshape(3, 2, 2, 1)
    delta.requires_grad_()
    z = torch.tensor([[0., -1.], [1., -.5], [.5, 0.]], requires_grad=True)
    grad = torch.ones_like(delta)
    grad[0, 1, 0] = 2 / 3  # The two heads cancel at this position.
    grad[1, 1, 1] = 0.
    out = DemandPatch.apply(delta, z, full, roll)
    dz, dd = torch.autograd.grad(out, (z, delta), grad)
    p = z.detach().sigmoid()
    u = torch.tensor([[0., 4.], [-12., 6.], [4., -6.]])
    if roll:
        u = u[[2, 0, 1]]
    scale = torch.ones_like(p) if full else p
    torch.testing.assert_close(out, scale[:, None, :, None] * delta, atol=0., rtol=0.)
    torch.testing.assert_close(dd, scale[:, None, :, None] * grad, atol=0., rtol=0.)
    torch.testing.assert_close(dz, .5 * u.abs() * (p - (u > 0).float()))
    assert not dz[u == 0].any()
    if not roll:
        zero = torch.zeros_like(z, requires_grad=True)
        taught, = torch.autograd.grad(DemandPatch.apply(delta, zero, False, False), zero, grad)
        ordinary, = torch.autograd.grad(zero.sigmoid()[:, None, :, None] * delta, zero, grad)
        torch.testing.assert_close(taught, ordinary, atol=0., rtol=0.)
    empty = DemandPatch.apply(delta * 0., z, full, roll)
    assert not empty.any() and not torch.autograd.grad(empty, z, grad)[0].any()


def test_prefix_features_scale_only_four_scalars_and_stop_gradients():
    x = torch.tensor([[[3., 4., 0., 0.]]], requires_grad=True)
    a = torch.tensor([[[[1., 0.]], [[1., 0.]]]], requires_grad=True)
    r = torch.tensor([[[[0., 1.]], [[1., 0.]]]], requires_grad=True)
    p = torch.tensor([[[.25, .5]]], requires_grad=True)
    cue = torch.tensor([[.125]], requires_grad=True)
    actual = demand_features(x, a, r, p, p.sum(-1), cue)
    expected = torch.cat((x.detach() / (6.25 + 1e-6) ** .5, torch.tensor([[[1.5, .25, .625, 1.]]])), -1)
    assert actual.dtype == torch.float32 and not actual.requires_grad
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('rule', DEMAND_GATES)
def test_scales_and_gradient_with_nonzero_read(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected')
    gate = model.adapters[0]
    with torch.no_grad():
        gate.bias.fill_(.4)
        gate.demand.weight.zero_()
        gate.demand.bias.fill_(torch.tensor(.75).logit())
    a = torch.zeros(2, 2, 2, 1)
    v = torch.ones_like(a, requires_grad=True)
    x = torch.ones(2, 2, model.base.dim)
    p = torch.tensor([[[0., 0.], [.5, 0.]]]).expand(2, -1, -1)
    match = p, p.sum(-1), p[:, :, 0] * 0.
    full = soft_read(a, v, x, gate, 'soft_detach', match, training=True)
    scale = .5 if rule == 'need_fixed' else .75
    train_scale = 1. if rule == 'need_post' else scale
    out = demand_read(a, v, x, gate, rule, match, training=True)
    torch.testing.assert_close(out, train_scale * full)
    torch.testing.assert_close(demand_read(a, v, x, gate, rule, match, training=False), scale * full)
    weight, bias, head_bias, dv = torch.autograd.grad(out.sum(), (gate.demand.weight, gate.demand.bias, gate.bias, v))
    assert all(g.isfinite().all() for g in (weight, bias, head_bias, dv))
    assert bool(weight.count_nonzero()) == (rule not in ('need_fixed', 'need_bias'))
    assert bool(bias.count_nonzero()) == (rule != 'need_fixed')
    assert head_bias.count_nonzero() and dv.count_nonzero()


@pytest.mark.parametrize('rule', DEMAND_GATES)
def test_model_init_budget_single_backward_and_causal_decode(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for conflict in (dict(mode='standard'), dict(ffn_execution=None), dict(ffn_write='native'),
                     dict(mix_credit='raw_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **conflict))
    base = base_model()
    model = train.build_model(base, cfg)
    reference = E1(base, 'continuous', reuse_gate='soft_detach', ffn_execution='selected')
    assert all(p.dtype == torch.float32 and not p.any() for gate in model.adapters for p in gate.parameters())
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] - train.parameter_budget(reference)['adapter_total'] == base.depth * (base.dim + 5)
    assert '(D+4)-to-1 demand projection' in train.selected_ffn_budget(cfg)
    assert train.reuse_gate_settings(cfg)['match_rule'] == 'soft_detach'
    for training in (True, False):
        model.train(training)
        reference.train(training)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            train.verify_tree(sparse.forward(model, X, trace=True), sparse.forward(reference, X, trace=True))

    # A nonzero read is required before the factual backward can teach demand.
    model.train()
    with torch.no_grad():
        for gate in model.adapters:
            gate.bias.fill_(.45)
            gate.demand.weight.fill_(.025)
    out = model(X)
    ce = train.masked_ce(out['logits'], X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool))
    (ce + train.BALANCE * out['aux']).backward()
    assert all(gate.bias.grad.count_nonzero() for gate in model.adapters)
    assert any(gate.demand.bias.grad.count_nonzero() for gate in model.adapters) == (rule != 'need_fixed')
    with torch.no_grad():
        model.eval()
        with (patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
              patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa):
            full = sparse.forward(model, X, trace=True)
        matching.assert_called_once()
        assert matching.call_args.args[1:] == (0, 'soft_detach')
        assert sdpa.call_count == base.depth and full['dispatch_counts'].sum(-1).eq(2 * X.numel()).all()
        changed = X.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
        future = model(changed)['logits']
        first = sparse.forward(model, X[:, :2], cache=())
        pieces = [first]
        for t in range(2, X.shape[1]):
            pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache']))
            assert torch.equal(pieces[-1]['cache'].tokens, X[:, :t + 1])
        torch.testing.assert_close(future[:, :3], full['logits'][:, :3], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(torch.cat([piece['logits'] for piece in pieces], dim=1), full['logits'],
                                   atol=2e-6, rtol=2e-5)
