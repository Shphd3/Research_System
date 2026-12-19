from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nat_gain import NaturalGain, views
from per_layer import _apply_rotary
from test_nat_gain import BACKBONES, backbone, tokens
import v06
from v06_signals import causal_views
from v07 import SITES, V07, features


@pytest.mark.parametrize('site', SITES)
@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_public_starts_at_native_and_equal_risk_has_prior_posterior(site, match, coupling, condition):
    base = backbone(match, coupling, condition)
    arm = V07(base, 'learned', site=site, credit='expected_post')
    x = tokens()[:, :8]
    with torch.no_grad():
        ctx = arm.encode(x)
        raw, _ = views(ctx, 'prefix')
        native = base(x)['logits']
        initial = arm.predict(ctx, raw)
        torch.testing.assert_close(initial['logits'][..., 0, :], native, atol=0, rtol=0)
        with patch.object(arm, '_read', wraps=arm._read) as read:
            torch.testing.assert_close(arm.top1(ctx, raw), native, atol=0, rtol=0)
        assert read.call_count == 1 and len(read.call_args.args) == 4
        arm.delta.fill_(1.)
        equal = arm.predict(ctx, raw)
        torch.testing.assert_close(equal['logits'], native.unsqueeze(-2).expand_as(equal['logits']), atol=1e-6, rtol=1e-5)
        target, valid = x.roll(-1, 1), torch.ones_like(x, dtype=torch.bool)
        loss, stats = arm.objective(equal, target, valid)
        torch.testing.assert_close(stats['resp'], stats['prior'])
        torch.testing.assert_close(loss, F.cross_entropy(native.flatten(0, 1), target.flatten()))


@pytest.mark.parametrize('mode', v06.MODES)
def test_native_objective_delegates_with_mode_and_cut(mode):
    arm = V07(backbone('gg'), mode, site='projected')
    inputs = object(), object(), object()
    expected = object(), object()
    with patch('v06.objective', return_value=expected) as objective:
        assert arm.objective(*inputs, cut=.8) is expected
    objective.assert_called_once_with(*inputs, mode, .8)


@pytest.mark.parametrize('credit', ('expected', 'expected_post'))
def test_expected_risk_and_closed_form_gradients_ignore_masked_positions(credit):
    arm = V07(backbone('gg'), 'learned', credit=credit)
    rng = torch.Generator().manual_seed(28)
    logits = torch.randn(2, 3, 4, 5, generator=rng, dtype=torch.float64, requires_grad=True)
    gate = torch.randn(2, 3, 4, generator=rng, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[2, 0, 1], [1, 4, 3]])
    valid = torch.tensor([[True, False, True], [False, True, False]])
    log_gate = gate.log_softmax(-1)
    pred = dict(logits=logits, log_gate=log_gate)
    loss, stats = arm.objective(pred, target, valid)
    actual = torch.autograd.grad(loss, (gate, logits), retain_graph=True)
    with torch.no_grad():
        one_hot = F.one_hot(target, 5).unsqueeze(-2)
        ce = -(logits.log_softmax(-1) * one_hot).sum(-1)
        prior = gate.softmax(-1)
        posterior = (log_gate - ce).softmax(-1)
        risk = (prior * ce).sum(-1)
        credit_weight = prior if credit == 'expected' else posterior
        g_gate = prior * (ce - risk.unsqueeze(-1)) * valid[..., None] / valid.sum()
        g_logits = ((logits.softmax(-1) - one_hot) * credit_weight.unsqueeze(-1)
                    * valid[..., None, None] / valid.sum())
    torch.testing.assert_close(loss, risk[valid].mean())
    torch.testing.assert_close(stats['nll'], risk)
    torch.testing.assert_close(stats['resp'], posterior)
    torch.testing.assert_close(stats['prior'], prior)
    torch.testing.assert_close(stats['log_y'], -ce)
    assert stats['admitted'] == valid.sum() and stats['has_admitted']
    assert all(not value.requires_grad for value in stats.values())
    assert not torch.allclose(prior[valid], posterior[valid])
    assert all(gradient.abs().sum() > 0 for gradient in actual)
    torch.testing.assert_close(actual, (g_gate, g_logits))
    changed = torch.where(valid, target, (target + 1) % logits.shape[-1])
    changed_loss, _ = arm.objective(pred, changed, valid)
    torch.testing.assert_close(changed_loss, loss, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(changed_loss, (gate, logits)), actual, atol=0, rtol=0)


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_projected_linear_matches_t4_and_input_matches_v06(match, coupling, condition):
    base = backbone(match, coupling, condition)
    projected = V07(base, 'linear', site='projected')
    t4 = NaturalGain(base, 'linear', feature_dim=6)
    old = v06.V06(base, 'linear')
    before = V07(base, 'linear')
    with torch.no_grad():
        projected.linear.weight.copy_(torch.linspace(-.09, .07, 12 * base.dim).reshape(2 * base.dim, 6))
        projected.linear.bias.copy_(torch.linspace(-.35, .45, 2 * base.dim))
        t4.linear.load_state_dict(projected.linear.state_dict())
        before.load_state_dict(projected.state_dict())
        old.load_state_dict(projected.state_dict())
        ctx = projected.encode(tokens()[:, :9])
        raw, _ = views(ctx, 'prefix')
        actual = projected.predict(ctx, raw)['logits'].squeeze(-2)
        torch.testing.assert_close(actual, t4.decode(ctx, raw)['logits'], atol=1e-6, rtol=1e-5)
        input_logits = before.predict(ctx, raw)['logits']
        torch.testing.assert_close(input_logits, old.predict(ctx, raw)['logits'], atol=0, rtol=0)
        assert not torch.allclose(actual, input_logits.squeeze(-2))


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_projected_sparse_matches_explicit_four_branches(match, coupling, condition):
    base = backbone(match, coupling, condition)
    arm = V07(base, 'learned', site='projected')
    x = tokens()[:, :8]
    route = torch.arange(x.shape[1]).expand_as(x).clone() % 4
    route[1] = route[1].roll(1)
    raw = F.pad(F.one_hot(route, 4).float(), (0, 2))
    with torch.no_grad():
        arm.gate.bias.zero_()
        arm.gate.weight[:, :4].copy_(torch.eye(4))
        arm.delta.copy_(torch.linspace(.3, 1.7, arm.delta.numel()).reshape_as(arm.delta))
        ctx = arm.encode(x)
        pred = arm.predict(ctx, raw)
        torch.testing.assert_close(v06._route_indices(pred['log_gate']), route)
        layer = arm.model.layers[-1].attn
        q = layer.q_proj(ctx.F, ctx.G) if coupling else layer.q_proj(ctx.G if match == 'gg' else ctx.F)
        k, value = layer.k_proj(ctx.G), arm._value(ctx)
        phase = arm.model._phase_cos[:, :x.shape[1]], arm.model._phase_sin[:, :x.shape[1]]
        for j, gain in enumerate(arm._gains()):
            gq, gk = gain.chunk(2)
            qh = _apply_rotary(arm._heads(q * gq), *phase)
            kh = _apply_rotary(arm._heads(k * gk), *phase)
            expected = arm._finish(ctx.skip, F.scaled_dot_product_attention(qh, kh, value, is_causal=True))
            torch.testing.assert_close(pred['logits'][..., j, :], expected, atol=1e-6, rtol=1e-5)
        head = arm.model.lm_head
        with patch.object(layer.k_proj, 'forward', wraps=layer.k_proj.forward) as key, \
             patch.object(layer.v_proj, 'forward', wraps=layer.v_proj.forward) as value_proj, \
             patch.object(head, 'forward', wraps=head.forward) as vocab, \
             patch('v07.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
            actual = arm.top1(ctx, raw)
        assert key.call_count == value_proj.call_count == vocab.call_count == 1
        assert key.call_args.args[0].shape == ctx.G.shape
        assert vocab.call_args.args[0].shape == ctx.G.shape
        assert sum(call.args[0].shape[-2] for call in read.call_args_list) == x.numel()
        assert all(call.kwargs['attn_mask'].dtype == torch.bool for call in read.call_args_list)
        expected = pred['logits'].gather(-2, route[..., None, None].expand(*x.shape, 1, base.vocab)).squeeze(-2)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_projected_sparse_uniform_and_nonuniform_ties():
    arm = V07(backbone('gg'), 'learned', site='projected')
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    raw, _ = views(ctx, 'prefix')
    with torch.no_grad():
        arm.gate.bias.zero_()
        pred = arm.predict(ctx, raw)
        route = torch.arange(x.shape[1]).expand_as(x) % 4
        torch.testing.assert_close(v06._route_indices(pred['log_gate']), route)
        chosen = pred['logits'].gather(-2, route[..., None, None].expand(*x.shape, 1, arm.model.vocab))
        torch.testing.assert_close(arm.top1(ctx, raw), chosen.squeeze(-2), atol=1e-6, rtol=1e-5)
        arm.gate.bias.copy_(torch.tensor([2., 2., 0., 0.]))
        tied = arm.predict(ctx, raw)
        assert not v06._route_indices(tied['log_gate']).any()
        torch.testing.assert_close(arm.top1(ctx, raw), tied['logits'][..., 0, :], atol=0, rtol=0)


def test_projected_fused_uses_one_differentiable_read_and_causal_gains():
    arm = V07(backbone('fg', 'stack', 'g'), 'fused', site='projected')
    x = tokens()[:, :9]
    ctx = arm.encode(x)
    raw, _ = views(ctx, 'prefix')
    with torch.no_grad():
        arm.delta.fill_(1.)
        public = arm._read(ctx.F, ctx.G, ctx.skip, arm._value(ctx))
        torch.testing.assert_close(arm.top1(ctx, raw), public, atol=0, rtol=0)
        arm.delta.copy_(torch.linspace(.2, 1.6, arm.delta.numel()).reshape_as(arm.delta))
        arm.gate.weight[1, 4] = .8
    with patch('v07.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
        pred = arm.predict(ctx, raw)
    assert read.call_count == 1 and pred['logits'].shape == (*x.shape, 1, arm.model.vocab)
    logits = pred['logits'].squeeze(-2)
    gains = pred['log_gate'].exp() @ arm._gains()
    assert not torch.equal(gains[:, 0], gains[:, -1])
    gq, gk = gains.chunk(2, dim=-1)
    expected_q = arm._rotary(arm._heads(arm._query(ctx.F, ctx.G) * gq))
    expected_k = arm._rotary(arm._heads(arm._key(ctx.G) * gk))
    torch.testing.assert_close(read.call_args.args[:2], (expected_q, expected_k))
    loss, _ = arm.objective(pred, x.roll(-1, 1), torch.ones_like(x, dtype=torch.bool))
    gradients = torch.autograd.grad(loss, (arm.delta, arm.gate.weight))
    assert all(gradient.abs().sum() > 0 for gradient in gradients)
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % arm.model.vocab
    other = arm.encode(changed)
    other_raw, _ = views(other, 'prefix')
    torch.testing.assert_close(arm.top1(other, other_raw)[:, :5], logits[:, :5], atol=1e-6, rtol=1e-5)


def test_feature_combinations_use_real_public_read_and_ignore_suffix():
    arm = V07(backbone('fg'), 'learned', site='projected')
    x = tokens()[:, :9]
    ctx = arm.encode(x)
    order = ('prefix', 'match', 'prediction')
    with patch.object(arm, '_read', wraps=arm._read) as read:
        actual, names = features(arm, ctx, None, {}, '+'.join(order))
        assert read.call_count == 1 and len(read.call_args.args) == 4
        features(arm, ctx, None, {}, 'prefix+match')
        assert read.call_count == 1
    raw, _ = views(ctx, 'prefix')
    public = arm.predict(ctx, raw)['logits'][..., 0, :]
    pieces = causal_views(arm, ctx, None, {}, public_logits=public, requested=order)
    assert names == tuple(f'{view}/{name}' for view in order for name in pieces[view][1])
    assert not actual.requires_grad
    torch.testing.assert_close(actual, torch.cat([pieces[view][0] for view in order], -1))
    short, _ = features(arm, arm.encode(x[:, :5]), None, {}, '+'.join(order))
    torch.testing.assert_close(actual[:, :5], short, atol=2e-6, rtol=1e-5)
