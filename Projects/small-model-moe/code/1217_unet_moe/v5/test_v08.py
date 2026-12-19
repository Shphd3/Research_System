from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import v06
from test_v07 import BACKBONES, V07, backbone, tokens, views
from v08 import V08


def controlled_features(arm, x):
    if arm.gate is None:
        return None
    route = torch.arange(x.shape[1]).expand_as(x) % 4
    with torch.no_grad():
        arm.gate.bias.zero_()
        arm.gate.weight[:, :4].copy_(2 * torch.eye(4))
    return F.pad(F.one_hot(route, 4).float(), (0, 2))


def side_slice(arm):
    return slice(arm.model.dim) if arm.side == 'q' else slice(arm.model.dim, None)


def test_both_preserves_v07_state_and_prediction():
    base = backbone('fg', 'stack', 'g')
    for site in ('input', 'projected'):
        for mode in v06.MODES:
            arm = V08(base, mode, site=site)
            reference = V07(base, mode, site=site)
            torch.testing.assert_close(arm.state_dict(), reference.state_dict(), atol=0, rtol=0)
            x = tokens()[:, :6]
            context = arm.encode(x)
            features = None if mode in ('shared', 'uniform') else views(context, 'prefix')[0]
            torch.testing.assert_close(arm.predict(context, features), reference.predict(context, features), atol=0, rtol=0)
            torch.testing.assert_close(arm.top1(context, features), reference.top1(context, features), atol=0, rtol=0)


@pytest.mark.parametrize('side', ('q', 'k'))
@pytest.mark.parametrize('site', ('input', 'projected'))
@pytest.mark.parametrize('mode,credit', [('uniform', 'native'), ('prior', 'native'), ('protect', 'native'),
                                        ('learned', 'native'), ('learned', 'expected'), ('learned', 'expected_post')])
def test_independent_forward_loss_credit_and_sparse_reads(side, site, mode, credit):
    base = backbone('fg', 'stack', 'g')
    before = torch.random.get_rng_state()
    arm = V08(base, mode, seed=87, center=.2, side=side, site=site, credit=credit)
    reference = V07(base, mode, seed=87, center=.2, site=site, credit=credit)
    assert torch.equal(torch.random.get_rng_state(), before)
    groups = arm.optimizer_groups()
    assert [g['name'] for g in groups] == (['gain'] if mode == 'uniform' else ['gain', 'gate'])
    assert groups[0]['params'][0] is arm.delta and arm.delta.shape == (3, base.dim)
    assert {id(p) for group in groups for p in group['params']} == {id(p) for p in arm.parameters() if p.requires_grad}
    x = tokens()[:, :8]
    raw = controlled_features(arm, x)
    active = side_slice(arm)
    with torch.no_grad():
        torch.testing.assert_close(arm.delta, reference.delta[:, :base.dim], atol=0, rtol=0)
        reference.delta.copy_(arm._gains()[1:])
        if arm.gate is not None:
            reference.gate.load_state_dict(arm.gate.state_dict())
    ctx = arm.encode(x)
    pred, ref = arm.predict(ctx, raw), reference.predict(ctx, raw)
    torch.testing.assert_close(pred['logits'][..., 0, :], base(x)['logits'], atol=0, rtol=0)
    torch.testing.assert_close(pred, ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(arm.top1(ctx, raw), reference.top1(ctx, raw), atol=2e-6, rtol=1e-5)
    valid = torch.arange(x.shape[-1]).expand_as(x) % 3 != 0
    loss, stats = arm.objective(pred, x.roll(-1, 1), valid)
    expected, diagnostics = reference.objective(ref, x.roll(-1, 1), valid)
    torch.testing.assert_close((loss, stats), (expected, diagnostics), atol=2e-6, rtol=1e-5)
    parameters = (arm.delta,) if arm.gate is None else (arm.delta, *arm.gate.parameters())
    ref_params = (reference.delta,) if reference.gate is None else (reference.delta, *reference.gate.parameters())
    gradient, *gate = torch.autograd.grad(loss, parameters)
    ref_gradient, *ref_gate = torch.autograd.grad(expected, ref_params)
    torch.testing.assert_close(gradient, ref_gradient[:, active], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(gate, ref_gate, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize('side', ('q', 'k'))
@pytest.mark.parametrize('site', ('input', 'projected'))
def test_linear_starts_at_public_and_trains_only_one_side(side, site):
    base = backbone('gg')
    arm = V08(base, 'linear', side=side, site=site)
    reference = V07(base, 'linear', site=site)
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    raw = views(ctx, 'prefix')[0]
    assert arm.linear.out_features == base.dim
    group, = arm.optimizer_groups()
    assert group['name'] == 'gain' and [id(p) for p in group['params']] == [id(p) for p in arm.linear.parameters()]
    torch.testing.assert_close(arm.top1(ctx, raw), base(x)['logits'], atol=0, rtol=0)
    with torch.no_grad():
        arm.linear.weight.copy_(torch.linspace(-.1, .1, arm.linear.weight.numel()).reshape_as(arm.linear.weight))
        arm.linear.bias.copy_(torch.linspace(-.2, .2, base.dim))
        reference.linear.weight[side_slice(arm)].copy_(arm.linear.weight)
        reference.linear.bias[side_slice(arm)].copy_(arm.linear.bias)
    pred = arm.predict(ctx, raw)
    torch.testing.assert_close(pred, reference.predict(ctx, raw), atol=2e-6, rtol=1e-5)
    loss, _ = arm.objective(pred, x.roll(-1, 1), torch.ones_like(x, dtype=torch.bool))
    assert all(gradient.abs().sum() > 0 for gradient in torch.autograd.grad(loss, tuple(arm.linear.parameters())))


def test_q_only_top1_uses_one_key_cache_and_one_causal_read():
    arm = V08(backbone('gg'), 'learned', side='q', site='projected')
    x = tokens()[:, :8]
    raw = controlled_features(arm, x)
    ctx = arm.encode(x)
    layer = arm.model.layers[-1].attn
    pred = arm.predict(ctx, raw)
    route = v06._route_indices(pred['log_gate'])
    expected = pred['logits'].gather(-2, route[..., None, None].expand(*route.shape, 1, arm.model.vocab)).squeeze(-2)
    with patch.object(layer.k_proj, 'forward', wraps=layer.k_proj.forward) as key, \
         patch.object(layer.q_proj, 'forward', wraps=layer.q_proj.forward) as query, \
         patch('v08.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
        actual = arm.top1(ctx, raw)
    assert key.call_count == query.call_count == read.call_count == 1
    assert key.call_args.args[0].shape == query.call_args.args[0].shape == ctx.G.shape
    assert read.call_args.args[1].shape == (len(x), arm.model.heads, x.shape[1], arm.model.head_dim)
    assert read.call_args.kwargs['is_causal'] is True
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


def explicit_aggregation(arm, ctx, raw):
    value = arm._value(ctx)
    q, k = arm._query(ctx.F, ctx.G), arm._key(ctx.G)
    scores = []
    for row in arm._gains():
        gq, gk = row.chunk(2)
        query = arm._rotary(arm._heads(q * gq))
        key = arm._rotary(arm._heads(k * gk))
        scores.append((query @ key.transpose(-1, -2)) / query.shape[-1] ** .5)
    scores = torch.stack(scores, dim=1)
    prior = arm._log_gate(ctx, raw).exp().transpose(1, 2)[:, :, None, :, None]
    causal = torch.ones(ctx.tokens.shape[1], ctx.tokens.shape[1], dtype=torch.bool).tril()
    if arm.aggregation == 'score_read':
        content = (scores * prior).sum(1).masked_fill(~causal, -torch.inf).softmax(-1) @ value
    else:
        content = ((scores.masked_fill(~causal, -torch.inf).softmax(-1) @ value[:, None]) * prior).sum(1)
    return arm._finish(ctx.skip, content)


@pytest.mark.parametrize('side', ('q', 'k', 'both'))
@pytest.mark.parametrize('aggregation', ('score_read', 'content_read'))
def test_projected_aggregation_formula_gradients_and_prefix_causality(side, aggregation):
    base = backbone('fg', 'stack', 'g')
    arm = V08(base, 'fused', side=side, site='projected', aggregation=aggregation)
    x = tokens()[:, :8]
    raw = controlled_features(arm, x)
    ctx = arm.encode(x)
    with torch.no_grad():
        arm.delta.fill_(1.)
        torch.testing.assert_close(arm.top1(ctx, raw), base(x)['logits'], atol=2e-6, rtol=1e-5)
        arm.delta.copy_(torch.linspace(-1.1, 2.3, arm.delta.numel()).reshape_as(arm.delta))
    layer = arm.model.layers[-1].attn
    with patch.object(layer.q_proj, 'forward', wraps=layer.q_proj.forward) as query, \
         patch.object(layer.k_proj, 'forward', wraps=layer.k_proj.forward) as key, \
         patch.object(layer.v_proj, 'forward', wraps=layer.v_proj.forward) as value, \
         patch.object(arm, '_finish', wraps=arm._finish) as finish, \
         patch('v08.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
        pred = arm.predict(ctx, raw)
    assert query.call_count == key.call_count == value.call_count == finish.call_count == 1
    assert read.call_count == (4 if aggregation == 'content_read' else int(side == 'q'))
    expected = explicit_aggregation(arm, ctx, raw)
    torch.testing.assert_close(pred['logits'].squeeze(-2), expected, atol=2e-6, rtol=1e-5)
    target = x.roll(-1, 1)
    loss, _ = arm.objective(pred, target, torch.ones_like(x, dtype=torch.bool))
    ref_loss = F.cross_entropy(expected.flatten(0, 1), target.flatten())
    inputs = arm.delta, arm.gate.weight, arm.gate.bias
    actual = torch.autograd.grad(loss, inputs)
    assert all(grad.abs().sum() > 0 for grad in actual)
    torch.testing.assert_close(actual, torch.autograd.grad(ref_loss, inputs), atol=2e-6, rtol=1e-5)
    if aggregation == 'score_read' and side != 'both':
        channel = V08(base, 'fused', side=side, site='projected')
        channel.load_state_dict(arm.state_dict())
        logits = channel.top1(ctx, raw)
        if side == 'q':
            torch.testing.assert_close(logits, expected, atol=2e-6, rtol=1e-5)
        else:
            assert not torch.allclose(logits, expected, atol=2e-6, rtol=1e-5)
    changed = x.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % base.vocab
    changed_raw = raw.clone()
    changed_raw[:, 4:] = raw[:, 4:].flip(-1)
    torch.testing.assert_close(arm.top1(arm.encode(changed), changed_raw)[:, :4], expected[:, :4], atol=2e-6, rtol=1e-5)


def test_aggregation_requires_projected_fused_mode():
    base = backbone('gg')
    with pytest.raises(AssertionError):
        V08(base, 'fused', aggregation='score_read')
    with pytest.raises(AssertionError):
        V08(base, 'learned', site='projected', aggregation='content_read')
