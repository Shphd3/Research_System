from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nat_gain import NaturalGain, views
from test_nat_gain import BACKBONES, backbone, tokens
from v06 import INDEPENDENT, MODES, V06, objective, scores


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_four_reads_match_independent_native_decodes(match, coupling, condition):
    base, x = backbone(match, coupling, condition), tokens()[:, :8]
    model = V06(base, 'learned', seed=73)
    old = NaturalGain(base, 'frozen')
    ctx = model.encode(x)
    features, _ = views(ctx, 'prefix')
    with torch.no_grad():
        model.delta[:, base.dim:].copy_(torch.linspace(.4, 1.5, 3 * base.dim).reshape(3, base.dim))
        pred = model.predict(ctx, features)
        attn = old.model.layers[-1].attn
        for route, gain in enumerate(model._gains()):
            q, k = gain.chunk(2)
            q_handle = attn.q_proj.register_forward_pre_hook(lambda _, args: tuple(a * q for a in args))
            k_handle = attn.k_proj.register_forward_pre_hook(lambda _, args: (args[0] * k,))
            try:
                expected = old.decode(ctx)['logits']
            finally:
                q_handle.remove()
                k_handle.remove()
            torch.testing.assert_close(pred['logits'][..., route, :], expected, atol=1e-6, rtol=1e-5)
        native = base(x)['logits']
        torch.testing.assert_close(pred['logits'][..., 0, :], native, atol=0, rtol=0)
        torch.testing.assert_close(model.top1(ctx, features), native, atol=0, rtol=0)
        torch.testing.assert_close(pred['log_gate'].exp()[..., 0], torch.full(x.shape, .55))


@pytest.mark.parametrize('mode', MODES)
def test_groups_seed_and_frozen_backbone(mode):
    base = backbone('gg')
    before = torch.random.get_rng_state().clone()
    model = V06(base, mode, seed=8).train()
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(not m.training for m in model.model.modules())
    expected = ['shared'] if mode == 'shared' else ['gain'] if mode in ('uniform', 'linear') else ['gain', 'gate']
    groups = model.optimizer_groups()
    assert [group['name'] for group in groups] == expected
    grouped = [id(p) for group in groups for p in group['params']]
    assert len(set(grouped)) == len(grouped)
    assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}
    assert all(not p.requires_grad for p in model.model.parameters()) if mode != 'shared' else len(grouped) == 2
    if mode not in ('shared', 'linear'):
        reference = V06(base, 'learned', seed=8)
        torch.testing.assert_close(model.delta, reference.delta, atol=0, rtol=0)
        if model.gate is not None:
            torch.testing.assert_close(model.gate.state_dict(), reference.gate.state_dict(), atol=0, rtol=0)
        with torch.no_grad():
            model.delta.add_(1.)
        assert (model._gains()[0] == 1).all()


def test_fused_is_one_read_and_not_the_mixture():
    base, x = backbone('fg'), tokens()[:, :8]
    model = V06(base, 'learned')
    fused = V06(base, 'fused')
    ctx = model.encode(x)
    features, _ = views(ctx, 'prefix')
    with torch.no_grad():
        model.delta[1].fill_(2.)
        fused.load_state_dict(model.state_dict())
        with patch('v06.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
            logits = fused.predict(ctx, features)['logits']
        assert sdpa.call_count == 1 and logits.shape == (*x.shape, 1, base.vocab)
        pred = model.predict(ctx, features)
        mixture = (pred['log_gate'][..., None] + pred['logits'].log_softmax(-1)).logsumexp(-2)
        assert not torch.allclose(logits.squeeze(-2).log_softmax(-1), mixture)
        for mode in ('shared', 'linear'):
            arm = V06(base, mode)
            feat = None if mode == 'shared' else features
            out = arm.predict(ctx, feat)
            torch.testing.assert_close(out['logits'].squeeze(-2), base(x)['logits'], atol=0, rtol=0)
            result = scores(out, x)
            for field in ('mix', 'oracle', 'uniform', 'public'):
                torch.testing.assert_close(result[field], result['top1'], atol=0, rtol=0)


@pytest.mark.parametrize('mode', INDEPENDENT)
def test_top1_groups_queries_and_runs_one_head_per_position(mode):
    base, x = backbone('fg', 'stack', 'g'), tokens()[:, :8]
    model = V06(base, mode)
    ctx = model.encode(x)
    route = torch.arange(x.shape[1]).expand_as(x) % 4
    feat = None
    if mode != 'uniform':
        route = route.clone()
        route[1] = route[1].roll(1)
        feat = F.pad(F.one_hot(route, 4).float(), (0, 2))
        with torch.no_grad():
            model.gate.bias.zero_()
            model.gate.weight[:, :4].copy_(torch.eye(4))
    with torch.no_grad():
        model.delta[:, base.dim:].mul_(.6)
        pred = model.predict(ctx, feat)
        result = scores(pred, x)
        torch.testing.assert_close(result['route'], route)
        selected = pred['logits'].gather(-2, route[..., None, None].expand(*x.shape, 1, base.vocab)).squeeze(-2)
        head = model.model.lm_head
        with patch.object(head, 'forward', wraps=head.forward) as vocab, \
                patch('v06.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
            actual = model.top1(ctx, feat)
        assert vocab.call_count == 1 and vocab.call_args.args[0].shape == (*x.shape, base.dim)
        assert sum(call.args[0].shape[-2] for call in sdpa.call_args_list) == x.numel()
        assert all(call.kwargs['attn_mask'].dtype == torch.bool for call in sdpa.call_args_list)
        torch.testing.assert_close(actual, selected, atol=1e-6, rtol=1e-5)
        ce = -actual.log_softmax(-1).gather(-1, x.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(result['top1'], ce, atol=1e-6, rtol=1e-5)
        if mode == 'uniform':
            torch.testing.assert_close(result['mix'], result['uniform'])


@pytest.mark.parametrize('mode', ('learned', 'prior', 'protect'))
def test_objective_preserves_marginal_and_assigns_detached_credit(mode):
    rng = torch.Generator().manual_seed(75)
    logits = torch.randn(1, 3, 4, 5, generator=rng, requires_grad=True)
    gate = torch.tensor([[[9., 0., 0., 0.], [1., 0., 0., 0.], [1., 0., 0., 0.]]], requires_grad=True)
    target = torch.tensor([[3, 2, 4]])
    valid = torch.tensor([[True, True, False]])
    log_gate = gate.log_softmax(-1)
    answer = logits.log_softmax(-1).gather(-1, target[..., None, None].expand(1, 3, 4, 1)).squeeze(-1)
    joint = log_gate + answer
    ref = -joint.logsumexp(-1)[valid].mean()
    gate_gradient, = torch.autograd.grad(ref, gate, retain_graph=True)
    with torch.no_grad():
        credit = log_gate.exp() if mode == 'prior' else joint.softmax(-1)
        eligible = valid & (log_gate[..., 0].exp() < .95) if mode == 'protect' else valid
        hot = F.one_hot(target, 5).unsqueeze(-2)
        expected = (logits.softmax(-1) - hot) * credit.unsqueeze(-1) * eligible[..., None, None] / valid.sum()
    loss, diagnostics = objective(dict(logits=logits, log_gate=log_gate), target, valid, mode)
    g_logits, g_gate = torch.autograd.grad(loss, (logits, gate), retain_graph=True)
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(g_logits, expected)
    torch.testing.assert_close(g_gate, gate_gradient)
    torch.testing.assert_close(diagnostics['nll'], -joint.logsumexp(-1))
    assert diagnostics['admitted'] == eligible.sum() and diagnostics['has_admitted']
    assert all(not value.requires_grad for value in diagnostics.values())
    if mode == 'protect':
        only_public = torch.tensor([[True, False, False]])
        loss, diag = objective(dict(logits=logits, log_gate=log_gate), target, only_public, mode)
        a, b = torch.autograd.grad(loss, (logits, gate))
        assert not diag['has_admitted'] and diag['admitted'] == 0
        assert not a.count_nonzero() and b.count_nonzero()


def test_future_tokens_and_masked_answers_do_not_change_prefix_learning():
    model = V06(backbone('fg', 'stack', 'g'), 'protect')
    x = tokens()[:, :8]
    other = x.clone()
    other[:, 5:] = (other[:, 5:] + 1) % model.model.vocab
    with torch.no_grad():
        model.gate.weight.copy_(torch.arange(24).reshape(4, 6) * .01)
    outputs = []
    for text in (x, other):
        ctx = model.encode(text)
        out = model.predict(ctx, views(ctx, 'prefix')[0])
        valid = torch.arange(text.shape[1]).expand_as(text) < 5
        loss, _ = objective(out, text, valid, 'protect')
        grads = torch.autograd.grad(loss, (model.delta, *model.gate.parameters()))
        outputs.append((out['logits'][:, :5], out['log_gate'][:, :5], loss, grads))
    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-6, rtol=1e-5)
    assert all(p.grad is None for p in model.model.parameters())
