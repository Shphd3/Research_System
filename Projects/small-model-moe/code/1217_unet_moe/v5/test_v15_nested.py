from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import v15_nested as read
from test_nat_gain import backbone


def test_hard_nested_preserves_coarse_mass_and_reverses_conditionals():
    public = torch.tensor([[[[.5, .3, .2]]]], dtype=torch.float64)
    private = torch.tensor([[[[.1, .3, .6]]]], dtype=torch.float64)
    groups = F.one_hot(torch.tensor([[0, 0, 1]]), 3).double()
    for coarse, candidate, expected in ((public, private, [.2, .6, .2]),
                                        (private, public, [.25, .15, .6])):
        result = read.nested(coarse, candidate, groups)
        assert result.shape == coarse.shape
        torch.testing.assert_close(result.flatten(), torch.tensor(expected, dtype=result.dtype))
        torch.testing.assert_close(read.group_mass(result, groups), read.group_mass(coarse, groups))
    torch.testing.assert_close(read.nested(public, private, torch.ones_like(groups[..., :1])), private)
    torch.testing.assert_close(read.nested(public, private, torch.eye(3, dtype=public.dtype)[None]), public)
    torch.testing.assert_close(read.nested(public, public, groups), public)


def test_underflow_falls_back_only_inside_the_affected_group():
    public = torch.tensor([[[[.2, .4, .1, .3]]]])
    private = torch.tensor([[[[0., 0., .75, .25]]]], requires_grad=True)
    groups = F.one_hot(torch.tensor([[0, 0, 1, 1]]), 3).float()
    actual = read.nested(public, private, groups)
    torch.testing.assert_close(actual.flatten(), torch.tensor([.2, .4, .3, .1]))
    actual[..., 2].sum().backward()
    assert torch.isfinite(private.grad).all()
    tiny = torch.finfo(private.dtype).tiny
    subnormal = torch.tensor([[[[tiny / 2, 0., .75, .25]]]])
    torch.testing.assert_close(read.nested(public, subnormal, groups), actual.detach())


def test_soft_latent_mixture_and_gradients():
    p0 = torch.tensor([[[[.4, -.2, .8]]]], dtype=torch.float64, requires_grad=True)
    p1 = torch.tensor([[[[-.5, .7, .3]]]], dtype=torch.float64, requires_grad=True)
    logits = torch.tensor([[[.2, -.9], [-.5, .6], [1., .3]]], dtype=torch.float64, requires_grad=True)

    def compute(a, b, g):
        return read.nested(a.softmax(-1), b.softmax(-1), g.softmax(-1))

    public, private, g = p0.softmax(-1), p1.softmax(-1), logits.softmax(-1)
    conditional = private.unsqueeze(-1) * g[:, None, None]
    conditional = conditional / conditional.sum(dim=-2, keepdim=True)
    expected = (conditional * read.group_mass(public, g).unsqueeze(-2)).sum(dim=-1)
    torch.testing.assert_close(compute(p0, p1, logits), expected)
    torch.testing.assert_close(read.nested(public, public, g), public)
    assert torch.autograd.gradcheck(compute, (p0, p1, logits))


def test_group_assignments_use_the_specified_prefix_signals():
    arm = read.exchange.V15(backbone('gg'), 6, compatibility='past', query_power=2).eval()
    ctx = arm.encode(torch.tensor([[2, 7, 2, 3, 9]]))
    gate = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4).log_softmax(-1)
    token_groups = torch.arange(arm.model.vocab) % 4
    random = read.random_lookup(arm.model.vocab, ctx.tokens.device)
    torch.testing.assert_close(random, read.random_lookup(arm.model.vocab, ctx.tokens.device))
    model = arm.model
    previous = model.final_norm(ctx.skip[:, :-1])
    vectors = model.lm_head.weight[ctx.tokens[:, 1:]]
    history = F.pad((F.cosine_similarity(previous, vectors, dim=-1, eps=1e-12) > 0).long(), (1, 0))
    wanted = dict(old=ctx.scores.argmax(-1), random=random[ctx.tokens], gate=gate.argmax(-1),
                  freq=(token_groups[ctx.tokens] >= 2).long(), history=history)
    for group in read.GROUPS:
        g = read.memberships(arm, ctx, gate, group, token_groups, random)
        assert g.shape[:2] == ctx.tokens.shape
        torch.testing.assert_close(g.sum(-1), torch.ones_like(ctx.tokens, dtype=g.dtype))
        if group == 'old_soft':
            torch.testing.assert_close(g, ctx.scores.softmax(-1))
        else:
            torch.testing.assert_close(g.argmax(-1), wanted[group])
            assert g.shape[-1] == (2 if group in ('freq', 'history') else 4 if group in ('gate', 'random') else ctx.scores.shape[-1])


@pytest.mark.parametrize('compatibility', ['past', 'relative'])
def test_explicit_paths_retain_D_and_have_no_suffix_access(compatibility):
    arm = read.exchange.V15(backbone('gg'), 6, compatibility=compatibility, query_power=2).eval()
    words = torch.tensor([[2, 7, 2, 3, 9], [3, 2, 8, 7, 1]])
    raw = torch.arange(words.numel() * 6, dtype=torch.float32).reshape(*words.shape, 6) / 30
    lookup = read.random_lookup(arm.model.vocab, words.device)
    ctx = arm.encode(words)
    with torch.no_grad():
        arm.delta.mul_(.7)
        arm.B.fill_(.2)
        arm.D.fill_(.7)
        p0, p1, value, gate = read.attention_paths(arm, ctx, raw)
        assert p0.shape == p1.shape == (2, arm.model.heads, 5, 5)
        expected = arm.predict(ctx, raw)['logits'].squeeze(-2)
        torch.testing.assert_close(arm._finish(ctx.skip, p1 @ value), expected, atol=3e-6, rtol=0)
        short = arm.encode(words[:, :3])
        a, b, _, short_gate = read.attention_paths(arm, short, raw[:, :3])
        for path, cropped in ((p0, a), (p1, b)):
            assert not path.triu(1).any()
            torch.testing.assert_close(path[..., :3, :3], cropped, atol=3e-6, rtol=0)
        for group in read.GROUPS:
            g = read.memberships(arm, ctx, gate, group, lookup, lookup)
            small_g = read.memberships(arm, short, short_gate, group, lookup, lookup)
            torch.testing.assert_close(g[:, :3], small_g, atol=3e-6, rtol=0)
            for reverse in (False, True):
                full = read.predict(arm, ctx, raw, group, lookup, lookup, reverse=reverse)['logits']
                crop = read.predict(arm, short, raw[:, :3], group, lookup, lookup, reverse=reverse)['logits']
                torch.testing.assert_close(full[:, :3], crop, atol=5e-6, rtol=0)
        arm.D.zero_()
        public, private, _, _ = read.attention_paths(arm, ctx, raw)
        torch.testing.assert_close(public, p0, atol=0, rtol=0)
        assert (private - p1).abs().max() > 1e-6
    arm.D.requires_grad_(True)
    p0, p1, _, gate = read.attention_paths(arm, ctx, raw)
    g = read.memberships(arm, ctx, gate, 'old_soft', lookup, lookup)
    gradient, = torch.autograd.grad(read.nested(p0, p1, g)[..., -1, 0].sum(), arm.D)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def tied_batch():
    scores = torch.tensor([[[.5, .50000024, 1., 0.], [.1, .6, .9, 0.]]])
    changed = scores.clone()
    changed[0, 0, 0] += 1e-6
    return scores, changed


def test_near_tied_runner_up_replays_the_full_batch_and_retains_raw_loss():
    router = torch.nn.Identity()
    native_scores, flat_scores = tied_batch()
    target = torch.zeros((1, 2), dtype=torch.long)
    effects = torch.tensor([.02, 0., 0., 0.])

    def score(scores):
        selected = router(scores).topk(2, sorted=False).indices
        logit = effects[selected].sum(-1)
        logits = torch.stack([torch.zeros_like(logit), logit], dim=-1).unsqueeze(-2)
        return read.trainer.score_batch(dict(logits=logits, log_gate=None), target)['top1']

    native, seen_native = read.capture_router_scores(router, lambda: score(native_scores))
    flat, seen_flat = read.capture_router_scores(router, lambda: score(flat_scores))
    torch.testing.assert_close(seen_native, native_scores, atol=0, rtol=0)
    torch.testing.assert_close(seen_flat, flat_scores, atol=0, rtol=0)
    original = flat.clone()
    calls = []

    def replay(scores):
        calls.append(scores.shape)
        return read.score_with_pinned_router(router, scores, lambda: score(flat_scores))

    audit = read.audit_flat_batch(native, flat, seen_native, seen_flat, replay, 16)
    assert calls == [native_scores.shape]
    assert audit['forced_max'] == 0 and audit['same_max'] == 0
    row, = audit['flips']
    assert (row['document'], row['position'], row['native_pair'], row['flat_pair']) == (16, 0, [1, 2], [0, 2])
    assert row['over_limit'] and row['raw_abs_error'] > read.FLAT_ATOL
    assert row['pinned_nll'] == row['native_nll'] and row['flat_nll'] > row['pinned_nll']
    torch.testing.assert_close(flat, original, atol=0, rtol=0)
    torch.testing.assert_close(score(flat_scores), original, atol=0, rtol=0)


def test_router_hooks_are_removed_on_failure():
    router = torch.nn.Identity()
    native, flat = tied_batch()

    def fail():
        router(flat)
        raise RuntimeError('score failed')

    with pytest.raises(RuntimeError, match='score failed'):
        read.score_with_pinned_router(router, native, fail)
    torch.testing.assert_close(router(flat), flat, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match='score failed'):
        read.capture_router_scores(router, fail)
    assert not router._forward_hooks


@pytest.mark.parametrize(('failure', 'message'), [('drift', 'router score drift'),
                                                    ('same', 'unchanged Top-2'),
                                                    ('pinned', 'Pinned-router NLL')])
def test_flat_audit_rejects_unexplained_discrepancies(failure, message):
    native_scores, flat_scores = tied_batch()
    native = torch.zeros((1, 2))
    flat = torch.tensor([[.002, 0.]])
    pinned = native.clone()
    if failure == 'drift':
        flat_scores[0, 1, 3] += .0002
    elif failure == 'same':
        flat[0, 1] = .002
    else:
        pinned[0, 1] = .002
    with pytest.raises(AssertionError, match=message):
        read.audit_flat_batch(native, flat, native_scores, flat_scores, lambda scores: pinned, 0)


def test_signed_contrasts_and_paired_bootstrap_keep_shared_denominator():
    counts = np.full((3, len(read.nr.BUCKETS)), 2)
    sums = np.full((4, 1, 2, len(read.METHODS), *counts.shape), 20., dtype=np.float64)
    index = read.METHODS.index
    sums[:, 0, 0, index('public')] -= 4
    sums[:, 0, 0, index('old_forward')] -= 2
    sums[:, 0, 0, index('old_reverse')] += 2
    sums[:, 0, 1, index('old_forward')] += 6
    rows = {(r['stage'], r['method'], r['reference'], r['bucket']): r
            for r in read.paired_rows(sums, ['vps7'], counts, draws=16)}
    expected = {('mix', 'old_forward', 'flat'): -1., ('mix', 'old_forward', 'public'): 1.,
                ('mix', 'old_forward', 'random_forward'): -1., ('mix', 'old_forward', 'old_reverse'): -2.,
                ('final_minus_mix', 'old_forward', 'old_forward'): 4.}
    for key, point in expected.items():
        row = rows[(*key, 'tail_linked')]
        assert (row['point'], row['lower'], row['upper'], row['n']) == (point, point, point, 6)
        assert row['n_models_negative'] == (4 if point < 0 else 0)
