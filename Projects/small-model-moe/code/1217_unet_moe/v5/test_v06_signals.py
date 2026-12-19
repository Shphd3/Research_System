import math
from types import SimpleNamespace

import pytest
import torch

from nat_gain import NaturalGain, views
from per_layer import _apply_rotary
from test_nat_gain import BACKBONES, backbone
from v06 import V06
from v06_signals import MATCH_NAMES, PREDICTION_NAMES, causal_views, match_features, prediction_features, shuffle_documents


def text():
    return torch.tensor([[2, 3, 2, 3, 2, 4, 2, 3, 2, 3, 2, 4, 2, 3, 2, 4, 2, 3],
                         [4, 4, 4, 4, 3, 4, 4, 4, 2, 4, 4, 3, 4, 4, 2, 4, 4, 4]])


def antecedents(row, t):
    same = [j for j in range(t) if row[j] == row[t]]
    pair = [j for j in same if j and row[j - 1] == row[t - 1]]
    return same, [j + 1 for j in same], [j + 1 for j in pair]


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
def test_public_matching_matches_scalar_head_reference(match, coupling, condition):
    base = backbone(match, coupling, condition)
    model = V06(base, 'learned')
    tokens = text()
    ctx = model.encode(tokens)
    values, names = match_features(model, ctx)
    assert names == tuple(f'match_head_{h}_{name}' for h in range(base.heads) for name in MATCH_NAMES)
    assert values.dtype == torch.float32 and not values.requires_grad and torch.isfinite(values).all()
    old = NaturalGain(base, 'frozen')
    torch.testing.assert_close(match_features(old, old.encode(tokens))[0], values)
    attn = base.layers[-1].attn
    q = attn.q_proj(ctx.F, ctx.G) if coupling else attn.q_proj(ctx.G if match == 'gg' else ctx.F)
    phase = base._phase_cos[:, :tokens.shape[1]], base._phase_sin[:, :tokens.shape[1]]
    q, k = (_apply_rotary(p.reshape(*tokens.shape, base.heads, base.head_dim).transpose(1, 2), *phase)
            for p in (q, attn.k_proj(ctx.G)))
    expected = torch.empty_like(values).unflatten(-1, (base.heads, len(MATCH_NAMES)))
    for b, row in enumerate(tokens.tolist()):
        for t in range(len(row)):
            same, successors, pair = antecedents(row, t)
            for h in range(base.heads):
                z = torch.stack([q[b, h, t].dot(k[b, h, j]) for j in range(t + 1)]) / math.sqrt(base.head_dim)
                p = z.softmax(0)
                expected[b, t, h] = torch.tensor([z.max() - z.mean(), p.max(),
                    -sum(p * z.log_softmax(0)) / math.log(t + 1) if t else 0., p[t],
                    p[same].sum(), p[successors].sum(), p[successors[-1]] if successors else 0.,
                    p[pair].sum(), p[max(0, t - 16):t].sum()])
    torch.testing.assert_close(values, expected.flatten(-2), atol=4e-7, rtol=2e-6)
    with torch.no_grad():
        model.delta.mul_(12)
        model.gate.bias.add_(5.)
    torch.testing.assert_close(match_features(model, ctx)[0], values, atol=0, rtol=0)


def test_prediction_counts_each_visible_token_once_and_uses_latest():
    tokens = text()[:, :12]
    logits = torch.randn(*tokens.shape, 9, generator=torch.Generator().manual_seed(8), requires_grad=True)
    actual, names = prediction_features(logits, tokens)
    assert names == PREDICTION_NAMES and actual.dtype == torch.float32 and not actual.requires_grad
    p = logits.detach().softmax(-1)
    expected = torch.empty_like(actual)
    for i, row in enumerate(tokens.tolist()):
        for t in range(len(row)):
            _, same, pair = antecedents(row, t)
            dist = p[i, t]
            one, two = dist.topk(2).values
            def mass(positions):
                return dist[sorted({row[j] for j in positions})].sum()
            expected[i, t] = torch.tensor([-(dist * dist.log()).sum() / math.log(len(dist)), one, one - two,
                mass(range(t + 1)), mass(same), dist[row[same[-1]]] if same else 0., mass(pair),
                dist[row[pair[-1]]] if pair else 0., int(dist.argmax()) in {row[j] for j in same}])
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(actual).all() and ((actual >= 0) & (actual <= 1 + 1e-6)).all()
    # Row 0, query 8 has repeated successor IDs 3 and one successor ID 4.
    torch.testing.assert_close(actual[0, 8, 4], p[0, 8, 3] + p[0, 8, 4])


def test_prefix_causality_single_token_and_shuffled_position_alignment():
    model = V06(backbone('fg', 'stack', 'g'), 'uniform')
    full = text()[:, :10]
    context = model.encode(full)
    logits = model.predict(context)['logits'][..., 0, :]
    names = ('prefix', 'match', 'prediction')
    features = causal_views(model, context, None, {}, logits, names)
    single = causal_views(model, model.encode(full[:, :1]), None, {}, logits[:, :1], names)
    head = single['match'][0].reshape(2, 1, model.model.heads, len(MATCH_NAMES))
    torch.testing.assert_close(head, torch.tensor([0., 1., 0., 1., 0., 0., 0., 0., 0.]).expand_as(head))
    assert not single['prediction'][0][..., 4:].any()
    for length in (1, 5, 8):
        prefix = causal_views(model, model.encode(full[:, :length]), None, {}, logits[:, :length], names)
        changed = full.clone()
        changed[:, length:] = 1
        ctx = model.encode(changed)
        public = model.predict(ctx)['logits'][..., 0, :]
        perturbed = causal_views(model, ctx, None, {}, public, names)
        for name in names:
            values, columns = features[name]
            torch.testing.assert_close(values[:, :length], prefix[name][0], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(values[:, :length], perturbed[name][0][:, :length], atol=2e-6, rtol=1e-5)
            assert columns == prefix[name][1] == perturbed[name][1]
            shuffled, permutation = shuffle_documents(values, 11)
            short, short_perm = shuffle_documents(prefix[name][0], 11)
            torch.testing.assert_close(shuffled[:, :length], short, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(permutation, short_perm)
    data = torch.arange(30).reshape(5, 3, 2).float().requires_grad_()
    shuffled, order = shuffle_documents(data, 20)
    assert not shuffled.requires_grad and (order != torch.arange(5)).all()
    torch.testing.assert_close(order.sort().values, torch.arange(5))
    torch.testing.assert_close(shuffled, data[order])


def test_t4_views_share_exact_values_and_names():
    model = V06(backbone('gg'), 'uniform')
    ctx = model.encode(text()[:, :3])
    basis = torch.zeros(8), torch.eye(8)[:, :3]
    encoder = SimpleNamespace(k=16, b_dec=torch.zeros(8), decoder=torch.zeros(20, 8),
        encode=lambda x: (torch.arange(16).expand(*x.shape[:-1], 16), x.repeat(1, 1, 2).relu()))
    names = ('prefix', 'hidden', 'pca', 'scores', 'sae', 'random')
    encoders = dict(sae=encoder, random=encoder)
    actual = causal_views(model, ctx, basis, encoders, requested=names)
    assert tuple(actual) == names
    for name in names:
        expected, columns = views(ctx, name, basis=basis, encoder=encoders.get(name))
        torch.testing.assert_close(actual[name][0], expected, atol=0, rtol=0)
        assert actual[name][1] == columns and not actual[name][0].requires_grad
