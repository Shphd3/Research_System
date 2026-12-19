"""Causal public matching and prediction views for v06 routing probes.

With cached context and no projection reuse, match adds two public D-by-D
projections (2*B*T*D**2 MACs), per-head RoPE, and explicit full-square QK
(B*T**2*D MACs). Softmax and the reductions process B*H*T**2 entries.
It needs neither V projection nor the public FFN or vocabulary head.
Prediction requires a complete public prediction including its vocabulary
head. Budget it as an additional public read when none is already available.
Feature extraction then processes B*T*V probabilities and B*T**2 prefix
pairs, with no joint prefix-position by vocabulary allocation.
"""
import math

import torch
from torch.nn import functional as F

import nat_gain
from per_layer import _apply_rotary
from pyramid import _disable_autocast
from v06 import V06


BASELINE_VIEWS = ('prefix', 'hidden', 'pca', 'scores', 'sae', 'random')
MATCH_NAMES = ('logit_peak_minus_mean', 'max_attention', 'entropy_normalized', 'self_mass',
               'same_token_mass', 'successor_mass', 'latest_successor_mass',
               'pair_successor_mass', 'previous_16_mass')
PREDICTION_NAMES = ('entropy_normalized', 'max_confidence', 'top1_top2_gap', 'visible_unique_mass',
                    'successor_unique_mass', 'latest_successor_probability',
                    'pair_successor_unique_mass', 'latest_pair_successor_probability',
                    'argmax_in_successors')


def _prefix_sets(tokens):
    """Masks use axes [document, query position, visible key position]."""
    position = torch.arange(tokens.shape[1], device=tokens.device)
    age = position[:, None] - position
    same = tokens[:, :, None] == tokens[:, None, :]
    earlier_same = same & (age > 0)
    earlier_pair = same[:, 1:, 1:] & same[:, :-1, :-1] & (age[1:, 1:] > 0)
    earlier_pair = F.pad(earlier_pair, (1, 0, 1, 0))
    # Shift antecedent j to successor j+1. Since j<t, the successor is visible.
    successors = F.pad(earlier_same, (1, 0))[..., :-1]
    pair_successors = F.pad(earlier_pair, (1, 0))[..., :-1]
    return position, age, earlier_same, successors, pair_successors


def _latest(mask, position):
    # No observed successor is at position zero, which serves as the sentinel.
    return torch.where(mask, position, 0).amax(-1)


def _public_qk(arm, ctx):
    if isinstance(arm, V06):
        q = arm._rotary(arm._heads(arm._query(ctx.F, ctx.G)))
        k = arm._rotary(arm._heads(arm._key(ctx.G)))
        return q, k
    # The frozen T4 baseline uses the same native projections and phase layout.
    model = arm.model
    attn = model.layers[-1].attn
    if model.coupling == 'stack':
        q = attn.q_proj(ctx.F, ctx.G)
    else:
        q = attn.q_proj(ctx.G if model.match == 'gg' else ctx.F)
    k = attn.k_proj(ctx.G)
    t = ctx.tokens.shape[1]
    phase = model._phase_cos[:, :t], model._phase_sin[:, :t]
    return tuple(_apply_rotary(x.unflatten(-1, (model.heads, model.head_dim)).transpose(1, 2), *phase)
                 for x in (q, k))


@torch.no_grad()
def match_features(arm, ctx):
    """Return FP32 [B,T,H*9] in head-major order using unmodulated public Q and K."""
    assert 1 <= ctx.tokens.shape[1] <= 256
    position, age, earlier, successors, pairs = _prefix_sets(ctx.tokens)
    with _disable_autocast(ctx.tokens.device):
        q, k = _public_qk(arm, ctx)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        causal = age >= 0
        visible_logits = logits.masked_fill(~causal, -torch.inf)
        weights = visible_logits.softmax(-1)
        peak_gap = visible_logits.amax(-1) - logits.masked_fill(~causal, 0).sum(-1) / (position + 1)
        entropy_scale = torch.where(position > 0, (position + 1).float().log(), 1.)
        entropy = torch.special.entr(weights).sum(-1) / entropy_scale
        latest = _latest(successors, position)
        last_mass = weights.gather(-1, latest[:, None, :, None].expand(-1, q.shape[1], -1, 1)).squeeze(-1)
        values = torch.stack((peak_gap, weights.amax(-1), entropy, weights.diagonal(dim1=-2, dim2=-1),
                              (weights * earlier[:, None]).sum(-1), (weights * successors[:, None]).sum(-1),
                              last_mass.masked_fill(latest[:, None] == 0, 0), (weights * pairs[:, None]).sum(-1),
                              (weights * ((age > 0) & (age <= 16))).sum(-1)), dim=-1)
    names = tuple(f'match_head_{head}_{name}' for head in range(q.shape[1]) for name in MATCH_NAMES)
    return values.transpose(1, 2).flatten(-2), names


def _token_presence(token_ids, mask, probability):
    """Deduplicate fixed destinations using integer counts before probability reduction."""
    counts = torch.zeros_like(probability, dtype=torch.int32)
    counts.scatter_add_(-1, token_ids, mask.expand_as(token_ids).to(torch.int32))
    return counts > 0


def _latest_probability(probability, tokens, mask, position):
    latest = _latest(mask, position)
    token = tokens.gather(1, latest)
    return probability.gather(-1, token[..., None]).squeeze(-1).masked_fill(latest == 0, 0)


@torch.no_grad()
def prediction_features(public_logits, tokens):
    """Return FP32 [B,T,9] from public [B,T,V] logits and visible token IDs.

    The two successor masses count each vocabulary ID once. Latest-successor
    probabilities use the most recent matching antecedent. A match set with
    no visible successor contributes zero. Argmax ties pick the lowest ID.
    """
    tokens = tokens.long()
    position, age, _, successors, pairs = _prefix_sets(tokens)
    probability = public_logits.float().softmax(-1)
    entropy = torch.special.entr(probability).sum(-1) / math.log(probability.shape[-1])
    first, second = probability.topk(2, dim=-1).values.unbind(-1)
    token_ids = tokens[:, None, :].expand(-1, tokens.shape[1], -1)
    visible = (probability * _token_presence(token_ids, age >= 0, probability)).sum(-1)
    successor_tokens = _token_presence(token_ids, successors, probability)
    successor_mass = (probability * successor_tokens).sum(-1)
    argmax = public_logits.argmax(-1, keepdim=True)
    argmax_seen = successor_tokens.gather(-1, argmax).squeeze(-1)
    del successor_tokens
    pair_mass = (probability * _token_presence(token_ids, pairs, probability)).sum(-1)
    values = torch.stack((entropy, first, first - second, visible, successor_mass,
                          _latest_probability(probability, tokens, successors, position), pair_mass,
                          _latest_probability(probability, tokens, pairs, position), argmax_seen), dim=-1)
    return values, PREDICTION_NAMES


@torch.no_grad()
def causal_views(arm, ctx, basis, encoders, public_logits=None, requested=('prefix',)):
    """Return requested named views in order. Supply public_logits for prediction."""
    result = {}
    with _disable_autocast(ctx.tokens.device):
        for name in requested:
            if name == 'match':
                result[name] = match_features(arm, ctx)
            elif name == 'prediction':
                result[name] = prediction_features(public_logits, ctx.tokens)
            else:
                encoder = encoders[name] if name in ('sae', 'random') else None
                value, names = nat_gain.views(ctx, name, basis=basis, encoder=encoder)
                result[name] = (value.float(), names)
    return result


@torch.no_grad()
def shuffle_documents(value, seed):
    """Return (value[permutation], permutation), preserving each token coordinate.

    Use a batch of at least two independent, position-aligned documents. The
    seeded CPU permutation is one cycle, so every recipient gets a different
    donor. Reuse the seed and document order to align multiple shuffled views.
    """
    assert len(value) >= 2
    rng = torch.Generator(device='cpu').manual_seed(seed)
    cycle = torch.randperm(len(value), generator=rng, device='cpu')
    permutation = torch.empty_like(cycle)
    permutation[cycle] = cycle.roll(-1)
    permutation = permutation.to(value.device)
    return value.index_select(0, permutation), permutation
