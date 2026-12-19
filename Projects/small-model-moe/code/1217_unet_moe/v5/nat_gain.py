"""Causal last-layer Q/K gains over the frozen N10e PerLayer backbone."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from joint_query import BoundQuery
from per_layer import PerLayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('frozen', 'shared', 'static', 'linear', 'route', 'shared_route')
ROUTED = ('route', 'shared_route')
CONDITIONED = ('linear', *ROUTED)
PREFIX_NAMES = ('token_seen', 'log_token_count', 'reciprocal_token_age', 'adjacent_pair_count',
                'log_position', 'previous_continuation_agreement')


@dataclass(frozen=True)
class Context:
    """One input batch and its frozen prefix states in [batch, time, channel] order."""
    tokens: torch.Tensor
    F: torch.Tensor
    G: torch.Tensor
    scores: torch.Tensor
    h0: torch.Tensor
    skip: torch.Tensor
    lexical: torch.Tensor


def _validate_backbone(model):
    assert isinstance(model, PerLayer)
    assert (model.depth, model.topk, model.experts, model.balance, model.route) == (3, 2, 4, 'aux', 'flat')
    assert model.lexical and model.rotary and model.rotary_layers == 'rrr'
    assert (model.first_window, model.last_phase) == (16, 'heads')
    assert model.match in ('gg', 'fg'), 'NaturalGain supports N10e gg and fg only'
    assert model.relation is model.scales is None
    assert all(layer.content_path == 'native' for layer in model.layers)
    attn = model.layers[-1].attn
    assert isinstance(attn.k_proj, nn.Linear) and attn.k_proj.bias is None
    if model.coupling is None:
        assert model.condition is None
        assert isinstance(attn.q_proj, nn.Linear) and attn.q_proj.bias is None
    else:
        assert (model.match, model.coupling, model.condition) == ('fg', 'stack', 'g'), (
            'NaturalGain supports only fg stack with condition g for coupled queries'
        )
        assert isinstance(attn.q_proj, BoundQuery) and attn.q_proj.mode == 'stack'
    assert all(p.dtype == torch.float32 for p in model.parameters())


class NaturalGain(nn.Module):
    """Own an independent backbone copy and expose only the selected trainables.

    encode(tokens) accepts [B,T] token IDs and returns a detached Context.
    decode(context, features) and forward(tokens, features) return logits,
    gate probabilities (or None), and the last MoE layer's raw router scores.
    Supply causal [B,T,feature_dim] features for linear and routed modes.
    A context can be reused across updates to this arm's trainable parameters.
    """

    def __init__(self, model, mode, feature_dim=0, routes=2, seed=0):
        super().__init__()
        _validate_backbone(model)
        assert mode in MODES
        assert feature_dim > 0 if mode in CONDITIONED else feature_dim == 0
        if mode in ROUTED:
            assert routes >= 2
        self.model = deepcopy(model).requires_grad_(False).eval()
        self.mode, self.feature_dim = mode, feature_dim
        self.delta = None
        self.linear = None
        self.gate = None
        dim = model.dim
        device = model.tok_emb.weight.device
        if mode in ('shared', 'shared_route'):
            attn = self.model.layers[-1].attn
            attn.q_proj.requires_grad_(True)
            attn.k_proj.weight.requires_grad_(True)
        if mode == 'static' or mode in ROUTED:
            self.delta = nn.Parameter(torch.zeros(1 if mode == 'static' else routes, 2 * dim,
                                                  device=device, dtype=torch.float32))
        if mode in CONDITIONED:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                projection = nn.Linear(feature_dim, routes if mode in ROUTED else 2 * dim,
                                       device='cpu', dtype=torch.float32)
                nn.init.zeros_(projection.bias)
                if mode in ROUTED:
                    nn.init.normal_(projection.weight, std=1 / math.sqrt(feature_dim))
                else:
                    nn.init.zeros_(projection.weight)
            if mode in ROUTED:
                self.gate = projection.to(device)
            else:
                self.linear = projection.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def optimizer_groups(self):
        """Return disjoint optimizer parameter dictionaries named shared, gain and gate."""
        groups = []
        if self.mode in ('shared', 'shared_route'):
            attn = self.model.layers[-1].attn
            groups.append(dict(name='shared', params=[*attn.q_proj.parameters(), attn.k_proj.weight]))
        if self.delta is not None:
            groups.append(dict(name='gain', params=[self.delta]))
        if self.linear is not None:
            groups.append(dict(name='gain', params=list(self.linear.parameters())))
        if self.gate is not None:
            groups.append(dict(name='gate', params=list(self.gate.parameters())))
        return groups

    def route(self, features=None):
        """Return (probabilities, multiplicative Q/K gains), each None when absent.

        Static gains have shape [1,2*dim]. Conditioned gains have shape
        [B,T,2*dim], with Q channels first. Only routed modes return probabilities.
        """
        probability = None
        if self.mode not in CONDITIONED:
            assert features is None
            return None, None if self.delta is None else 1 + self.delta
        with _disable_autocast(features.device):
            features = features.float()
            if self.gate is None:
                delta = self.linear(features)
            else:
                probability = self.gate(features).softmax(-1)
                delta = probability @ self.delta
        return probability, 1 + delta

    @torch.no_grad()
    def encode(self, tokens):
        _, t = tokens.shape
        m = self.model
        assert 1 <= t <= min(256, m.span)
        h0 = m.tok_emb(tokens)
        rotary = (m._rope_cos[:t], m._rope_sin[:t])
        fine = m.layers[0](h0, m.topk, None, local_mask=m._local[:t, :t], rotary=rotary)[0]
        skip, _, _, _, scores, _ = m.layers[1](fine, m.topk, None, rotary=rotary)
        norm = m.layers[-1].norm1
        return Context(tokens, norm(fine), norm(skip), scores, h0, skip, norm(h0))

    def decode(self, context, features=None):
        m = self.model
        b, t, dim = context.G.shape
        if self.mode in CONDITIONED:
            assert features is not None and features.shape == (b, t, self.feature_dim)
        probabilities, gains = self.route(features)
        layer = m.layers[-1]
        attn = layer.attn
        if m.coupling == 'stack':
            q = attn.q_proj(context.F, context.G)
        else:
            q = attn.q_proj(context.G if m.match == 'gg' else context.F)
        k = attn.k_proj(context.G)
        v = attn.v_proj(context.lexical)
        if gains is not None:
            gq, gk = gains.chunk(2, dim=-1)
            q, k = (q * gq).to(q.dtype), (k * gk).to(k.dtype)
        q, k, v = (x.reshape(b, t, layer.heads, layer.head_dim).transpose(1, 2) for x in (q, k, v))
        cos, sin = m._phase_cos[:, :t], m._phase_sin[:, :t]
        q, k = _apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = context.skip + attn.o_proj(attended.transpose(1, 2).reshape(b, t, dim))

        x = layer.norm2(h)
        with _disable_autocast(x.device):
            scores = F.linear(x.float(), layer.router.weight.float())
            top = torch.topk(scores, k=m.topk, dim=-1, largest=True, sorted=False).indices
            weights = torch.zeros_like(scores).scatter(-1, top, scores.gather(-1, top).softmax(-1))
        expanded = x.reshape(b * t, dim).unsqueeze(0).expand(layer.experts, b * t, dim)
        expert_hidden = F.gelu(torch.bmm(expanded, layer.expert_w1))
        expert_out = torch.bmm(expert_hidden, layer.expert_w2).transpose(0, 1).reshape(b, t, layer.experts, dim)
        h = h + (expert_out * weights.to(expert_out.dtype).unsqueeze(-1)).sum(dim=-2)
        return dict(logits=m.lm_head(m.final_norm(h)), gate=probabilities, scores=scores)

    def forward(self, tokens, features=None):
        return self.decode(self.encode(tokens), features)


def _prefix_features(tokens):
    """Count only occurrences and pair completions strictly before each query."""
    b, t = tokens.shape
    pos = torch.arange(t, device=tokens.device)
    same = tokens[:, :, None] == tokens[:, None, :]
    earlier = pos[None, :] < pos[:, None]
    previous = same & earlier
    count = previous.sum(-1)
    last = torch.where(previous, pos, -1).amax(-1)
    second = torch.where(previous & (pos < last.unsqueeze(-1)), pos, -1).amax(-1)
    age = (pos - last).float().reciprocal().masked_fill(last < 0, 0)
    # For completions i,j >= 1, match the current tokens and their predecessors.
    pair = same[:, 1:, 1:] & same[:, :-1, :-1] & earlier[1:, 1:]
    pair_count = F.pad(pair.sum(-1), (1, 0))
    # Both earlier occurrences have a continuation at or before the query.
    agreement = (second >= 0) & (tokens.gather(1, last + 1) == tokens.gather(1, second + 1))
    return torch.stack((count > 0, count.float().log1p(), age, pair_count,
                        pos.float().log1p().expand(b, t), agreement), dim=-1)


@torch.no_grad()
def views(context, kind, basis=None, encoder=None):
    """Return (detached [B,T,C] features, channel names).

    PCA basis is (center [dim], vectors [dim,C]) fitted by the caller.
    SAE/random use a Top-16 encoder on G and scatter into dictionary channels.
    Prefix agreement is zero when fewer than two earlier occurrences exist.
    """
    if kind == 'prefix':
        return _prefix_features(context.tokens), PREFIX_NAMES
    if kind == 'hidden':
        value = context.G
    elif kind == 'scores':
        value = context.scores
    elif kind == 'pca':
        center, vectors = basis
        value = (context.G - center) @ vectors
    elif kind in ('sae', 'random'):
        assert encoder.k == 16 and encoder.b_dec.shape == (context.G.shape[-1],)
        idx, magnitude = encoder.encode(context.G)
        width = encoder.decoder.shape[0]
        value = magnitude.new_zeros((*magnitude.shape[:-1], width)).scatter_(-1, idx, magnitude)
    else:
        raise ValueError(f'Unknown natural gain view {kind!r}')
    return value.detach(), tuple(f'{kind}_{i}' for i in range(value.shape[-1]))
