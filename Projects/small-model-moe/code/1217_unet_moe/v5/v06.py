"""Independent last-layer QK routes over the frozen N10e causal MoE.

Call encode(tokens) once, then predict(context, features) for training or
scoring, or top1(context, features) for single-route inference. Callers supply
causal features and set deterministic FP32 backend options, including TF32 off.

For B documents of length T, width D and vocabulary V, predict uses B*T Q/K
projections per route, B*T shared V projections, and one native O/FFN/head
per route and position. Its causal attention costs D*T*(T+1) MACs per
route and document for QK and AV, excluding scalar operations. Native FFN
executes all E expert matmuls at 2*E*D*hidden MACs per position and prediction
and uses Top-2 weights. The vocabulary projection costs D*V per prediction.
Top1 uses at most 4*B*T K projections and B*T Q/V/O/FFN/head evaluations.
Grouped Top1 SDPA uses a full key axis with a position mask, so its full-square
accounting is 2*B*D*T*T MACs, independent of the number of nonempty groups.
The common early layers run once. Training exposes B*T*R*V FP32 logits and
uses batched SDPA with no explicit prefix-by-query expansion of keys.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nat_gain import NaturalGain
from per_layer import _apply_rotary
from pyramid import _disable_autocast


INDEPENDENT = ('uniform', 'prior', 'learned', 'protect')
SINGLE = ('shared', 'linear', 'fused')
MODES = (*SINGLE, *INDEPENDENT)
ROUTES = 4


def _zero_linear(width, outputs, reference, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        layer = nn.Linear(width, outputs, device='cpu', dtype=torch.float32)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer.to(reference)


class V06(NaturalGain):
    """Use NaturalGain's detached Context and train only the named QK/gate groups."""

    def __init__(self, base, mode, feature_dim=6, seed=1, center=0., jitter=.07, p0=.55):
        assert mode in MODES
        super().__init__(base, 'shared' if mode == 'shared' else 'frozen')
        self.mode = mode
        self.feature_dim = feature_dim
        reference = self.model.tok_emb.weight
        if mode == 'linear':
            self.linear = _zero_linear(feature_dim, 2 * base.dim, reference, seed)
        elif mode != 'shared':
            rng = torch.Generator(device='cpu').manual_seed(seed)
            noise = torch.randn(ROUTES - 1, base.dim, generator=rng, device='cpu', dtype=torch.float32)
            q = center + jitter * noise.to(reference)
            self.delta = nn.Parameter(torch.cat((q, torch.ones_like(q)), dim=-1))
            if mode != 'uniform':
                self.gate = _zero_linear(feature_dim, ROUTES, reference, seed)
                with torch.no_grad():
                    self.gate.bias[0] = math.log(3 * p0 / (1 - p0))

    def encode(self, tokens):
        with _disable_autocast(tokens.device):
            return super().encode(tokens)

    def _gains(self):
        # Public identity has no optimizer state and cannot move under weight decay.
        return torch.cat((self.delta.new_ones(1, self.delta.shape[-1]), self.delta), dim=0)

    def _log_gate(self, context, features):
        if self.mode == 'uniform':
            assert features is None
            return context.G.new_full((*context.tokens.shape, ROUTES), -math.log(ROUTES))
        assert features.shape == (*context.tokens.shape, self.feature_dim)
        return self.gate(features).log_softmax(-1)

    def _query(self, fine, global_, gain=None):
        model = self.model
        proj = model.layers[-1].attn.q_proj
        if model.coupling == 'stack':
            return proj(fine, global_) if gain is None else proj(fine * gain, global_ * gain)
        source = global_ if model.match == 'gg' else fine
        return proj(source if gain is None else source * gain)

    def _key(self, global_, gain=None):
        return self.model.layers[-1].attn.k_proj(global_ if gain is None else global_ * gain)

    def _heads(self, x):
        return x.unflatten(-1, (self.model.heads, self.model.head_dim)).transpose(1, 2)

    def _rotary(self, x):
        t = x.shape[-2]
        return _apply_rotary(x, self.model._phase_cos[:, :t], self.model._phase_sin[:, :t])

    def _finish(self, skip, attended):
        """Last-layer residual, native Top-2 content path and shared vocabulary head."""
        model = self.model
        layer = model.layers[-1]
        h = skip + layer.attn.o_proj(attended.transpose(1, 2).reshape_as(skip))
        x = layer.norm2(h)
        router = layer.router(x)
        top = router.topk(model.topk, dim=-1, sorted=False).indices
        weights = torch.zeros_like(router).scatter(-1, top, router.gather(-1, top).softmax(-1))
        expanded = x.reshape(-1, model.dim).unsqueeze(0).expand(model.experts, -1, -1)
        hidden = F.gelu(torch.bmm(expanded, layer.expert_w1))
        values = torch.bmm(hidden, layer.expert_w2).transpose(0, 1)
        values = values.reshape(*x.shape[:-1], model.experts, model.dim)
        h = h + (values * weights.unsqueeze(-1)).sum(-2)
        return model.lm_head(model.final_norm(h))

    def _read(self, fine, global_, skip, value, q_gain=None, k_gain=None):
        q = self._rotary(self._heads(self._query(fine, global_, q_gain)))
        k = self._rotary(self._heads(self._key(global_, k_gain)))
        return self._finish(skip, F.scaled_dot_product_attention(q, k, value, is_causal=True))

    def _value(self, context):
        return self._heads(self.model.layers[-1].attn.v_proj(context.lexical))

    def predict(self, context, features=None):
        """Return logits [B,T,R,V] and log_gate [B,T,4] when a route prior exists."""
        with _disable_autocast(context.tokens.device):
            return self._predict(context, features)

    def _predict(self, ctx, features):
        value = self._value(ctx)
        if self.mode in SINGLE:
            log_gate, q_gain, k_gain = None, None, None
            if self.mode == 'shared':
                assert features is None
            elif self.mode == 'linear':
                assert features.shape == (*ctx.tokens.shape, self.feature_dim)
                q_gain, k_gain = (1 + self.linear(features)).chunk(2, dim=-1)
            else:
                log_gate = self._log_gate(ctx, features)
                q_gain, k_gain = (log_gate.exp() @ self._gains()).chunk(2, dim=-1)
            logits = self._read(ctx.F, ctx.G, ctx.skip, value, q_gain, k_gain)
            return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)

        log_gate = self._log_gate(ctx, features)
        # Keep the public path in the native batch layout for exact identity.
        public = self._read(ctx.F, ctx.G, ctx.skip, value)
        private_routes = ROUTES - 1
        b, t, d = ctx.G.shape

        def repeat_routes(x):
            return x.unsqueeze(0).expand(private_routes, *x.shape).flatten(0, 1)

        private = self.delta[:, None, None, :].expand(-1, b, 1, -1).reshape(private_routes * b, 1, 2 * d)
        q_gain, k_gain = private.chunk(2, dim=-1)
        logits = self._read(repeat_routes(ctx.F), repeat_routes(ctx.G), repeat_routes(ctx.skip),
                            repeat_routes(value), q_gain, k_gain)
        logits = torch.cat((public.unsqueeze(0), logits.unflatten(0, (private_routes, b))), dim=0)
        return dict(logits=logits.permute(1, 2, 0, 3), log_gate=log_gate)

    def forward(self, tokens, features=None):
        return self.predict(self.encode(tokens), features)

    @torch.no_grad()
    def top1(self, context, features=None):
        """Return [B,T,V] with one routed query read and one FFN per position."""
        with _disable_autocast(context.tokens.device):
            if self.mode in SINGLE:
                return self._predict(context, features)['logits'].squeeze(-2)
            return self._top1(context, features)

    def _top1(self, ctx, features):
        route = _route_indices(self._log_gate(ctx, features))
        value = self._value(ctx)
        if not route.any():
            return self._read(ctx.F, ctx.G, ctx.skip, value)
        b, t, d = ctx.G.shape
        q_gain, k_gain = self._gains().chunk(2, dim=-1)
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G, q_gain[route])))
        key_input = ctx.G.unsqueeze(0) * k_gain[:, None, None, :]
        keys = self._rotary(self._heads(self._key(key_input.reshape(ROUTES * b, t, d))))
        keys = keys.unflatten(0, (ROUTES, b))
        position = torch.arange(t, device=q.device)
        attended = torch.empty_like(q)
        for doc in range(b):
            for expert in range(ROUTES):
                rows = (route[doc] == expert).nonzero(as_tuple=True)[0]
                if rows.numel():
                    mask = position <= rows[:, None]
                    read = F.scaled_dot_product_attention(q[doc:doc + 1].index_select(2, rows),
                                                         keys[expert, doc:doc + 1], value[doc:doc + 1],
                                                         attn_mask=mask)
                    attended[doc].index_copy_(1, rows, read[0])
        return self._finish(ctx.skip, attended)


def _route_indices(log_gate):
    """Use causal position modulo four for exactly uniform priors; other ties pick first."""
    position = torch.arange(log_gate.shape[1], device=log_gate.device) % ROUTES
    uniform = (log_gate == log_gate[..., :1]).all(-1)
    return torch.where(uniform, position, log_gate.argmax(-1))


def _answer_log_probs(logits, target):
    # Each log-softmax is vocabulary-local. Retain only the selected answer per route.
    index = target.unsqueeze(-1)
    return torch.stack([part.log_softmax(-1).gather(-1, index).squeeze(-1)
                        for part in logits.unbind(-2)], dim=-1)


def objective(pred, target, valid, mode, cut=.95):
    """Mean CE over valid positions and detached diagnostics over all positions.

    target holds a vocabulary ID at every position, including unsupervised ones.
    valid is the supervision mask with at least one true position. admitted is
    the supervised write count. If has_admitted is false, skip gain Adam for
    protect, including its moments and clock. Gate Adam still receives its
    marginal gradient. This function adds no MoE balancing term.
    """
    log_y = _answer_log_probs(pred['logits'], target)
    admit = valid
    stats = {}
    if mode in SINGLE:
        nll = -log_y.squeeze(-1)
    else:
        log_gate = pred['log_gate']
        joint = log_gate + log_y
        nll = -joint.logsumexp(-1)
        prior = log_gate.detach().exp()
        resp = joint.detach().softmax(-1)
        stats.update(prior=prior, resp=resp, log_y=log_y.detach())
        if mode == 'protect' and cut != 1:
            admit = valid & (prior[..., 0] < cut)
    denominator = valid.sum()
    loss = nll.masked_fill(~valid, 0).sum() / denominator
    if mode in ('prior', 'protect'):
        credit = prior if mode == 'prior' else resp
        gate_loss = -(resp * log_gate).sum(-1).masked_fill(~valid, 0).sum() / denominator
        qk_loss = -(credit * log_y).sum(-1).masked_fill(~admit, 0).sum() / denominator
        surrogate = gate_loss + qk_loss
        loss = loss.detach() + (surrogate - surrogate.detach())
    admitted = admit.sum()
    return loss, dict(**stats, admitted=admitted, has_admitted=admitted > 0, nll=nll.detach())


@torch.no_grad()
def scores(pred, y):
    """Token CE for prior Top1, prior mix, best route, uniform mix and public identity."""
    log_y = _answer_log_probs(pred['logits'], y)
    if log_y.shape[-1] == 1:
        ce = -log_y.squeeze(-1)
        zero = torch.zeros_like(y)
        return dict(top1=ce, mix=ce, oracle=ce, uniform=ce, public=ce, route=zero, best=zero)
    log_gate = pred['log_gate']
    route = _route_indices(log_gate)
    best_log_y, best = log_y.max(-1)
    return dict(top1=-log_y.gather(-1, route.unsqueeze(-1)).squeeze(-1),
                mix=-(log_gate + log_y).logsumexp(-1), oracle=-best_log_y,
                uniform=math.log(ROUTES) - log_y.logsumexp(-1), public=-log_y[..., 0],
                route=route, best=best)
