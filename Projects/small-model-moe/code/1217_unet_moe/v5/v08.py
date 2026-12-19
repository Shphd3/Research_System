"""One-sided last-layer gains and projected attention aggregation."""
import math

import torch
from torch import nn
from torch.nn import functional as F

import v06
from v07 import V07


SIDES = ('q', 'k', 'both')
AGGREGATIONS = ('native', 'score_read', 'content_read')


class V08(V07):
    """Restrict private gains to one side or aggregate projected fused reads.

    The public route and the unselected side use unit gains. Score and content
    aggregation use the gate at each query, with one shared V and output path.
    """

    def __init__(self, base, mode, feature_dim=6, seed=1, center=0., jitter=.07, p0=.55,
                 *, site='input', credit='native', side='both', aggregation='native'):
        assert side in SIDES and (mode != 'shared' or side == 'both')
        assert aggregation in AGGREGATIONS
        assert aggregation == 'native' or (mode == 'fused' and site == 'projected')
        super().__init__(base, mode, feature_dim, seed, center, jitter, p0, site=site, credit=credit)
        self.side = side
        self.aggregation = aggregation
        if side == 'both':
            return
        if mode == 'linear':
            self.linear = v06._zero_linear(feature_dim, base.dim, self.model.tok_emb.weight, seed)
        else:
            # V06's first half already contains the prescribed local seeded draws.
            self.delta = nn.Parameter(self.delta.detach()[:, :base.dim].clone())

    def _gains(self):
        if self.side == 'both':
            return super()._gains()
        active = super()._gains()
        identity = torch.ones_like(active)
        return torch.cat((active, identity) if self.side == 'q' else (identity, active), dim=-1)

    def _head_projection(self, projected):
        return self._rotary(self._heads(projected))

    def _banks(self, ctx):
        """Return public and private (Q, K) heads, sharing any fixed projection."""
        projected_q = self._query(ctx.F, ctx.G)
        projected_k = self._key(ctx.G)
        public_q = self._head_projection(projected_q)
        public_k = self._head_projection(projected_k)
        yield public_q, public_k
        private_gains = self._gains()[1:].reshape(v06.ROUTES - 1, 2, self.model.dim)
        for q_gain, k_gain in private_gains:
            if self.side == 'k':
                q = public_q
            else:
                q_proj = projected_q * q_gain if self.site == 'projected' else self._query(ctx.F, ctx.G, q_gain)
                q = self._head_projection(q_proj)
            if self.side == 'q':
                k = public_k
            else:
                k_proj = projected_k * k_gain if self.site == 'projected' else self._key(ctx.G, k_gain)
                k = self._head_projection(k_proj)
            yield q, k

    def _single_side_read(self, ctx, value, gain):
        gains = (gain, None) if self.side == 'q' else (None, gain)
        return self._read(ctx.F, ctx.G, ctx.skip, value, *gains)

    def _aggregate(self, ctx, value, pi):
        banks = self._banks(ctx)
        q, k = next(banks)
        if self.aggregation == 'content_read':
            public = F.scaled_dot_product_attention(q, k, value, is_causal=True)
            content = public
            for route, (q, k) in enumerate(banks, 1):
                private = F.scaled_dot_product_attention(q, k, value, is_causal=True)
                content = content + pi[:, None, :, route, None] * (private - public)
            return self._finish(ctx.skip, content)

        scale = 1 / math.sqrt(q.shape[-1])
        public = (q @ k.transpose(-1, -2)) * scale
        scores = public
        for route, (q, k) in enumerate(banks, 1):
            private = (q @ k.transpose(-1, -2)) * scale
            scores = scores + pi[:, None, :, route, None] * (private - public)
        position = torch.arange(ctx.tokens.shape[1], device=q.device)
        attention = scores.masked_fill(position[None, :] > position[:, None], -torch.inf).softmax(-1)
        return self._finish(ctx.skip, attention @ value)

    def _predict(self, ctx, features):
        if self.side == 'both' and self.aggregation == 'native':
            return super()._predict(ctx, features)

        value = self._value(ctx)
        if self.mode == 'linear':
            assert features.shape == (*ctx.tokens.shape, self.feature_dim)
            logits = self._single_side_read(ctx, value, 1 + self.linear(features))
            return dict(logits=logits.unsqueeze(-2), log_gate=None)

        log_gate = self._log_gate(ctx, features)
        if self.mode == 'fused':
            pi = log_gate.exp()
            if self.aggregation == 'native' or (self.aggregation == 'score_read' and self.side == 'q'):
                # With shared K, blending projected Q gives the same row scores.
                gain = 1 + pi[..., 1:] @ (self.delta - 1)
                logits = self._single_side_read(ctx, value, gain)
            else:
                logits = self._aggregate(ctx, value, pi)
            return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)

        banks = self._banks(ctx)
        q, k = next(banks)
        public = self._finish(ctx.skip, F.scaled_dot_product_attention(q, k, value, is_causal=True))
        private = [F.scaled_dot_product_attention(q, k, value, is_causal=True) for q, k in banks]
        logits = self._finish(ctx.skip.repeat(v06.ROUTES - 1, 1, 1), torch.cat(private, dim=0))
        logits = torch.cat((public.unsqueeze(0), logits.unflatten(0, (v06.ROUTES - 1, len(ctx.tokens)))), dim=0)
        return dict(logits=logits.permute(1, 2, 0, 3), log_gate=log_gate)

    def _top1(self, ctx, features):
        if self.side == 'both':
            return super()._top1(ctx, features)
        route = v06._route_indices(self._log_gate(ctx, features))
        value = self._value(ctx)
        if not route.any():
            return self._read(ctx.F, ctx.G, ctx.skip, value)
        if self.side == 'q':
            gain = torch.cat((torch.ones_like(self.delta[:1]), self.delta), dim=0)
            return self._single_side_read(ctx, value, gain[route])

        # Group query positions by route. Each group sees that route's entire K bank.
        position = torch.arange(ctx.tokens.shape[1], device=route.device)
        attended = torch.empty_like(value)
        for branch, (q, k) in enumerate(self._banks(ctx)):
            for doc, choices in enumerate(route):
                rows = (choices == branch).nonzero(as_tuple=True)[0]
                if rows.numel():
                    read = F.scaled_dot_product_attention(q[doc:doc + 1].index_select(2, rows),
                                                         k[doc:doc + 1], value[doc:doc + 1],
                                                         attn_mask=position <= rows[:, None])
                    attended[doc].index_copy_(1, rows, read[0])
        return self._finish(ctx.skip, attended)
