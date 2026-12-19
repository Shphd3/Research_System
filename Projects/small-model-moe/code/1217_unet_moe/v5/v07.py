"""Independent interventions on route credit and Q/K gain location."""
import torch
from torch.nn import functional as F

from pyramid import _disable_autocast
import v06
from v06_signals import causal_views


SITES = ('input', 'projected')
CREDITS = ('native', 'expected', 'expected_post')


class V07(v06.V06):
    """Use V06 modes, gains and optimizer groups with two optional interventions."""

    def __init__(self, base, mode, feature_dim=6, seed=1, center=0., jitter=.07, p0=.55,
                 *, site='input', credit='native'):
        assert site in SITES
        assert credit in CREDITS and (credit == 'native' or mode == 'learned')
        super().__init__(base, mode, feature_dim, seed, center, jitter, p0)
        self.site = site
        self.credit = credit

    def objective(self, pred, target, valid, cut=.95):
        """Expected credit optimizes the mean risk of a single draw from the prior.

        Expected-post keeps that value and gate gradient, and replaces Q/K
        credit with the detached posterior from the probability mixture.
        All reductions use the number of valid positions.
        """
        if self.credit == 'native':
            return v06.objective(pred, target, valid, self.mode, cut)

        log_y = v06._answer_log_probs(pred['logits'], target)
        log_gate = pred['log_gate']
        probability = log_gate.exp()
        posterior = (log_gate.detach() + log_y.detach()).softmax(-1)
        nll = -(probability * log_y).sum(-1)
        admitted = valid.sum()
        loss = nll.masked_fill(~valid, 0).sum() / admitted
        if self.credit == 'expected_post':
            gate_risk = -(probability * log_y.detach()).sum(-1)
            qk_risk = -(posterior * log_y).sum(-1)
            surrogate = (gate_risk + qk_risk).masked_fill(~valid, 0).sum() / admitted
            loss = loss.detach() + (surrogate - surrogate.detach())
        return loss, dict(nll=nll.detach(), prior=probability.detach(), resp=posterior,
                          log_y=log_y.detach(), admitted=admitted, has_admitted=admitted > 0)

    def _query(self, fine, global_, gain=None):
        if self.site == 'input' or gain is None:
            return super()._query(fine, global_, gain)
        return super()._query(fine, global_) * gain

    def _key(self, global_, gain=None):
        if self.site == 'input' or gain is None:
            return super()._key(global_, gain)
        return super()._key(global_) * gain

    def _predict(self, ctx, features):
        if self.site == 'input' or self.mode != 'fused':
            return super()._predict(ctx, features)
        log_gate = self._log_gate(ctx, features)
        # Blend deviations from identity so unit gains stay exactly one.
        q_gain, k_gain = (1 + log_gate.exp() @ (self._gains() - 1)).chunk(2, dim=-1)
        logits = self._read(ctx.F, ctx.G, ctx.skip, self._value(ctx), q_gain, k_gain)
        return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)

    def _top1(self, ctx, features):
        """Read one query per position and finish once in document order.

        With projected gains, the mixed-route path projects K once over B*T
        tokens. It saves (R-1)*B*T*D**2 K-projection MACs relative to V06,
        while still scaling and rotating R key banks of B*T*D elements.
        Each selected query uses its branch for every visible key.
        """
        if self.site == 'input':
            return super()._top1(ctx, features)

        route = v06._route_indices(self._log_gate(ctx, features))
        value = self._value(ctx)
        if not route.any():
            return self._read(ctx.F, ctx.G, ctx.skip, value)

        batch, length, width = ctx.G.shape
        q_gain, k_gain = self._gains().chunk(2, dim=-1)
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G, q_gain[route])))
        key = self._key(ctx.G)
        key_banks = key.unsqueeze(0) * k_gain[:, None, None, :]
        keys = self._rotary(self._heads(key_banks.reshape(v06.ROUTES * batch, length, width)))
        keys = keys.unflatten(0, (v06.ROUTES, batch))
        positions = torch.arange(length, device=q.device)
        attended = torch.empty_like(q)
        for doc in range(batch):
            for branch in range(v06.ROUTES):
                rows = (route[doc] == branch).nonzero(as_tuple=True)[0]
                if rows.numel():
                    read = F.scaled_dot_product_attention(q[doc:doc + 1].index_select(2, rows),
                                                         keys[branch, doc:doc + 1], value[doc:doc + 1],
                                                         attn_mask=positions <= rows[:, None])
                    attended[doc].index_copy_(1, rows, read[0])
        return self._finish(ctx.skip, attended)


@torch.no_grad()
def features(model, ctx, basis, encoders, view):
    """Return raw causal features in the requested view order with qualified names.

    A prediction view requires an additional public last-layer read through
    the vocabulary head, using the cached context and unit Q/K gains.
    """
    requested = tuple(view.split('+'))
    with _disable_autocast(ctx.tokens.device):
        public = None
        if 'prediction' in requested:
            public = model._read(ctx.F, ctx.G, ctx.skip, model._value(ctx))
        blocks = causal_views(model, ctx, basis, encoders, public_logits=public, requested=requested)
        values = [blocks[name][0] for name in requested]
        names = tuple(f'{name}/{channel}' for name in requested for channel in blocks[name][1])
        return torch.cat(values, dim=-1) if len(values) > 1 else values[0], names
