"""Training-only credit for the last native Top-2 FFN router in N10e."""
from itertools import combinations

import torch
from torch.nn import functional as F

import v06
from v07 import V07


CREDITS = ('native', 'exact', 'tangent', 'wrong', 'mean')
PAIRS = tuple(combinations(range(4), 2))
LEFT, RIGHT = map(list, zip(*PAIRS))


def pair_probabilities(scores):
    """Normalize z[e] + z[f] over the six unordered pairs."""
    return (scores[..., LEFT] + scores[..., RIGHT]).softmax(-1)


@torch.no_grad()
def pair_contents(scores, values):
    """Mix the two expert outputs with detached within-pair softmax weights."""
    weights = torch.stack((scores[..., LEFT], scores[..., RIGHT]), dim=-1).softmax(-1)
    return weights[..., :1] * values[..., LEFT, :] + weights[..., 1:] * values[..., RIGHT, :]


def tangent_credit(state, probabilities, contents):
    """Keep the native state value and differentiate its loss through the prior."""
    expected = (probabilities.unsqueeze(-1) * contents.detach()).sum(-2)
    return state + (expected - expected.detach())


class FFNCredit(V07):
    """Train the last layer's existing router weight with native Top-2 deployment."""

    def __init__(self, base, credit='native', *, seed=1):
        assert credit in CREDITS
        super().__init__(base, 'shared', feature_dim=0, seed=seed, site='projected')
        self.model.requires_grad_(False)
        self.model.layers[-1].router.weight.requires_grad_(True)
        self.mode = 'ffn'
        self.credit = credit

    def optimizer_groups(self):
        return [dict(name='gate', params=[self.model.layers[-1].router.weight])]

    def _predict(self, ctx, features):
        assert features is None
        model = self.model
        layer = model.layers[-1]
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G)))
        k = self._rotary(self._heads(self._key(ctx.G)))
        attended = F.scaled_dot_product_attention(q, k, self._value(ctx), is_causal=True)
        h = ctx.skip + layer.attn.o_proj(attended.transpose(1, 2).reshape_as(ctx.skip))
        x = layer.norm2(h)
        scores = layer.router(x)
        chosen = scores.topk(model.topk, dim=-1, sorted=False).indices
        weights = torch.zeros_like(scores).scatter(-1, chosen, scores.gather(-1, chosen).softmax(-1))
        expanded = x.reshape(-1, model.dim).unsqueeze(0).expand(model.experts, -1, -1)
        hidden = F.gelu(torch.bmm(expanded, layer.expert_w1))
        values = torch.bmm(hidden, layer.expert_w2).transpose(0, 1)
        values = values.reshape(*x.shape[:-1], model.experts, model.dim)
        state = h + (values * weights.unsqueeze(-1)).sum(-2)
        pred = dict(log_gate=None, scores=scores, chosen=chosen)
        if self.training and torch.is_grad_enabled():
            if self.credit == 'mean':
                state = tangent_credit(state, scores.softmax(-1), values)
            elif self.credit in ('exact', 'tangent', 'wrong'):
                probabilities = pair_probabilities(scores)
                # Counterfactual slot e receives expert (e + 1) % 4 for the control.
                counterfactual_values = values.roll(-1, dims=-2) if self.credit == 'wrong' else values
                contents = pair_contents(scores, counterfactual_values)
                if self.credit == 'exact':
                    pred.update(pair_probabilities=probabilities, pair_contents=contents, residual=h.detach())
                else:
                    state = tangent_credit(state, probabilities, contents)
        pred['logits'] = model.lm_head(model.final_norm(state)).unsqueeze(-2)
        return pred

    @torch.no_grad()
    def top1(self, context, features=None):
        """Return the full native Top-2 logits with one vocabulary projection."""
        return self.predict(context, features)['logits'].squeeze(-2)

    @torch.no_grad()
    def _pair_losses(self, residual, contents, target):
        """Read one pair through the frozen head at a time and retain answer CE only."""
        model = self.model
        losses = []
        for content in contents.unbind(-2):
            logits = model.lm_head(model.final_norm(residual + content))
            ce = -logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            losses.append(ce)
            del logits
        return torch.stack(losses, dim=-1)

    def objective(self, pred, target, valid, cut=.95):
        loss, stats = v06.objective(pred, target, valid, 'shared', cut)
        if torch.is_grad_enabled() and 'pair_probabilities' in pred:
            costs = self._pair_losses(pred['residual'], pred['pair_contents'], target)
            risk = (pred['pair_probabilities'] * costs).sum(-1)
            risk = risk.masked_fill(~valid, 0).sum() / stats['admitted']
            loss = loss + (risk - risk.detach())
        return loss, stats
