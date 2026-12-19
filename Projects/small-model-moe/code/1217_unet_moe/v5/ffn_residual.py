"""Deployable final-FFN gains and routing corrections for native Top-2."""
import torch
from torch import nn
from torch.nn import functional as F

import v06
from ffn_credit import FFNCredit, LEFT, RIGHT, PAIRS, pair_contents


ADJUSTMENTS = ('fixed', 'native', 'prefix', 'lag')
FEATURE_ADJUSTMENTS = ('prefix', 'lag')
GAINS = ('none', 'shared', 'private')
CREDITS = ('native', 'likelihood', 'posterior', 'swapped', 'winner')
FEATURE_VIEW = 'prefix+scores'


def group_names(adjust, gains):
    names = () if adjust == 'fixed' else ('gate',)
    return names if gains == 'none' else (*names, 'gain')


@torch.no_grad()
def teacher_weights(pair_scores, costs, credit):
    if credit == 'winner':
        return F.one_hot(costs.argmin(-1), len(PAIRS)).to(costs.dtype)
    evidence = pair_scores - costs if credit == 'posterior' else -costs
    weights = evidence.softmax(-1)
    return weights.roll(1, dims=-1) if credit == 'swapped' else weights


class FFNResidual(FFNCredit):
    """Adapt the native router or post-w2 expert values on a frozen backbone."""

    def __init__(self, base, feature_dim, *, adjust, gains, credit, seed=1):
        super().__init__(base, 'native', seed=seed)
        self.adjust, self.gains, self.credit = adjust, gains, credit
        self.feature_dim = feature_dim
        router = self.model.layers[-1].router.weight
        router.requires_grad_(adjust == 'native')
        if adjust in FEATURE_ADJUSTMENTS:
            self.correction = nn.Parameter(router.new_zeros(self.model.experts, feature_dim))
        if gains != 'none':
            shape = (self.model.experts, self.model.dim) if gains == 'private' else (self.model.dim,)
            self.output_gain = nn.Parameter(router.new_zeros(shape))

    def optimizer_groups(self):
        groups = []
        for name in group_names(self.adjust, self.gains):
            if name == 'gain':
                parameter = self.output_gain
            elif self.adjust == 'native':
                parameter = self.model.layers[-1].router.weight
            else:
                parameter = self.correction
            groups.append(dict(name=name, params=[parameter]))
        return groups

    def _predict(self, ctx, features):
        model = self.model
        layer = model.layers[-1]
        q = self._rotary(self._heads(self._query(ctx.F, ctx.G)))
        k = self._rotary(self._heads(self._key(ctx.G)))
        attended = F.scaled_dot_product_attention(q, k, self._value(ctx), is_causal=True)
        h = ctx.skip + layer.attn.o_proj(attended.transpose(1, 2).reshape_as(ctx.skip))
        x = layer.norm2(h)
        scores = layer.router(x)
        if self.adjust in FEATURE_ADJUSTMENTS:
            if self.adjust == 'lag':
                features = torch.cat((torch.zeros_like(features[:, :1]), features[:, :-1]), dim=1)
            scores = scores + F.linear(features, self.correction)
        chosen = scores.topk(model.topk, dim=-1, sorted=False).indices
        weights = torch.zeros_like(scores).scatter(-1, chosen, scores.gather(-1, chosen).softmax(-1))
        expanded = x.reshape(-1, model.dim).unsqueeze(0).expand(model.experts, -1, -1)
        hidden = F.gelu(torch.bmm(expanded, layer.expert_w1))
        values = torch.bmm(hidden, layer.expert_w2).transpose(0, 1)
        values = values.reshape(*x.shape[:-1], model.experts, model.dim)
        if self.gains != 'none':
            values = values * (1 + self.output_gain)
        state = h + (values * weights.unsqueeze(-1)).sum(-2)
        pred = dict(logits=model.lm_head(model.final_norm(state)).unsqueeze(-2), log_gate=None,
                    scores=scores, chosen=chosen)
        if self.credit != 'native' and self.training and torch.is_grad_enabled():
            pred.update(pair_contents=pair_contents(scores, values), residual=h.detach())
        return pred

    def objective(self, pred, target, valid, cut=.95):
        loss, stats = v06.objective(pred, target, valid, 'shared', cut)
        if self.credit == 'native' or not self.training or not torch.is_grad_enabled():
            return loss, stats
        costs = self._pair_losses(pred['residual'], pred['pair_contents'], target)
        scores = pred['scores']
        pair_scores = scores[..., LEFT] + scores[..., RIGHT]
        teacher = teacher_weights(pair_scores.detach(), costs, self.credit)
        ce = -(teacher * pair_scores.log_softmax(-1)).sum(-1)
        proxy = ce.masked_fill(~valid, 0).sum() / stats['admitted']
        return loss.detach() + (proxy - proxy.detach()), stats
