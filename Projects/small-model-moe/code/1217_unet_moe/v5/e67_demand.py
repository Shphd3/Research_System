"""Scale one causal history read with a prefix-only demand gate."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, prior_gate_features
from e53_match import recalled_values


class DemandPatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, delta, logit, full, roll):
        p = logit.sigmoid()
        scale = torch.ones_like(p) if full else p
        ctx.save_for_backward(delta, p, scale)
        ctx.roll = roll
        return scale[:, None, :, None] * delta

    @staticmethod
    def backward(ctx, grad):
        delta, p, scale = ctx.saved_tensors
        # The teacher is a stopped local slope from the factual backward.
        u = -(grad.detach() * delta.detach()).sum(dim=(1, 3))
        if ctx.roll:
            u = u.roll(1, dims=0)
        dlogit = .5 * u.abs() * (p - (u > 0).to(p.dtype))
        return scale[:, None, :, None] * grad, dlogit, None, None


@torch.no_grad()
def demand_features(normalized, attention, recalled, probabilities, mass, cue):
    cosine = F.cosine_similarity(attention, recalled, dim=-1, eps=1e-6).mean(dim=1)
    scalars = torch.stack((mass, cue, probabilities.square().sum(-1), cosine), dim=-1)
    return torch.cat((prior_gate_features(normalized), math.sqrt(normalized.shape[-1]) * scalars), dim=-1)


def demand_read(attention, values, normalized, gate, rule, match, *, training):
    probabilities, mass, cue = match
    with _disable_autocast(attention.device):
        read = attention.float()
        recalled = recalled_values(attention, values, probabilities, successor=True)
        features = prior_gate_features(normalized)
        width_scale = math.sqrt(normalized.shape[-1])
        weight = gate.weight.float()
        head_logit = F.linear(features, weight[:, :-1].contiguous(), gate.bias.float())
        head_logit = head_logit + (cue.unsqueeze(-1) * width_scale) * weight[:, -1]
        head_gain = (.5 * head_logit.tanh()).transpose(1, 2).unsqueeze(-1)
        delta = head_gain * (recalled - mass[:, None, :, None] * read)
        if rule == 'need_bias':
            inputs = features.new_zeros((*features.shape[:-1], features.shape[-1] + 4))
        else:
            inputs = demand_features(normalized, read, recalled, probabilities, mass, cue)
        logit = F.linear(inputs, gate.demand.weight.float(), gate.demand.bias.float()).squeeze(-1)
        if rule == 'need_fixed':
            correction = (.5 + 0. * logit)[:, None, :, None] * delta
        elif training and rule != 'need_ce':
            correction = DemandPatch.apply(delta, logit, rule == 'need_post', rule == 'need_roll')
        else:
            correction = logit.sigmoid()[:, None, :, None] * delta
        return (read + correction).to(attention.dtype)
