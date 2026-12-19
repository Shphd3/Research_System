"""Route and mix two experts using the actual change in the attention read."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, merge_heads, prior_gate_features


@torch.no_grad()
def evidence_direction(native, corrected, output_weight):
    with _disable_autocast(native.device):
        delta = merge_heads(corrected.float() - native.float())
        projected = F.linear(delta, output_weight.float())
        return F.normalize(projected, dim=-1, eps=1e-6)


def evidence_scores(native, x, gate, direction, mass, rule):
    with _disable_autocast(x.device):
        features = (prior_gate_features(x) if rule == 'ev_hidden' else
                    math.sqrt(x.shape[-1]) * direction.detach().float())
        shift = F.linear(features, gate.weight.float(), gate.bias.float()).tanh()
        return native + mass.detach().float().unsqueeze(-1) * shift


def evidence_weights(native, corrected, routes):
    """Return native reference probabilities p and response probabilities q in selected order."""
    return native.gather(-1, routes).softmax(-1), corrected.gather(-1, routes).softmax(-1)


def evidence_mixture(values, p, q, direction, rule):
    native = (values * p.to(values.dtype).unsqueeze(-1)).sum(dim=-2)
    with _disable_autocast(values.device):
        delta = (q - p).float().unsqueeze(-1)
        expert = values.float()
        if rule == 'ev_scalar':
            correction = (delta * expert).sum(dim=-2)
        else:
            axis = direction.detach().float()
            if rule == 'ev_rotate':
                axis = axis.roll(1, dims=-1)
            projection = (expert * axis.unsqueeze(-2)).sum(dim=-1, keepdim=True)
            correction = axis * (delta * projection).sum(dim=-2)
    return native + correction.to(native.dtype)
