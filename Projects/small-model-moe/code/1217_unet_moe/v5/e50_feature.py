"""Score feature-conditioned experts and construct only the selected inputs."""
import torch
from torch.nn import functional as F

from e1_model import prior_gate_features


def feature_scores(native, router, residual, read, gate, rule):
    """Factor the score correction without forming an input for every expert."""
    v = prior_gate_features(read)
    if rule == 'feat_static':
        u = torch.ones_like(v)
    elif rule == 'feat_self':
        u = v
    else:
        u = prior_gate_features(residual)
    u, v = u.to(native.dtype), v.to(native.dtype)
    weight = 4. * gate.weight.to(native.dtype)
    bias = 4. * gate.bias.to(native.dtype)
    if rule == 'feat_shared':
        weight = weight.mean(0, keepdim=True).expand_as(weight)
        bias = bias.mean().expand_as(bias)
    scores = native + (F.linear(u * v, router * weight) + F.linear(v, router) * bias)
    return scores, (u, v, weight, bias)


def selected_feature_inputs(x, routes, feature):
    u, v, weight, bias = feature
    coefficients = weight[routes] * u.unsqueeze(-2) + bias[routes].unsqueeze(-1)
    return (x.to(u.dtype).unsqueeze(-2) + coefficients * v.unsqueeze(-2)).to(x.dtype)
