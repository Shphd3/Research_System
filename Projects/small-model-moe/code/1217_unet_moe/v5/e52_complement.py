"""Use one channel request for both partner scoring and its output increment."""
import torch
from torch.nn import functional as F

from e1_model import prior_gate_features, top_with_primary


FIXED_GATES = ('cmp_fixed', 'cmp_input_fixed')
INPUT_GATES = ('cmp_input', 'cmp_input_fixed')


def complement_routing(native, native_top, primary, x, router, first, gate, rule):
    if rule == 'cmp_static':
        u = torch.ones_like(x, dtype=torch.float32)
    else:
        u = prior_gate_features(x if rule in INPUT_GATES else first)
    weight, bias = gate.weight.float(), gate.bias.float()
    scores = native * (1. + 4. * bias) + 4. * F.linear(u * x.float(), router * weight)
    scores = scores.scatter(-1, primary, native.gather(-1, primary))
    top = native_top if rule in FIXED_GATES else top_with_primary(scores, primary)
    return scores, top, u


def complement_delta(second, partner, weights, u, gate, rule):
    request = 4. * (gate.weight.float()[partner] * u + gate.bias.float()[partner].unsqueeze(-1))
    delta = .25 * (4. * request).tanh() * second.float()
    if rule == 'cmp_atten':
        delta = delta * weights[..., 1:]
    return delta
