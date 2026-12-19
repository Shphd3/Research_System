"""Dispatch paired halves of pretrained FFN experts."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, primary_expert, prior_gate_features


def dispatch_pairs(layer, x, routes, inner):
    """Use one full-width FFN per slot with the selected halves in native order."""
    experts = layer.experts
    pairs = (routes[..., 0, :] * experts + routes[..., 1, :]).flatten()
    order = pairs.argsort(stable=True)
    counts = pairs.bincount(minlength=experts * experts).tolist()
    rows = order // routes.shape[-1]
    inputs = x.flatten(0, 1).index_select(0, rows)
    scales = inner.transpose(-2, -1).reshape(-1, 2).index_select(0, order)
    half = layer.expert_w1.shape[-1] // 2
    outputs = []
    for pair, (group, scale) in enumerate(zip(inputs.split(counts), scales.split(counts), strict=True)):
        if not counts[pair]:
            continue
        left, right = divmod(pair, experts)
        if left == right:
            w1, w2 = layer.expert_w1[left], layer.expert_w2[left]
        else:
            w1 = torch.cat((layer.expert_w1[left, :, :half], layer.expert_w1[right, :, half:]), dim=-1)
            w2 = torch.cat((layer.expert_w2[left, :half], layer.expert_w2[right, half:]), dim=0)
        hidden = F.gelu(group @ w1)
        hidden = hidden.unflatten(-1, (2, half)) * scale.to(hidden.dtype).unsqueeze(-1)
        outputs.append(hidden.flatten(-2) @ w2)
    values = torch.cat(outputs, dim=0).index_select(0, order.argsort())
    return values.reshape(*x.shape[:-1], routes.shape[-1], layer.dim)


def part_ffn(layer, x, gate, rule):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with _disable_autocast(x.device):
        native = F.linear(x.to(dtype), layer.router.weight.to(dtype))
        left, right = prior_gate_features(x).chunk(2, dim=-1)
        if rule == 'part_cross':
            left, right = (left + right) / math.sqrt(2.), (left - right) / math.sqrt(2.)
        left_w, right_w = gate.weight.float().chunk(2, dim=-1)
        bias = gate.bias.float()
        delta = .5 * torch.stack((F.linear(left, left_w, bias), F.linear(right, right_w, bias)), dim=-2).tanh()
        if rule == 'part_tied':
            delta = delta.mean(-2, keepdim=True).expand_as(delta)
        scores = native.unsqueeze(-2) + delta
        if rule == 'part_weight':
            top, primary = primary_expert(native)
            top = top.unsqueeze(-2).expand_as(scores[..., :2])
            primary = primary.unsqueeze(-2).expand_as(scores[..., :1])
        else:
            top, primary = primary_expert(scores)
        partner = top.gather(-1, top[..., :1].eq(primary).long())
        routes = torch.cat((primary, partner), dim=-1)
        selected = scores.gather(-1, routes).contiguous()
        weights = selected.softmax(-1)
        log_weights = selected.log_softmax(-1)
        inner = (log_weights - log_weights.amax(dim=-2, keepdim=True).detach()).exp()
        outer = weights.amax(dim=-2).detach()
        counts = F.one_hot(routes, num_classes=layer.experts).sum(dim=(0, 1, 3))
        loads = counts.to(dtype).mean(0) / (2 * x.shape[0] * x.shape[1])
        aux = float(layer.experts) * (loads * native.softmax(-1).mean((0, 1))).sum()
    values = dispatch_pairs(layer, x, routes, inner)
    output = (values * outer.to(values.dtype).unsqueeze(-1)).sum(-2)
    return output, aux, loads, routes, weights, counts.tolist()
