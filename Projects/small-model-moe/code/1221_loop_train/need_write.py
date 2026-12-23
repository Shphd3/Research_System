"""Backward-only credit for the final sparse FFN write."""

import math

import torch


NEED_MODES = ('need_prev', 'need_here', 'need_shift', 'need_flip', 'need_error', 'need_gate', 'need_expert')


@torch.no_grad()
def need_multiplier(gradient, reference, batch, length, mode):
    dtype = torch.float64 if gradient.dtype == torch.float64 else torch.float32
    width = gradient.shape[-1]
    g = gradient.reshape(batch, length, width)[:, :-1].to(dtype)
    if length == 1:
        return g.new_ones((batch, 1))
    norm = torch.linalg.vector_norm(g, dim=-1)
    if mode == 'need_error':
        rms = norm.square().mean().sqrt()
        score = (norm.clamp_min(1e-20) / rms.clamp_min(1e-20)).log().tanh()
    else:
        s = reference.reshape(batch, length, width)[:, :-1].to(dtype)
        denom = (norm * torch.linalg.vector_norm(s, dim=-1)).clamp_min(1e-20)
        score = (math.sqrt(width) * (g * s).sum(dim=-1) / denom).tanh()
    strength = -.25 if mode == 'need_flip' else .25
    scale = 1. + strength * (score - score.mean())
    if mode == 'need_shift':
        scale = scale.roll(batch // 2, dims=0)
    return torch.cat((scale, scale.new_ones((batch, 1))), dim=1).reshape(-1, 1)


def hook_need_write(out, logits, expert_input, gate_input, reference, batch, length, mode):
    # Only the common upstream edge sets scale. Every consumer below is a
    # descendant of that edge in backward, and no hook retains graph tensors.
    scale = None

    def aggregate(grad):
        nonlocal scale
        scale = need_multiplier(grad, reference, batch, length, mode)
        return grad if mode == 'need_gate' else multiply(grad)

    def multiply(grad):
        return (grad * scale).to(grad.dtype)

    def divide(grad):
        return (grad / scale).to(grad.dtype)

    out.register_hook(aggregate)
    if mode == 'need_gate':
        logits.register_hook(multiply)
        if gate_input.requires_grad:
            gate_input.register_hook(divide)
    else:
        if expert_input.requires_grad:
            expert_input.register_hook(divide)
        if mode == 'need_expert':
            logits.register_hook(divide)
