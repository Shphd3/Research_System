"""Compensate a native causal read with a group-restricted key correction."""
import torch
from torch.nn import functional as F


NESTED_MODES = ('free', 'within', 'between')
_GROUPS = 4


def _conditional(scores, mask, present):
    # Keep empty rows finite through softmax, then mask their outputs and gradients.
    masked = torch.where(present, scores.masked_fill(~mask, -torch.inf), 0.)
    return masked.softmax(dim=-1).masked_fill(~mask, 0.)


def delta_weights(q, k0, k1, groups, mode):
    """Return the causal probability correction in FP32, or FP64 for FP64 inputs."""
    assert mode in NESTED_MODES
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=q.device.type, enabled=False):
        query = q.to(dtype)
        scale = q.shape[-1] ** -.5
        positions = torch.arange(q.shape[-2], device=q.device)
        causal = positions[:, None] >= positions[None, :]
        scores0 = (query @ k0.to(dtype).transpose(-1, -2)) * scale
        scores1 = (query @ k1.to(dtype).transpose(-1, -2)) * scale
        p0 = scores0.masked_fill(~causal, -torch.inf).softmax(dim=-1)
        if mode == 'free':
            p1 = scores1.masked_fill(~causal, -torch.inf).softmax(dim=-1)
            return p1 - p0

        members = F.one_hot(groups.detach(), num_classes=_GROUPS)[:, None]
        membership = members.to(dtype)
        if mode == 'between':
            p1 = scores1.masked_fill(~causal, -torch.inf).softmax(dim=-1)
            masses = (p1 - p0) @ membership
        else:
            masses = p0 @ membership
        delta = torch.zeros_like(p0)
        for group in range(_GROUPS):
            mask = causal & members[..., group].unsqueeze(-2).bool()
            present = mask.any(dim=-1, keepdim=True)
            base = _conditional(scores0, mask, present)
            if mode == 'within':
                private = _conditional(scores1, mask, present)
                correction = private - base
            else:
                correction = base
            delta = delta + masses[..., group:group + 1] * correction
        return delta


def nested_read(q, k0, k1, v, groups, mode):
    """Preserve the native read and add only the selected change in attention."""
    base = F.scaled_dot_product_attention(q, k0, v, is_causal=True)
    with torch.autocast(device_type=q.device.type, enabled=False):
        delta = delta_weights(q, k0, k1, groups, mode)
        correction = delta @ v.to(delta.dtype)
    return base + correction.to(base.dtype)
