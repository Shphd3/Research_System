"""Separated name-driven expert selection and content-weighted prediction transform."""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F

__all__ = ["MODES", "combine"]

MODES = ("name", "joint", "st", "st_joint")
_SQRT2 = math.sqrt(2.0)


def combine(
    x: torch.Tensor,
    z: torch.Tensor,
    bank: Any,
    mode: str,
    content=None,
) -> Dict[str, torch.Tensor]:
    """Select 1 expert per 4-expert group from name z, mix with content x, and apply experts."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if x.ndim != 2 or z.ndim != 2 or x.shape != z.shape:
        raise ValueError(f"x and z must share 2D shape [B, D], got {tuple(x.shape)} and {tuple(z.shape)}")
    B, D = x.shape
    if B < 1 or D < 1:
        raise ValueError(f"x and z dimensions must be >= 1, got {tuple(x.shape)}")
    if bank.w1.ndim != 3 or bank.w1.shape[0] != 8 or bank.w1.shape[1] != D:
        raise ValueError(f"bank.w1 must have shape (8, {D}, H), got {tuple(bank.w1.shape)}")
    H = bank.w1.shape[2]
    if bank.w2.shape != (8, H, D):
        raise ValueError(f"bank.w2 must have shape (8, {H}, {D}), got {tuple(bank.w2.shape)}")
    if bank.router.weight.shape != (8, D):
        raise ValueError(f"bank.router.weight must have shape (8, {D}), got {tuple(bank.router.weight.shape)}")
    if bank.refine.weight.shape != (4, D):
        raise ValueError(f"bank.refine.weight must have shape (4, {D}), got {tuple(bank.refine.weight.shape)}")

    scores = bank.router(z)  # [B, 8]
    name_logits = scores.reshape(B, 2, 4)
    max_logits, local_idx = name_logits.max(dim=-1)  # [B, 2], [B, 2]
    selected_idx = torch.stack((local_idx[:, 0], local_idx[:, 1] + 4), dim=-1)  # [B, 2]

    ref = bank.refine(x).reshape(B, 2, 2)
    content_logits = ref[:, :, 0] - ref[:, :, 1]  # [B, 2]
    mix_logits = max_logits + content_logits  # [B, 2]

    work_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        mix_weights = F.softmax(mix_logits.to(dtype=work_dtype), dim=-1).to(dtype=scores.dtype)
        with torch.no_grad():
            counts = torch.zeros((B, 8), dtype=work_dtype, device=scores.device)
            counts.scatter_(1, selected_idx, 1.0)
            loads = counts.sum(dim=0) / float(2 * B)
        probs_first = F.softmax(scores[:, :4].to(dtype=work_dtype), dim=-1)
        probs_second = F.softmax(scores[:, 4:].to(dtype=work_dtype), dim=-1)
        aux_first = 4.0 * torch.dot(2.0 * loads[:4], probs_first.mean(dim=0))
        aux_second = 4.0 * torch.dot(2.0 * loads[4:], probs_second.mean(dim=0))
        aux = 0.5 * (aux_first + aux_second)

    weights = torch.zeros_like(scores).scatter(1, selected_idx, mix_weights)

    exp_in = (x + z) / _SQRT2 if mode in ("joint", "st_joint") else x
    if content is not None:
        exp_in = content
    h_exp = F.gelu(torch.bmm(exp_in.unsqueeze(0).expand(8, B, D), bank.w1))
    y_all = torch.bmm(h_exp, bank.w2).transpose(0, 1)  # [B, 8, D]

    delta = (weights.to(dtype=y_all.dtype).unsqueeze(-1) * y_all).sum(dim=1)

    if mode in ("st", "st_joint") and bank.training and torch.is_grad_enabled():
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            soft = F.softmax(name_logits.to(dtype=work_dtype), dim=-1).to(dtype=y_all.dtype)
        soft_diff = soft - soft.detach()
        group_w_det = mix_weights.detach().to(dtype=y_all.dtype)
        y_grouped_det = y_all.detach().reshape(B, 2, 4, D)
        surrogate = (
            soft_diff.unsqueeze(-1)
            * group_w_det.unsqueeze(-1).unsqueeze(-1)
            * y_grouped_det
        ).sum(dim=(1, 2))
        delta = delta + surrogate

    return {
        "delta": delta,
        "weights": weights,
        "aux": aux,
        "loads": loads,
        "scores": scores,
    }
