"""Conditional expert hidden activation separating context and readback evidence."""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["MODES", "conditional_hidden"]

MODES = ("native", "self", "split", "condition")


def _autocast_active(device: torch.device) -> bool:
    if device.type == "cpu":
        return torch.is_autocast_cpu_enabled()
    if device.type == "cuda":
        return torch.is_autocast_enabled()
    return False


def _check_float_3d(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if not t.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got {t.dtype}")
    if t.ndim != 3:
        raise ValueError(f"{name} must be 3D, got shape {tuple(t.shape)}")


def conditional_hidden(
    x: torch.Tensor,
    context: torch.Tensor,
    evidence: torch.Tensor,
    w1: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    _check_float_3d(x, "x")
    _check_float_3d(context, "context")
    _check_float_3d(evidence, "evidence")
    _check_float_3d(w1, "w1")

    if context.shape != x.shape:
        raise ValueError(
            f"context shape {tuple(context.shape)} must match x shape {tuple(x.shape)}"
        )
    if evidence.shape != x.shape:
        raise ValueError(
            f"evidence shape {tuple(evidence.shape)} must match x shape {tuple(x.shape)}"
        )

    B, T, D = x.shape
    E, D_w, H = w1.shape
    if D_w != D:
        raise ValueError(f"w1 dim 1 ({D_w}) must match input dim D ({D})")
    if H <= 0 or H % 4 != 0:
        raise ValueError(f"w1 hidden dim H must be a positive multiple of 4, got {H}")

    if context.device != x.device or evidence.device != x.device or w1.device != x.device:
        raise ValueError(
            "x, context, evidence, and w1 must be on the same device, got "
            f"{x.device}, {context.device}, {evidence.device}, {w1.device}"
        )

    if not _autocast_active(x.device):
        if context.dtype != x.dtype or evidence.dtype != x.dtype or w1.dtype != x.dtype:
            raise ValueError(
                "x, context, evidence, and w1 must have the same dtype outside autocast, got "
                f"{x.dtype}, {context.dtype}, {evidence.dtype}, {w1.dtype}"
            )

    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    n_tokens = B * T
    x_exp = x.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)

    if mode == "native":
        return F.gelu(torch.bmm(x_exp, w1))

    half = H // 2
    quarter = H // 4

    if mode == "self":
        proj = torch.bmm(x_exp, w1)
        z, u, v = proj.split((half, quarter, quarter), dim=-1)
    else:
        c_exp = context.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
        e_exp = evidence.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
        w1_z, w1_u, w1_v = w1.split((half, quarter, quarter), dim=-1)
        z = torch.bmm(x_exp, w1_z)
        u = torch.bmm(c_exp, w1_u)
        v = torch.bmm(e_exp, w1_v)

    if mode == "split":
        return torch.cat((F.gelu(z), F.gelu(u), F.gelu(v)), dim=-1)

    return torch.cat(
        (F.gelu(z), F.gelu(u), F.gelu(v) * (2.0 * torch.sigmoid(u))),
        dim=-1,
    )
