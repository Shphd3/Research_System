"""Mixed-resolution per-head causal attention for partial-head U-Net downsampling."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from per_layer import _apply_rotary

__all__ = ["scale_read", "POOLS"]

POOLS = ("mean", "last")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def scale_read(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    count: int,
    step: int = 4,
    pool: str = "mean",
) -> torch.Tensor:
    """Apply causal attention with the last `count` heads downsampled by `step`."""
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        raise ValueError("q, k, v must be torch.Tensor")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D [B, H, T, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"q, k, v must have identical shapes, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
        raise ValueError("q, k, v must be floating-point tensors")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"q, k, v dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"q, k, v devices must match, got {q.device}, {k.device}, {v.device}")

    B, H, T, D = q.shape
    if B < 1 or H < 1 or T < 1 or D < 1:
        raise ValueError(f"q, k, v dimensions must be >= 1, got {tuple(q.shape)}")
    if not _is_int(count) or not (0 <= count <= H):
        raise ValueError(f"count must be an int in [0, {H}], got {count!r}")
    if not _is_int(step) or step < 1:
        raise ValueError(f"step must be a positive int, got {step!r}")
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}, got {pool!r}")

    if (cos is None) != (sin is None):
        raise ValueError("cos and sin must either both be Tensor or both be None")
    if cos is not None:
        if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
            raise ValueError("cos and sin must be torch.Tensor when provided")
        if D % 2 != 0:
            raise ValueError(f"rotary requires even head_dim D, got {D}")
        if cos.ndim != 2 or sin.ndim != 2 or cos.shape != (T, D // 2) or sin.shape != (T, D // 2):
            raise ValueError(
                f"cos and sin must have shape {(T, D // 2)}, got {tuple(cos.shape)} and {tuple(sin.shape)}"
            )
        if not (cos.is_floating_point() and sin.is_floating_point()):
            raise ValueError("cos and sin must be floating-point tensors")
        if cos.dtype != sin.dtype:
            raise ValueError(f"cos and sin dtypes must match, got {cos.dtype} and {sin.dtype}")
        if cos.device != q.device or sin.device != q.device:
            raise ValueError(f"cos and sin must be on device {q.device}, got {cos.device} and {sin.device}")

    if count == 0 or step == 1:
        if cos is not None:
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    fine_heads = H - count
    y_fine: Optional[torch.Tensor] = None
    if fine_heads > 0:
        qf = q[:, :fine_heads]
        kf = k[:, :fine_heads]
        vf = v[:, :fine_heads]
        if cos is not None:
            qf = _apply_rotary(qf, cos, sin)
            kf = _apply_rotary(kf, cos, sin)
        y_fine = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True)
        qc = q[:, fine_heads:]
        kc = k[:, fine_heads:]
        vc = v[:, fine_heads:]
    else:
        qc, kc, vc = q, k, v

    n_blocks = T // step
    if n_blocks == 0:
        y_coarse = (qc + kc + vc) * 0.0
        if y_fine is not None:
            y_coarse = y_coarse.to(dtype=y_fine.dtype)
    else:
        usable = n_blocks * step
        if pool == "mean":
            qd = qc[:, :, :usable, :].reshape(B, count, n_blocks, step, D).mean(dim=3).to(dtype=qc.dtype)
            kd = kc[:, :, :usable, :].reshape(B, count, n_blocks, step, D).mean(dim=3).to(dtype=kc.dtype)
            vd = vc[:, :, :usable, :].reshape(B, count, n_blocks, step, D).mean(dim=3).to(dtype=vc.dtype)
        else:  # pool == "last"
            qd = qc[:, :, step - 1 : usable : step, :]
            kd = kc[:, :, step - 1 : usable : step, :]
            vd = vc[:, :, step - 1 : usable : step, :]

        if cos is not None:
            cos_d = cos[step - 1 : usable : step]
            sin_d = sin[step - 1 : usable : step]
            qd = _apply_rotary(qd, cos_d, sin_d)
            kd = _apply_rotary(kd, cos_d, sin_d)

        yd = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True)
        zeros = torch.zeros((B, count, step - 1, D), dtype=yd.dtype, device=yd.device)
        y_coarse = torch.cat((zeros, yd.repeat_interleave(step, dim=2)), dim=2)[:, :, :T, :]

    if y_fine is None:
        return y_coarse
    return torch.cat((y_fine, y_coarse), dim=1)
