"""Causal attention reading revised (mature) values only once j + lag <= i."""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

__all__ = ["delayed"]

_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _disable_autocast(device: torch.device):
    if device.type in _AUTOCAST_DEVICE_TYPES:
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def delayed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mature: torch.Tensor,
    lag: int = 1,
) -> torch.Tensor:
    """Causal attention using mature[j] when j + lag <= i and raw v[j] for i - lag < j <= i."""
    if isinstance(lag, bool) or not isinstance(lag, int) or lag not in (0, 1, 2):
        raise ValueError(f"lag must be 0, 1, or 2, got {lag!r}")

    if not (
        q.is_floating_point()
        and k.is_floating_point()
        and v.is_floating_point()
        and mature.is_floating_point()
    ):
        raise TypeError("q, k, v, mature must all be floating-point tensors")

    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError(
            f"q and k must be matching 4D [B, H, T, D] tensors, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    B, H, T, D = q.shape
    if B < 1 or H < 1 or T < 1 or D < 1:
        raise ValueError(f"q/k dimensions must be positive, got {tuple(q.shape)}")
    if v.ndim != 4 or mature.shape != v.shape or v.shape[:3] != (B, H, T) or v.shape[3] < 1:
        raise ValueError(
            f"v and mature must match [B, H, T, Dv] with B={B}, H={H}, T={T}, Dv>=1, "
            f"got {tuple(v.shape)} and {tuple(mature.shape)}"
        )

    device = q.device
    out_dtype = q.dtype
    if k.device != device or v.device != device or mature.device != device:
        raise ValueError("q, k, v, mature must be on the same device")
    if k.dtype != out_dtype or v.dtype != out_dtype or mature.dtype != out_dtype:
        raise ValueError("q, k, v, mature must have the same dtype")

    # Single QK matmul inside caller autocast
    scores = torch.matmul(q, k.transpose(-1, -2))

    # Scale, causal mask, and softmax in float32 (or float64 for double inputs)
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    with _disable_autocast(device):
        scores_f = scores.to(dtype=work_dtype) * (1.0 / math.sqrt(float(D)))
        future = torch.triu(
            torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1
        )
        probs = F.softmax(scores_f.masked_fill(future, float("-inf")), dim=-1)

    p_mat = probs.to(dtype=out_dtype)

    # Single mature-V matmul strictly on j <= i - lag (zero weight for j > i - lag)
    p_mature = torch.tril(p_mat, diagonal=-lag)
    out = torch.matmul(p_mature, mature)

    # At most two diagonals for raw v on i - lag < j <= i
    if lag >= 1:
        d0 = torch.diagonal(p_mat, offset=0, dim1=-2, dim2=-1)
        out = out + d0.unsqueeze(-1) * v
    if lag == 2 and T > 1:
        d1 = torch.diagonal(p_mat, offset=-1, dim1=-2, dim2=-1)
        out = out + F.pad(d1.unsqueeze(-1) * v[..., :-1, :], (0, 0, 1, 0))

    return out.to(dtype=out_dtype)
