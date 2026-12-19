"""Causal additive attention bias from completed coarse blocks."""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

__all__ = ["prior"]

_MODES = frozenset({"causal", "previous", "past_query", "same", "opposite"})
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _disable_autocast(device: torch.device):
    if device.type in _AUTOCAST_DEVICE_TYPES:
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def prior(
    q: torch.Tensor,
    k: torch.Tensor,
    T: int,
    stride: int,
    *,
    gain: float = 1.0,
    mode: str = "causal",
) -> torch.Tensor:
    """Return [B, H, T, T] additive causal mask guided by completed coarse blocks."""
    if isinstance(T, bool) or not isinstance(T, int) or T < 1:
        raise ValueError(f"T must be a positive int, got {T!r}")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive int, got {stride!r}")
    if (
        isinstance(gain, bool)
        or not isinstance(gain, (int, float))
        or not math.isfinite(float(gain))
    ):
        raise ValueError(f"gain must be a finite real number, got {gain!r}")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")

    if not (q.is_floating_point() and k.is_floating_point()):
        raise TypeError(
            f"q and k must be floating-point tensors, got {q.dtype} and {k.dtype}"
        )
    if q.ndim != 4 or k.ndim != 4 or q.shape != k.shape:
        raise ValueError(
            f"q and k must be matching 4D [B, H, J, D] tensors, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    if q.device != k.device:
        raise ValueError(f"q device ({q.device}) must match k device ({k.device})")
    if q.dtype != k.dtype:
        raise ValueError(f"q dtype ({q.dtype}) must match k dtype ({k.dtype})")

    B, H, J, D = q.shape
    expected_J = (T + stride - 1) // stride
    if B < 1 or H < 1 or D < 1 or J != expected_J:
        raise ValueError(
            f"Expected positive B, H, D and J=ceil(T/stride)={expected_J}, got shape {tuple(q.shape)}"
        )

    out_dtype = q.dtype
    scale_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    device = q.device

    # Single J x J matmul inside caller autocast, then scale in float32 (or float64)
    scores = torch.matmul(q, k.transpose(-1, -2))
    if mode == "same":
        scale = 0.0
    elif mode == "opposite":
        scale = -float(gain) / math.sqrt(D)
    else:
        scale = float(gain) / math.sqrt(D)

    with _disable_autocast(device):
        scores = scores.to(dtype=scale_dtype) * scale

    # Pad a leading dummy zero row & column at index 0 so inactive/uncompleted slots never index scores
    scores_pad = F.pad(scores, (1, 0, 1, 0))  # [B, H, J+1, J+1]
    P = J + 1

    idx_t = torch.arange(T, device=device)
    u = (idx_t + 1) // stride - 1  # [-1 .. J-1], last completed block for query i
    v = idx_t // stride  # [0 .. J-1], block containing candidate token j

    block_ok = v[None, :] <= u[:, None]  # [T, T], implies u >= 0 and j <= i
    if mode == "previous":
        active = block_ok & (v[None, :] > 0)
        r_raw = u + 1
        c_raw = v
    elif mode == "past_query":
        active = block_ok & (u[:, None] > 0)
        r_raw = u
        c_raw = v + 1
    else:
        active = block_ok
        r_raw = u + 1
        c_raw = v + 1

    r2d = torch.where(active, r_raw[:, None], 0)
    c2d = torch.where(active, c_raw[None, :], 0)
    flat_idx = (r2d * P + c2d).reshape(-1)

    out = (
        scores_pad.reshape(B, H, P * P)
        .index_select(-1, flat_idx)
        .reshape(B, H, T, T)
        .to(dtype=out_dtype)
    )
    future_mask = idx_t[:, None] < idx_t[None, :]
    return out.masked_fill(future_mask, float("-inf"))
