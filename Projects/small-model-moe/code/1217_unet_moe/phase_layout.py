"""Static per-head RoPE phase layout partitions without trig recomputation."""
from __future__ import annotations

from typing import Tuple

import torch

__all__ = ["partition", "MODES"]

MODES = ("fine", "context", "heads", "interleave", "all", "none", "checker", "edges")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def partition(
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand [span, head_dim//2] cos/sin tables into [heads, span, head_dim//2] per layout mode."""
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise ValueError("cos and sin must be torch.Tensor")
    if cos.ndim != 2 or sin.ndim != 2:
        raise ValueError(f"cos and sin must be 2D [span, head_dim//2], got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin shapes must match, got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if not (cos.is_floating_point() and sin.is_floating_point()):
        raise ValueError("cos and sin must be floating-point tensors")
    if cos.dtype != sin.dtype:
        raise ValueError(f"cos and sin dtypes must match, got {cos.dtype} and {sin.dtype}")
    if cos.device != sin.device:
        raise ValueError(f"cos and sin devices must match, got {cos.device} and {sin.device}")

    span, pairs = cos.shape
    if span < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    if pairs < 2 or pairs % 2 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 4 (pairs positive even), got pairs={pairs}")
    if not _is_int(heads) or heads < 2 or heads % 2 != 0:
        raise ValueError(f"heads must be a positive even int, got {heads!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    if mode == "none":
        out_cos = torch.ones((heads, span, pairs), dtype=cos.dtype, device=cos.device)
        out_sin = torch.zeros((heads, span, pairs), dtype=sin.dtype, device=sin.device)
        return out_cos, out_sin

    if mode == "all":
        out_cos = cos.unsqueeze(0).expand(heads, span, pairs).contiguous()
        out_sin = sin.unsqueeze(0).expand(heads, span, pairs).contiguous()
        return out_cos, out_sin

    if mode == "heads":
        half_h = heads // 2
        rot_cos = cos.unsqueeze(0).expand(half_h, span, pairs)
        rot_sin = sin.unsqueeze(0).expand(half_h, span, pairs)
        id_cos = torch.ones((half_h, span, pairs), dtype=cos.dtype, device=cos.device)
        id_sin = torch.zeros((half_h, span, pairs), dtype=sin.dtype, device=sin.device)
        return torch.cat((rot_cos, id_cos), dim=0).contiguous(), torch.cat((rot_sin, id_sin), dim=0).contiguous()

    if mode in ("checker", "edges"):
        head = torch.arange(heads, device=cos.device)[:, None]
        pair = torch.arange(pairs, device=cos.device)[None, :]
        rotate = (head + pair) % 2 == 0
        if mode == "edges":
            rotate = (rotate | (head == 0)) & (head != heads - 1)
        rotate = rotate[:, None, :]
        out_cos = torch.where(rotate, cos.unsqueeze(0), 1.0)
        out_sin = torch.where(rotate, sin.unsqueeze(0), 0.0)
        return out_cos.contiguous(), out_sin.contiguous()

    half_p = pairs // 2
    ones_half = torch.ones((span, half_p), dtype=cos.dtype, device=cos.device)
    zeros_half = torch.zeros((span, half_p), dtype=sin.dtype, device=sin.device)

    if mode == "fine":
        row_cos = torch.cat((cos[:, 0::2], ones_half), dim=-1)
        row_sin = torch.cat((sin[:, 0::2], zeros_half), dim=-1)
    elif mode == "context":
        row_cos = torch.cat((ones_half, cos[:, 0::2]), dim=-1)
        row_sin = torch.cat((zeros_half, sin[:, 0::2]), dim=-1)
    else:  # mode == "interleave"
        row_cos = torch.stack((cos[:, 0::2], ones_half), dim=-1).reshape(span, pairs)
        row_sin = torch.stack((sin[:, 0::2], zeros_half), dim=-1).reshape(span, pairs)

    out_cos = row_cos.unsqueeze(0).expand(heads, span, pairs).contiguous()
    out_sin = row_sin.unsqueeze(0).expand(heads, span, pairs).contiguous()
    return out_cos, out_sin
