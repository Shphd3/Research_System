"""Input-conditioned bias-free per-head channel gain module."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ContextGain", "SOURCES", "SITES"]

SOURCES = ("coarse", "fine", "merged")
SITES = ("q", "v", "both")
_RMS_EPS = 1e-6


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


class ContextGain(nn.Module):
    """Per-head bias-free sparse channel gain in (0, 2) initialized identically to 1."""

    def __init__(
        self,
        dim: int,
        heads: int,
        width: int,
        k: int,
        source: str,
        site: str,
    ) -> None:
        super().__init__()
        if not _is_int(dim) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if not _is_int(heads) or heads < 1:
            raise ValueError(f"heads must be a positive int, got {heads!r}")
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        if not _is_int(width) or width < 1:
            raise ValueError(f"width must be a positive int, got {width!r}")
        if not _is_int(k) or not (0 <= k <= width):
            raise ValueError(f"k must be an int in [0, {width}], got {k!r}")
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if site not in SITES:
            raise ValueError(f"site must be one of {SITES}, got {site!r}")

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.width = width
        self.k = k
        self.source = source
        self.site = site

        bound = 1.0 / math.sqrt(self.head_dim)
        self.up = nn.Parameter(torch.empty(heads, self.head_dim, width))
        nn.init.uniform_(self.up, -bound, bound)
        self.down = nn.Parameter(torch.zeros(heads, width, self.head_dim))

    def forward(
        self,
        coarse: torch.Tensor,
        fine: torch.Tensor,
        merged: torch.Tensor,
        trace: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if coarse.ndim != 3 or fine.ndim != 3 or merged.ndim != 3:
            raise ValueError(
                f"coarse, fine, merged must be 3D [B, T, D], got {tuple(coarse.shape)}, {tuple(fine.shape)}, {tuple(merged.shape)}"
            )
        if coarse.shape != fine.shape or coarse.shape != merged.shape or coarse.shape[2] != self.dim:
            raise ValueError(
                f"coarse, fine, merged must share shape [B, T, {self.dim}], got {tuple(coarse.shape)}, {tuple(fine.shape)}, {tuple(merged.shape)}"
            )

        if self.source == "coarse":
            x = coarse
        elif self.source == "fine":
            x = fine
        else:
            x = merged

        B, T, D = x.shape
        H = self.heads
        d = self.head_dim
        W = self.width

        work_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or self.up.dtype == torch.float64 or self.down.dtype == torch.float64)
            else torch.float32
        )

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_norm = _rms_norm(x.reshape(B, T, H, d).to(dtype=work_dtype))

        up_dtype = torch.float64 if work_dtype == torch.float64 else self.up.dtype
        x_bmm = x_norm.to(dtype=up_dtype).reshape(B * T, H, d).transpose(0, 1)
        up_w = self.up if self.up.dtype == up_dtype else self.up.to(dtype=up_dtype)
        pre = torch.bmm(x_bmm, up_w).transpose(0, 1).reshape(B, T, H, W)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            act = F.relu(pre.to(dtype=work_dtype))
            if self.k == 0 or self.k == W:
                sparse = act
            else:
                top_vals, top_idx = torch.topk(act, k=self.k, dim=-1, largest=True, sorted=False)
                sparse = torch.zeros_like(act).scatter(-1, top_idx, top_vals)
            code = _rms_norm(sparse)

        down_dtype = torch.float64 if work_dtype == torch.float64 else self.down.dtype
        code_bmm = code.to(dtype=down_dtype).reshape(B * T, H, W).transpose(0, 1)
        down_w = self.down if self.down.dtype == down_dtype else self.down.to(dtype=down_dtype)
        proj = torch.bmm(code_bmm, down_w).transpose(0, 1).reshape(B, T, D)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            gain = 1.0 + torch.tanh(proj.to(dtype=work_dtype))

        return gain, (code if trace else None)

    def query(self, q: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        if q.ndim != 3 or q.shape != gain.shape or q.shape[2] != self.dim:
            raise ValueError(
                f"q and gain must share shape [B, T, {self.dim}], got {tuple(q.shape)} and {tuple(gain.shape)}"
            )
        if self.site in ("q", "both"):
            return q * gain.to(dtype=q.dtype)
        return q

    def value(self, read: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        if read.ndim != 3 or read.shape != gain.shape or read.shape[2] != self.dim:
            raise ValueError(
                f"read and gain must share shape [B, T, {self.dim}], got {tuple(read.shape)} and {tuple(gain.shape)}"
            )
        if self.site in ("v", "both"):
            return read * gain.to(dtype=read.dtype)
        return read
