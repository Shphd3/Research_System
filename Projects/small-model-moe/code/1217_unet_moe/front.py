"""Lightweight identity or causal depthwise-conv front filter replacing the fine attention block."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Front"]

_KINDS = frozenset({"identity", "local", "signed", "center"})


class Front(nn.Module):
    """Identity or causal depthwise linear convolution over token+position embeddings."""

    def __init__(self, dim: int, kind: str = "identity", window: int = 12):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, got {kind!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be a positive int, got {window!r}")

        self.dim = dim
        self.kind = kind
        self.window = window

        if kind != "identity":
            self.kernel = nn.Parameter(torch.empty(dim, window))
            nn.init.normal_(self.kernel, mean=0.0, std=0.03)

    def forward(self, x: torch.Tensor, attn_mask: object = None) -> torch.Tensor:
        _ = attn_mask
        if self.kind == "identity":
            return x

        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            k = self.kernel.to(dtype=work_dtype)
            if self.kind == "local":
                b = F.softmax(k, dim=-1) * math.sqrt(float(self.window))
            elif self.kind == "signed":
                b = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            else:  # self.kind == "center"
                b_local = F.softmax(k, dim=-1) * math.sqrt(float(self.window))
                b = b_local - b_local.mean(dim=-1, keepdim=True)
            weight = b.flip(-1).unsqueeze(1)

        xp = F.pad(x.transpose(1, 2), (self.window - 1, 0))
        conv_out = F.conv1d(xp, weight.to(dtype=x.dtype), groups=self.dim).transpose(1, 2)

        with torch.autocast(device_type=x.device.type, enabled=False):
            out = (
                x.to(dtype=work_dtype) + conv_out.to(dtype=work_dtype)
            ) * (1.0 / math.sqrt(2.0))
        return out.to(dtype=x.dtype)
