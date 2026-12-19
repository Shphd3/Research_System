"""Split multi-head query projection for stack vs context-modulated bind tests."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BoundQuery", "MODES"]

MODES = ("stack", "bind")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class BoundQuery(nn.Module):
    """Split a bias-free square nn.Linear(d, d) into per-head fine and context query halves."""

    def __init__(self, linear: nn.Linear, heads: int, mode: str) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"linear must be nn.Linear, got {type(linear).__name__}")
        if linear.bias is not None:
            raise ValueError("linear must have bias=None")
        if linear.in_features != linear.out_features:
            raise ValueError(
                f"linear must be square (d, d), got ({linear.in_features}, {linear.out_features})"
            )
        if not _is_int(heads) or heads < 1:
            raise ValueError(f"heads must be a positive int, got {heads!r}")
        dim = linear.out_features
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        head_dim = dim // heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        self.half_dim = head_dim // 2
        self.mode = mode

        w = linear.weight.detach().reshape(heads, head_dim, dim)
        fine_w = w[:, : self.half_dim, :].reshape(heads * self.half_dim, dim).clone()
        context_w = w[:, self.half_dim :, :].reshape(heads * self.half_dim, dim).clone()

        self.fine = nn.Parameter(fine_w)
        self.context = nn.Parameter(context_w)

    def reassemble(self) -> torch.Tensor:
        fine_h = self.fine.reshape(self.heads, self.half_dim, self.dim)
        context_h = self.context.reshape(self.heads, self.half_dim, self.dim)
        return torch.cat((fine_h, context_h), dim=1).reshape(self.dim, self.dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or context.ndim != 3:
            raise ValueError(
                f"x and context must be 3D [B, T, d], got {tuple(x.shape)} and {tuple(context.shape)}"
            )
        if x.shape != context.shape or x.shape[2] != self.dim:
            raise ValueError(
                f"x and context must share shape [B, T, {self.dim}], got {tuple(x.shape)} and {tuple(context.shape)}"
            )
        B, T, _ = x.shape
        u = F.linear(x, self.fine).reshape(B, T, self.heads, self.half_dim)
        v = F.linear(context, self.context).reshape(B, T, self.heads, self.half_dim)
        if self.mode == "stack":
            out = torch.cat((u, v), dim=-1)
        else:
            out = torch.cat((u, u * torch.tanh(v).to(dtype=u.dtype)), dim=-1)
        return out.reshape(B, T, self.dim)
