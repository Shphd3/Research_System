"""Zero-initialized 4d relation/separate additional router signal for MoE."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["RelationRoute", "FEATURES"]

FEATURES = ("relation", "separate")
_RMS_EPS = 1e-6
_SQRT2 = math.sqrt(2.0)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


class RelationRoute(nn.Module):
    """Additional bias-free router logits from 4d relation or separate features."""

    def __init__(
        self,
        dim: int,
        experts: int,
        k: int = 0,
        feature: str = "relation",
    ) -> None:
        super().__init__()
        if not _is_int(dim) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if not _is_int(experts) or experts < 1:
            raise ValueError(f"experts must be a positive int, got {experts!r}")
        if not _is_int(k) or not (0 <= k <= 4 * dim):
            raise ValueError(f"k must be an int in [0, {4 * dim}], got {k!r}")
        if feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}")

        self.dim = dim
        self.experts = experts
        self.k = k
        self.feature = feature
        self.weight = nn.Parameter(torch.zeros(experts, 4 * dim))

    def encode(self, need: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
        if need.ndim != 3 or read.ndim != 3:
            raise ValueError(
                f"need and read must be 3D [B, T, d], got {tuple(need.shape)} and {tuple(read.shape)}"
            )
        if need.shape != read.shape or need.shape[2] != self.dim:
            raise ValueError(
                f"need and read must share shape [B, T, {self.dim}], got {tuple(need.shape)} and {tuple(read.shape)}"
            )
        if not (need.is_floating_point() and read.is_floating_point()):
            raise ValueError("need and read must be floating-point tensors")
        if need.device != read.device:
            raise ValueError("need and read must be on the same device")

        work_dtype = (
            torch.float64
            if (need.dtype == torch.float64 and read.dtype == torch.float64)
            else torch.float32
        )

        with torch.amp.autocast(device_type=need.device.type, enabled=False):
            a = _rms_norm(need.to(dtype=work_dtype))
            b = _rms_norm(read.to(dtype=work_dtype))
            if self.feature == "relation":
                ab = a * b
                raw = torch.cat((ab, -ab, (a - b) / _SQRT2, (b - a) / _SQRT2), dim=-1)
            else:
                raw = torch.cat((a, -a, b, -b), dim=-1)
            act = F.relu(raw)
            if self.k == 0 or self.k == 4 * self.dim:
                sparse = act
            else:
                top_vals, top_idx = torch.topk(act, k=self.k, dim=-1, largest=True, sorted=False)
                sparse = torch.zeros_like(act).scatter(-1, top_idx, top_vals)
            return _rms_norm(sparse)

    def forward(self, need: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
        feat = self.encode(need, read)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            return F.linear(feat, self.weight.to(dtype=feat.dtype))
