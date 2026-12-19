"""Standalone FP32 TopK Sparse Autoencoder (TopKSAE) for offline feature analysis and ablation."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_indices(idx: torch.Tensor, width: int, name: str = "idx") -> None:
    if not isinstance(idx, torch.Tensor) or idx.dtype != torch.long:
        raise TypeError(f"{name} must be a torch.long tensor")
    if idx.numel() > 0 and idx.device.type == "cpu":
        min_v = int(idx.min().item())
        max_v = int(idx.max().item())
        if min_v < 0 or max_v >= width:
            raise ValueError(f"{name} entries must be in [0, {width - 1}], got [{min_v}, {max_v}]")


class TopKSAE(nn.Module):
    """Top-K Sparse Autoencoder with unit-norm decoder rows and dense-scatter decoding.

    All parameters are FP32:
    - ``b_dec``: ``[dim]`` trainable decoder bias initialized from ``center`` (zeros if omitted).
    - ``decoder``: ``[width, dim]`` rows initialized as unit-norm i.i.d. standard Gaussian vectors.
    - ``encoder``: ``[width, dim]`` initialized as an independent copy of ``decoder``.
    - ``b_enc``: ``[width]`` trainable encoder bias initialized to zeros.
    """

    def __init__(
        self,
        dim: int,
        width: int,
        k: int,
        center: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int("dim", dim)
        self.width = _validate_positive_int("width", width)
        self.k = _validate_positive_int("k", k)
        if self.k > self.width:
            raise ValueError(f"k ({self.k}) must be <= width ({self.width})")

        if center is None:
            b_dec_init = torch.zeros(self.dim, dtype=torch.float32)
        else:
            if not isinstance(center, torch.Tensor) or not center.is_floating_point():
                raise TypeError("center must be None or a floating-point torch.Tensor")
            if center.shape != (self.dim,):
                raise ValueError(f"center must have shape ({self.dim},), got {tuple(center.shape)}")
            c_f = center.detach().to(dtype=torch.float32).clone()
            if c_f.device.type == "cpu" and not torch.isfinite(c_f).all():
                raise ValueError("center must contain only finite values")
            b_dec_init = c_f

        self.b_dec = nn.Parameter(b_dec_init)
        self.decoder = nn.Parameter(torch.empty(self.width, self.dim, dtype=torch.float32))
        with torch.no_grad():
            raw = torch.randn(self.width, self.dim, dtype=torch.float32)
            norms = raw.norm(dim=-1, keepdim=True)
            bad = norms.squeeze(-1) == 0.0
            while bad.any():
                raw[bad] = torch.randn(int(bad.sum().item()), self.dim, dtype=torch.float32)
                norms = raw.norm(dim=-1, keepdim=True)
                bad = norms.squeeze(-1) == 0.0
            self.decoder.copy_(raw / norms)

        self.encoder = nn.Parameter(self.decoder.detach().clone())
        self.b_enc = nn.Parameter(torch.zeros(self.width, dtype=torch.float32))

        if b_dec_init.device != self.decoder.device:
            self.to(device=b_dec_init.device)

    def _validate_x(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            raise TypeError("x must be a floating-point torch.Tensor")
        if x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError(f"x must have shape [..., {self.dim}], got {tuple(x.shape)}")
        if x.device != self.b_dec.device:
            raise ValueError(
                f"x device {x.device} does not match module device {self.b_dec.device}"
            )

    def _scatter_decode_delta(self, idx: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Compute sum_j values[..., j] * decoder[idx[..., j]] via dense scatter_add + matmul."""
        lead = idx.shape[:-1]
        n_lead = math.prod(lead)
        if n_lead == 0:
            return torch.empty((*lead, self.dim), dtype=torch.float32, device=self.decoder.device)

        idx_flat = idx.reshape(n_lead, idx.shape[-1])
        val_flat = values.float().reshape(n_lead, values.shape[-1])
        dense = torch.zeros(
            (n_lead, self.width), dtype=torch.float32, device=self.decoder.device
        )
        dense = dense.scatter_add(1, idx_flat, val_flat)
        recon = torch.matmul(dense.to(dtype=self.decoder.dtype), self.decoder).float()
        return recon.reshape(*lead, self.dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode x [..., dim] into Top-K feature indices and activations (idx, values) [..., k]."""
        self._validate_x(x)
        centered = (x.float() - self.b_dec.float()).to(dtype=self.encoder.dtype)
        pre = F.linear(centered, self.encoder, self.b_enc).float()
        z = F.relu(pre)
        values, idx = torch.topk(z, k=self.k, dim=-1)
        return idx, values

    def decode(self, idx: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Decode (idx, values) [..., k] into b_dec + sum values * decoder[idx] [..., dim]."""
        _validate_indices(idx, self.width, "idx")
        if not isinstance(values, torch.Tensor) or not values.is_floating_point():
            raise TypeError("values must be a floating-point torch.Tensor")
        if idx.ndim < 1 or idx.shape != values.shape:
            raise ValueError(
                f"idx {tuple(idx.shape)} and values {tuple(values.shape)} must have matching shape [..., k]"
            )
        if idx.device != self.decoder.device or values.device != self.decoder.device:
            raise ValueError("idx and values must be on the same device as TopKSAE")

        delta = self._scatter_decode_delta(idx, values)
        return delta + self.b_dec.float()

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode and reconstruct x [..., dim], returning (xhat, idx, values)."""
        idx, values = self.encode(x)
        xhat = self.decode(idx, values)
        return xhat, idx, values

    @torch.no_grad()
    def project_grad(self) -> None:
        """Remove decoder.grad component parallel to each decoder row (call before optimizer.step)."""
        grad = self.decoder.grad
        if grad is None:
            return
        d_f = self.decoder.detach().float()
        g_f = grad.float()
        d_norm_sq = d_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        proj = (g_f * d_f).sum(dim=-1, keepdim=True) / d_norm_sq
        grad.copy_((g_f - proj * d_f).to(dtype=grad.dtype))

    @torch.no_grad()
    def renorm(self) -> None:
        """Renormalize every decoder row to unit L2 norm in FP32 (call after optimizer.step)."""
        d_f = self.decoder.detach().float()
        norms = d_f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.decoder.copy_((d_f / norms).to(dtype=self.decoder.dtype))

    def remove(
        self,
        x: torch.Tensor,
        idx: torch.Tensor,
        values: torch.Tensor,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        """Subtract matched decoder feature components in ``ids`` from ``x`` while preserving residual."""
        self._validate_x(x)
        _validate_indices(idx, self.width, "idx")
        if not isinstance(values, torch.Tensor) or not values.is_floating_point():
            raise TypeError("values must be a floating-point torch.Tensor")
        if idx.ndim < 1 or idx.shape != values.shape or idx.shape[:-1] != x.shape[:-1]:
            raise ValueError(
                f"idx {tuple(idx.shape)} and values {tuple(values.shape)} must match x leading shape {tuple(x.shape[:-1])}"
            )
        if idx.device != self.decoder.device or values.device != self.decoder.device:
            raise ValueError("idx and values must be on the same device as TopKSAE")
        _validate_indices(ids, self.width, "ids")
        if ids.ndim != 1:
            raise ValueError(f"ids must be a 1D long tensor, got shape {tuple(ids.shape)}")
        if ids.device != self.decoder.device:
            raise ValueError(
                f"ids device {ids.device} does not match module device {self.decoder.device}"
            )

        if ids.numel() == 0 or x.numel() == 0:
            return x.clone()

        keep = torch.zeros(self.width, dtype=torch.bool, device=self.decoder.device)
        keep[ids] = True
        hit = keep[idx]
        masked_values = values.float().masked_fill(~hit, 0.0)
        contrib = self._scatter_decode_delta(idx, masked_values)
        return (x.float() - contrib).to(dtype=x.dtype)


def frequency(
    idx: torch.Tensor,
    values: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count strictly positive activations (values > 0) and sum their magnitudes per feature.

    Returns ``(count [width] long, sum_abs [width] float32)`` additive across batches.
    """
    width = _validate_positive_int("width", width)
    _validate_indices(idx, width, "idx")
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("values must be a floating-point torch.Tensor")
    if idx.shape != values.shape:
        raise ValueError(
            f"idx shape {tuple(idx.shape)} must match values shape {tuple(values.shape)}"
        )
    if idx.device != values.device:
        raise ValueError("idx and values must be on the same device")

    device = idx.device
    count = torch.zeros(width, dtype=torch.long, device=device)
    sum_abs = torch.zeros(width, dtype=torch.float32, device=device)
    if idx.numel() == 0:
        return count, sum_abs

    idx_flat = idx.reshape(-1)
    val_flat = values.detach().float().reshape(-1)
    active = val_flat > 0.0
    count.scatter_add_(0, idx_flat, active.to(dtype=torch.long))
    sum_abs.scatter_add_(0, idx_flat, val_flat.abs().masked_fill(~active, 0.0))
    return count, sum_abs
