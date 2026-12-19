"""Token-ID-free vector bigram residual projection calibrated from historical activations."""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PairResidual"]

_MODES = frozenset({"ridge", "rotated", "free"})
_KINDS = frozenset({"pair", "sum", "self"})
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _disable_autocast(device: torch.device):
    if device.type in _AUTOCAST_DEVICE_TYPES:
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


class PairResidual(nn.Module):
    """Parameter-free orthogonal bigram features with ridge-shrunk historical subspace projection."""

    def __init__(
        self,
        dim: int,
        width: int,
        *,
        mode: str = "ridge",
        ridge: float = 0.01,
        power: float = 1.0,
        seed: int = 317,
        kind: str = "pair",
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1 or width % dim != 0:
            raise ValueError(
                f"width ({width!r}) must be a positive integer multiple of dim ({dim})"
            )
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
        if isinstance(ridge, bool) or not isinstance(ridge, (int, float)):
            raise TypeError(f"ridge must be a real number, got {type(ridge).__name__}")
        ridge_f = float(ridge)
        if not math.isfinite(ridge_f) or ridge_f <= 0.0:
            raise ValueError(f"ridge must be finite and > 0, got {ridge!r}")
        if isinstance(power, bool) or not isinstance(power, (int, float)):
            raise TypeError(f"power must be a real number, got {type(power).__name__}")
        power_f = float(power)
        if not math.isfinite(power_f) or power_f < 1.0:
            raise ValueError(f"power must be finite and >= 1, got {power!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, got {kind!r}")

        self.dim = dim
        self.width = width
        self.mode = mode
        self.ridge = ridge_f
        self.power = power_f
        self.seed = seed
        self.kind = kind

        blocks = width // dim
        gen = torch.Generator(device="cpu").manual_seed(seed)
        l_blocks = [
            torch.linalg.qr(torch.randn((dim, dim), generator=gen, dtype=torch.float32))[0]
            for _ in range(blocks)
        ]
        r_blocks = [
            torch.linalg.qr(torch.randn((dim, dim), generator=gen, dtype=torch.float32))[0]
            for _ in range(blocks)
        ]
        perm = torch.randperm(width, generator=gen)

        self.register_buffer("L", torch.cat(l_blocks, dim=1).contiguous())
        self.register_buffer("R", torch.cat(r_blocks, dim=1).contiguous())
        self.register_buffer("P", torch.eye(width, dtype=torch.float32))
        self.register_buffer("_perm", perm, persistent=False)

    def features(self, tok: torch.Tensor) -> torch.Tensor:
        if not tok.is_floating_point():
            raise TypeError(f"tok must be a floating-point tensor, got {tok.dtype}")
        if tok.ndim != 3 or tok.shape[0] < 1 or tok.shape[1] < 1 or tok.shape[2] != self.dim:
            raise ValueError(
                f"tok must have shape [B, T, {self.dim}] with B>=1, T>=1, got {tuple(tok.shape)}"
            )

        work_dtype = torch.float64 if tok.dtype == torch.float64 else torch.float32
        with _disable_autocast(tok.device):
            t_f = tok.to(dtype=work_dtype)
            x = t_f * torch.rsqrt(t_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            a = x @ self.L.to(dtype=work_dtype)
            b = x @ self.R.to(dtype=work_dtype)

            if self.kind == "pair":
                z = F.pad(a[:, 1:, :] * b[:, :-1, :], (0, 0, 1, 0))
            elif self.kind == "sum":
                z = F.pad(a[:, 1:, :] + b[:, :-1, :], (0, 0, 1, 0))
            else:  # self.kind == "self"
                z = F.pad(a[:, 1:, :] * b[:, 1:, :], (0, 0, 1, 0))

            return F.normalize(z, p=2, dim=-1, eps=1e-8)

    @torch.no_grad()
    def fit(self, tok: torch.Tensor) -> None:
        if not tok.is_floating_point():
            raise TypeError(f"tok must be a floating-point tensor, got {tok.dtype}")
        if tok.ndim != 3 or tok.shape[0] < 1 or tok.shape[1] < 2 or tok.shape[2] != self.dim:
            raise ValueError(
                f"tok must have shape [N, T, {self.dim}] with N>=1, T>=2, got {tuple(tok.shape)}"
            )

        W = self.width
        device = self.P.device
        if self.mode == "free":
            self.P.copy_(torch.eye(W, dtype=self.P.dtype, device=device))
            return

        N, T, _ = tok.shape
        total_pairs = N * (T - 1)
        # Bound per-chunk feature buffer memory even for large N and D/width up to 768+
        chunk_tokens = max(1, 2_000_000 // W)
        chunk_rows = max(1, chunk_tokens // T)

        with _disable_autocast(device):
            gram = torch.zeros((W, W), dtype=torch.float64, device=device)
            for start in range(0, N, chunk_rows):
                end = min(start + chunk_rows, N)
                chunk = tok[start:end].to(device=device)
                phi = self.features(chunk)[:, 1:, :].reshape(-1, W).to(dtype=torch.float64)
                gram.addmm_(phi.T, phi)

            S = gram * (float(W) / float(total_pairs))
            eye = torch.eye(W, dtype=torch.float64, device=device)
            P64 = torch.linalg.solve(S + self.ridge * eye, self.ridge * eye)
            P64 = 0.5 * (P64 + P64.T)

            if self.mode == "rotated":
                perm = self._perm.to(device=device)
                P64 = P64[perm][:, perm]

            self.P.copy_(P64.to(dtype=self.P.dtype))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        orig_dtype = tok.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

        phi = self.features(tok)
        with _disable_autocast(tok.device):
            u = phi @ self.P.to(dtype=work_dtype)
            if self.power == 1.0:
                out = u
            else:
                norm_sq = u.pow(2).sum(dim=-1, keepdim=True)
                is_nz = norm_sq > 0
                safe_norm_sq = torch.where(is_nz, norm_sq, norm_sq.new_ones(()))
                scale = torch.where(
                    is_nz,
                    safe_norm_sq.pow(0.5 * (self.power - 1.0)),
                    norm_sq.new_zeros(()),
                )
                out = u * scale

        return out.to(dtype=orig_dtype)
