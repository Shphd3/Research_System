"""Sparse causal predictive features updated online from next-token prediction residuals."""
from __future__ import annotations

import math
from typing import Iterable, Union

import torch
from torch import nn
import torch.nn.functional as F

_VALID_MODES: tuple[str, ...] = (
    "aligned",
    "roll",
    "current",
    "flat",
    "lag2",
    "uniform",
    "fixed",
    "shuffle",
)
_VALID_NORMS: tuple[str, ...] = ("raw", "energy", "center")
_BASIS_EPS: float = 1e-8
_QUERY_EPS: float = 1e-6
_CORR_EPS: float = 1e-5


def _parse_disable(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    items: set[str] = set()
    for item in disable:
        if not isinstance(item, str):
            raise TypeError(f"disable entries must be str, got {type(item).__name__}")
        items.add(item)
    return items


class PredictiveFeatures(nn.Module):
    """Causal sparse predictive feature bank with per-feature online residual credit.

    Each feature ``m in 0..M-1`` maintains a unit-norm direction ``B[m]`` in latent space
    ``R^K`` and accumulates causal residual credit ``k_t * (D_t @ B_write^T)`` where
    ``k_t`` is the previous-step query ``q_{t-1}`` (strictly zero at ``t = 0``).

    Parameters (identical across all modes and RNG-matched):
        - ``encoder``: ``nn.Linear(H, M, bias=False)`` initialized ``N(0, 1 / sqrt(H))``.
        - ``basis``: ``nn.Parameter([M, K])`` initialized ``N(0, 1 / sqrt(K))``.
        - ``beta``: scalar ``nn.Parameter`` initialized ``0.1``.

    Precision & memory:
        Preserves FP64 when both ``h`` and ``D`` are ``torch.float64``; otherwise keeps
        accumulations and normalizations in FP32 while allowing matrix multiplies to run
        under BF16 autocast. Never allocates ``[B, T, T]`` or ``[B, T, M, K]`` and caches
        no state across calls.
    """

    def __init__(
        self,
        hidden: int,
        latent: int,
        width: int,
        active: int,
        mode: str,
        norm: str,
    ) -> None:
        super().__init__()
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"hidden must be an int >= 1, got {hidden!r}")
        if isinstance(latent, bool) or not isinstance(latent, int) or latent < 1:
            raise ValueError(f"latent must be an int >= 1, got {latent!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"width must be an int >= 1, got {width!r}")
        if isinstance(active, bool) or not isinstance(active, int) or not (0 <= active <= width):
            raise ValueError(f"active must be an int in [0, {width}], got {active!r}")
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if not isinstance(norm, str) or norm not in _VALID_NORMS:
            raise ValueError(f"norm must be one of {_VALID_NORMS}, got {norm!r}")

        self.hidden = hidden
        self.latent = latent
        self.width = width
        self.active = active
        self.mode = mode
        self.norm = norm

        # Identical parameter definitions and RNG draw order across all modes.
        self.encoder = nn.Linear(self.hidden, self.width, bias=False)
        nn.init.normal_(self.encoder.weight, mean=0.0, std=1.0 / math.sqrt(self.hidden))

        self.basis = nn.Parameter(torch.empty((self.width, self.latent), dtype=torch.float32))
        nn.init.normal_(self.basis, mean=0.0, std=1.0 / math.sqrt(self.latent))

        self.beta = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        D: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute causal latent correction ``[B, T, K]`` and diagnostics ``details``."""
        for name, tensor in (("h", h), ("D", D)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")

        if h.ndim != 3 or h.shape[1] < 1 or h.shape[2] != self.hidden:
            raise ValueError(
                f"h must have shape [B, T>=1, {self.hidden}], got {tuple(h.shape)}"
            )
        batch, seq_len, _ = h.shape
        device = h.device
        if D.shape != (batch, seq_len, self.latent):
            raise ValueError(
                f"D must have shape {(batch, seq_len, self.latent)}, got {tuple(D.shape)}"
            )
        if D.device != device:
            raise ValueError(f"D must be on device {device}, got {D.device}")

        disable_set = _parse_disable(disable)
        all_double = h.dtype == torch.float64 and D.dtype == torch.float64
        work_dtype = torch.float64 if all_double else torch.float32

        # 1. Encoder GEMM (BF16-autocast compatible when not FP64) -> FP32/FP64 pre-activations.
        if all_double:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                enc_w = self.encoder.weight.to(dtype=work_dtype)
                if self.mode == "fixed":
                    enc_w = enc_w.detach() + 0.0 * enc_w
                pre = F.linear(h.to(dtype=work_dtype), enc_w)
        else:
            enc_w = self.encoder.weight
            if self.mode == "fixed":
                enc_w = enc_w.detach() + 0.0 * enc_w
            pre = F.linear(h.to(dtype=enc_w.dtype), enc_w).to(dtype=work_dtype)

        # 2. Dictionary B [M, K], sparse normalized query q [B, T, M], write key k [B, T, M].
        with torch.amp.autocast(device_type=device.type, enabled=False):
            basis_w = self.basis.to(dtype=work_dtype)
            b_dict = basis_w * torch.rsqrt(basis_w.square().sum(dim=-1, keepdim=True) + _BASIS_EPS)
            b_write = torch.roll(b_dict, shifts=1, dims=0) if self.mode == "shuffle" else b_dict

            act = F.softplus(pre)
            if 0 < self.active < self.width:
                _, top_idx = torch.topk(pre, k=self.active, dim=-1)
                act = torch.zeros_like(act).scatter(-1, top_idx, act.gather(-1, top_idx))
            q_base = act * torch.rsqrt(act.square().mean(dim=-1, keepdim=True) + _QUERY_EPS)

            zeros_t0 = 0.0 * q_base[:, :1, :]
            k_prev = torch.cat([zeros_t0, q_base[:, :-1, :]], dim=1)

            if self.mode in ("aligned", "uniform", "fixed", "shuffle"):
                k_mode = k_prev
            elif self.mode == "roll":
                k_mode = torch.roll(k_prev, shifts=1, dims=-1)
            elif self.mode == "current":
                k_mode = torch.cat([zeros_t0, q_base[:, 1:, :]], dim=1)
            elif self.mode == "flat":
                k_mode = torch.cat(
                    [zeros_t0, torch.ones_like(q_base[:, 1:, :]) + 0.0 * q_base[:, 1:, :]],
                    dim=1,
                )
            else:  # "lag2"
                if seq_len <= 2:
                    k_mode = 0.0 * q_base
                else:
                    k_mode = torch.cat([0.0 * q_base[:, :2, :], q_base[:, :-2, :]], dim=1)

            q_mode = (
                torch.ones_like(q_base) + 0.0 * q_base
                if self.mode == "uniform"
                else q_base
            )

            if "flatkey" in disable_set:
                k = torch.cat(
                    [0.0 * k_mode[:, :1, :], torch.ones_like(k_mode[:, 1:, :]) + 0.0 * k_mode[:, 1:, :]],
                    dim=1,
                )
            else:
                k = k_mode
            if "rollkey" in disable_set:
                k = torch.roll(k, shifts=1, dims=-1)

            if "flatread" in disable_set:
                q = torch.ones_like(q_mode) + 0.0 * q_mode
            else:
                q = q_mode

            # D[:, 0] is unused by this module; zero it before projection and centering.
            d_w = D.to(dtype=work_dtype)
            d_use = torch.cat([torch.zeros_like(d_w[:, :1, :]), d_w[:, 1:, :]], dim=1)

        # 3. Residual projection p = D_use @ B_write^T (BF16-autocast compatible when not FP64).
        if all_double:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                p = torch.matmul(d_use, b_write.transpose(0, 1))
        else:
            p = torch.matmul(d_use, b_write.transpose(0, 1)).to(dtype=work_dtype)

        # 4. Causal cumulative feature state G [B, T, M] and active state z = q * G.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            credit = k * p  # [B, T, M]; credit[:, 0] == 0
            g_raw = torch.cumsum(credit, dim=1)

            if self.norm == "center":
                t_denom = (
                    torch.arange(seq_len, device=device, dtype=work_dtype)
                    .clamp_min(1.0)
                    .view(1, seq_len, 1)
                )
                g_num = g_raw - (torch.cumsum(k, dim=1) * torch.cumsum(p, dim=1)) / t_denom
                if self.mode == "flat" or "flatkey" in disable_set:
                    g_num = 0.0 * g_num
                state = g_num * torch.rsqrt(1.0 + torch.cumsum(k.square(), dim=1))
            elif self.norm == "energy":
                state = g_raw * torch.rsqrt(1.0 + torch.cumsum(k.square(), dim=1))
            else:  # "raw"
                state = g_raw

            active_state = q * state  # [B, T, M]

        # 5. Latent reconstruction R = z @ B (BF16-autocast compatible when not FP64) and RMS scaling.
        if all_double:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                recon = torch.matmul(active_state, b_dict)
        else:
            recon = torch.matmul(active_state, b_dict).to(dtype=work_dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            beta_w = self.beta.to(dtype=work_dtype)
            correction = beta_w * recon * torch.rsqrt(
                recon.square().mean(dim=-1, keepdim=True) + _CORR_EPS
            )
            if "nofeature" in disable_set:
                correction = 0.0 * correction

        details = {
            "basis": b_dict,
            "read": q,
            "write": k,
            "credit": credit,
            "state": state,
            "active_state": active_state,
        }
        return correction, details
