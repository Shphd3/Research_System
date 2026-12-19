"""High-dimensional shared dictionary decomposition for conditional linear operators."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .operator_memory import (
        OperatorMemory,
        _OPERATOR_SCALE,
        _VALID_QUERIES,
        _VALID_SUBS,
        _VALID_WRITES,
    )
except ImportError:
    try:
        from operator_memory import (
            OperatorMemory,
            _OPERATOR_SCALE,
            _VALID_QUERIES,
            _VALID_SUBS,
            _VALID_WRITES,
        )
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_memory import (
            OperatorMemory,
            _OPERATOR_SCALE,
            _VALID_QUERIES,
            _VALID_SUBS,
            _VALID_WRITES,
        )

_VALID_MODES = ("shared", "center", "only", "uniform", "flat")
_VALID_ACTS = ("linear", "relu", "silu", "top16", "top32", "abs32")


def _parse_basis_arm(arm: str) -> tuple[str, str, str, str, int, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 9 or parts[0] != "basis":
        raise ValueError(
            "arm must match 'basis_{WRITE}_{QUERY}_{MODE}_{ACT}_{E}_{M}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    write_mode, query_mode, mode, act, e_str, m_str, k_str, sub = parts[1:]
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if query_mode not in _VALID_QUERIES:
        raise ValueError(f"QUERY must be one of {_VALID_QUERIES}, got {query_mode!r}")
    if mode not in _VALID_MODES:
        raise ValueError(f"MODE must be one of {_VALID_MODES}, got {mode!r}")
    if act not in _VALID_ACTS:
        raise ValueError(f"ACT must be one of {_VALID_ACTS}, got {act!r}")
    for name, raw in (("E", e_str), ("M", m_str), ("K", k_str)):
        if not raw.isdigit() or raw.startswith("0"):
            raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, query_mode, mode, act, int(e_str), int(m_str), int(k_str), sub


def _apply_basis_act(pre: torch.Tensor, act: str) -> torch.Tensor:
    """Apply SAE-style sparse or dense nonlinearity ``phi`` to FP32 pre-activations ``[..., M]``."""
    if act == "linear":
        return pre
    if act == "relu":
        return F.relu(pre)
    if act == "silu":
        return F.silu(pre)

    dim_m = pre.shape[-1]
    if act in ("top16", "top32"):
        k_eff = min(16 if act == "top16" else 32, dim_m)
        pos = F.relu(pre)
        if k_eff < dim_m:
            top_val, top_idx = torch.topk(pos, k=k_eff, dim=-1)
            code = torch.zeros_like(pos).scatter(-1, top_idx, top_val)
        else:
            code = pos
        return code * math.sqrt(dim_m / k_eff)

    # "abs32": top-32 by magnitude, preserving sign and variance scale.
    k_eff = min(32, dim_m)
    if k_eff < dim_m:
        top_idx = torch.topk(pre.abs(), k=k_eff, dim=-1).indices
        code = torch.zeros_like(pre).scatter(-1, top_idx, pre.gather(-1, top_idx))
    else:
        code = pre
    return code * math.sqrt(dim_m / k_eff)


class BasisOperator(OperatorMemory):
    """Conditional operator decomposed via a shared ``K -> M -> K`` dictionary and ``E x M`` expert gates.

    Replaces ``OperatorMemory.operator_a`` with shared projections ``basis_a`` (``K -> M``),
    ``basis_d`` (``M -> K``), and expert coefficients ``basis_g`` (``E x M``) without
    materializing any ``E x K x M`` tensor. Inherits write rules, query routing, vocabulary
    embedding ``salient_u``, ``traces()``, and ``_run()`` verbatim from ``OperatorMemory``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, query_mode, mode, act, experts, dim_m, dim_k, sub = _parse_basis_arm(arm)
        super().__init__(
            f"operator_{write_mode}_{query_mode}_unit_{experts}_{dim_k}_{sub}",
            **kw,
        )
        del self.operator_a

        self.arm = arm
        self.basis_mode = mode
        self.basis_act = act
        self.basis_dim = dim_m

        # Fixed allocation & RNG init order across all MODE/ACT variants for exact seed parity.
        self.basis_a = nn.Linear(dim_k, dim_m, bias=False)
        self.basis_d = nn.Linear(dim_m, dim_k, bias=False)
        self.basis_g = nn.Parameter(torch.empty(experts, dim_m, dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.basis_a.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.basis_d.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.basis_g, mean=0.0, std=0.05)

    def factors(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute FP32 dictionary factors ``{mass, code, coeff, mixed}`` for 2D or 3D inputs."""
        if u.ndim not in (2, 3):
            raise ValueError(f"u must have shape [B, K] or [B, T, K], got {tuple(u.shape)}")
        lead = u.shape[:-1]
        dim_k = self.salient_dim
        experts = self.salient_experts
        if u.shape[-1] != dim_k:
            raise ValueError(f"u last dim must be K ({dim_k}), got {u.shape[-1]}")
        if r.shape != (*lead, experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, experts + 1)}, got {tuple(r.shape)}"
            )

        u_f = u.float()
        r_exp = r[..., 1:].float()
        mass = r_exp.sum(dim=-1, keepdim=True)  # [..., 1] FP32

        pre = self.basis_a(u_f.to(dtype=self.basis_a.weight.dtype)).float()  # [..., M] FP32
        code = _apply_basis_act(pre, self.basis_act)  # [..., M] FP32

        mode = self.basis_mode
        g_mat = self.basis_g.float()  # [E, M] FP32
        if mode == "shared":
            coeff = mass + torch.matmul(r_exp, g_mat).float()
        elif mode == "center":
            g_centered = g_mat - g_mat.mean(dim=0, keepdim=True)
            coeff = mass + torch.matmul(r_exp, g_centered).float()
        elif mode == "only":
            coeff = torch.matmul(r_exp, g_mat).float()
        elif mode == "uniform":
            coeff = mass + mass * g_mat.mean(dim=0)
        else:  # "flat"
            coeff = mass.expand(*lead, self.basis_dim)

        prod = code * coeff  # [..., M] FP32
        basis_out = self.basis_d(prod.to(dtype=self.basis_d.weight.dtype)).float()  # [..., K] FP32
        mixed = mass * u_f + basis_out  # [..., K] FP32
        return dict(mass=mass, code=code, coeff=coeff, mixed=mixed)

    def revise(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return FP32 revised logits ``z + 2 * (mixed @ salient_u.T)`` for 2D/3D inputs."""
        if z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        if u.shape != (*lead, self.salient_dim):
            raise ValueError(
                f"u must have shape {(*lead, self.salient_dim)}, got {tuple(u.shape)}"
            )
        if r.shape != (*lead, self.salient_experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, self.salient_experts + 1)}, got {tuple(r.shape)}"
            )

        mixed = self.factors(u, r)["mixed"]
        delta = _OPERATOR_SCALE * torch.matmul(
            mixed.to(dtype=self.salient_u.dtype), self.salient_u.T
        ).float()
        return z.float() + delta
