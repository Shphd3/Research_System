"""Task-conditional high-dimensional dictionary selection on top of BasisOperator and Innovation."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .basis_operator import BasisOperator, _VALID_ACTS, _VALID_SUBS
    from .innovation import Innovation, parse_innovation
except ImportError:
    try:
        from basis_operator import BasisOperator, _VALID_ACTS, _VALID_SUBS
        from innovation import Innovation, parse_innovation
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from basis_operator import BasisOperator, _VALID_ACTS, _VALID_SUBS
        from innovation import Innovation, parse_innovation

_VALID_COND_MODES = ("pre", "post", "flatpre", "flatpost", "centerpost")


def parse_cond_arm(arm: str) -> tuple[str, str, str, str, int, int, int, str]:
    """Parse ``cond_{gate}_{content}_{mode}_{act}_{E}_{M}_{K}_{sub}``."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 9 or parts[0] != "cond":
        raise ValueError(
            "arm must match 'cond_{gate}_{content}_{mode}_{act}_{E}_{M}_{K}_{sub}', "
            f"got {arm!r}"
        )
    _, gate, content, mode, act, e_str, m_str, k_str, sub = parts
    if mode not in _VALID_COND_MODES:
        raise ValueError(f"mode must be one of {_VALID_COND_MODES}, got {mode!r}")
    if act not in _VALID_ACTS:
        raise ValueError(f"act must be one of {_VALID_ACTS}, got {act!r}")
    for name, raw in (("E", e_str), ("M", m_str), ("K", k_str)):
        if not raw.isdigit() or raw.startswith("0"):
            raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"sub must be one of {_VALID_SUBS}, got {sub!r}")
    # Delegate gate/content validation to Innovation's parser.
    parse_innovation(f"innov_{gate}_{content}_0_{e_str}_{k_str}_{sub}")
    return gate, content, mode, act, int(e_str), int(m_str), int(k_str), sub


class ConditionalBasis(BasisOperator):
    """BasisOperator comparing pre-routing sparsification against task-conditional post selection.

    Reuses ``Innovation.innovation`` for write weighting/content and inherits
    ``BasisOperator`` parameters, RNG init order, and ``revise()`` readout.
    - ``pre``: delegates directly to ``BasisOperator.factors`` (identical to ``only`` when
      ``gate='sig', content='err'``).
    - ``flatpre``: replaces expert weights ``r[..., 1:]`` with ``mass / E`` before ``pre``.
    - ``post`` / ``flatpost`` / ``centerpost``: computes untruncated nonlinearity ``h``
      (``Au`` for ``linear``/``abs32``, ``relu(Au)`` for ``top16``/``top32``/``relu``,
      ``silu(Au)`` for ``silu``), selects top-``k`` directions by ``|h * coeff|`` for
      ``top16``/``top32``/``abs32``, scales kept ``h`` by ``sqrt(M / min(M, k))``, and
      accumulates ``mixed = mass * u + D(code * coeff)`` in FP32.
    """

    innovation = Innovation.innovation

    def __init__(self, arm: str, **kw) -> None:
        gate, content, mode, act, experts, dim_m, dim_k, sub = parse_cond_arm(arm)
        super().__init__(
            f"basis_gated_both_only_{act}_{experts}_{dim_m}_{dim_k}_{sub}",
            **kw,
        )
        self.arm = arm
        self.cond_mode = mode
        self.innovation_gate = gate
        self.innovation_content = content
        if content == "free":
            self.expect = nn.Parameter(torch.ones(()))

    def factors(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute FP32 ``{mass, code, coeff, mixed}`` for 2D or 3D inputs."""
        mode = self.cond_mode
        if mode == "pre":
            return super().factors(u, r)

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

        if mode == "flatpre":
            mass = r[..., 1:].float().sum(dim=-1, keepdim=True)
            r_flat = torch.cat(
                [r[..., :1].float(), (mass / float(experts)).expand_as(r[..., 1:])],
                dim=-1,
            )
            return super().factors(u, r_flat)

        # Post-selection modes: "post", "flatpost", "centerpost".
        u_f = u.float()
        r_exp = r[..., 1:].float()
        mass = r_exp.sum(dim=-1, keepdim=True)  # [..., 1] FP32

        g_mat = self.basis_g.float()  # [E, M] FP32
        if mode == "flatpost":
            r_eff = (mass / float(experts)).expand_as(r_exp)
            g_eff = g_mat
        elif mode == "centerpost":
            r_eff = r_exp
            g_eff = g_mat - g_mat.mean(dim=0, keepdim=True)
        else:  # "post"
            r_eff = r_exp
            g_eff = g_mat

        coeff = torch.matmul(r_eff, g_eff).float()  # [..., M] FP32

        pre = self.basis_a(u_f.to(dtype=self.basis_a.weight.dtype)).float()  # [..., M] FP32
        act = self.basis_act
        if act in ("linear", "abs32"):
            h = pre
        elif act in ("top16", "top32", "relu"):
            h = F.relu(pre)
        else:  # "silu"
            h = F.silu(pre)

        if act in ("top16", "top32", "abs32"):
            dim_m = self.basis_dim
            k_eff = min(dim_m, 16 if act == "top16" else 32)
            if k_eff < dim_m:
                top_idx = torch.topk((h * coeff).abs(), k=k_eff, dim=-1).indices
                code = torch.zeros_like(h).scatter(-1, top_idx, h.gather(-1, top_idx))
            else:
                code = h
            code = code * math.sqrt(dim_m / k_eff)
        else:
            code = h

        prod = code * coeff  # [..., M] FP32
        basis_out = self.basis_d(prod.to(dtype=self.basis_d.weight.dtype)).float()  # [..., K] FP32
        mixed = mass * u_f + basis_out  # [..., K] FP32
        return dict(mass=mass, code=code, coeff=coeff, mixed=mixed)
