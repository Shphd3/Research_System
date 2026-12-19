"""Orthogonal write-routing and conditional-read operator memory built on OperatorMemory."""
from __future__ import annotations

import math
from typing import Iterable, Union

import torch
from torch import nn

try:
    from .operator_memory import OperatorMemory, _OPERATOR_SCALE, _VALID_SUBS
    from .salient import _RMS_EPS, _to_disable_set
except ImportError:
    try:
        from operator_memory import OperatorMemory, _OPERATOR_SCALE, _VALID_SUBS
        from salient import _RMS_EPS, _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_memory import OperatorMemory, _OPERATOR_SCALE, _VALID_SUBS
        from salient import _RMS_EPS, _to_disable_set

_VALID_WRITES = ("gated", "post")
_VALID_KEYS = ("prev", "both", "event")
_VALID_POOLS = ("raw", "center", "tied")
_VALID_READS = ("adaptive", "uniform")


def _rms_last(v: torch.Tensor) -> torch.Tensor:
    v_f = v.float()
    return v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _parse_binding_arm(arm: str) -> tuple[str, str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 8 or parts[0] != "binding":
        raise ValueError(
            "arm must match 'binding_{WRITE}_{KEY}_{POOL}_{READ}_{E}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    write_mode, key_mode, pool_mode, read_mode, e_str, k_str, sub = parts[1:]
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if key_mode not in _VALID_KEYS:
        raise ValueError(f"KEY must be one of {_VALID_KEYS}, got {key_mode!r}")
    if pool_mode not in _VALID_POOLS:
        raise ValueError(f"POOL must be one of {_VALID_POOLS}, got {pool_mode!r}")
    if read_mode not in _VALID_READS:
        raise ValueError(f"READ must be one of {_VALID_READS}, got {read_mode!r}")
    if not e_str.isdigit() or e_str.startswith("0") or int(e_str) < 2:
        raise ValueError(f"E must be an integer >= 2, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, key_mode, pool_mode, read_mode, int(e_str), int(k_str), sub


class BindingOperator(OperatorMemory):
    """OperatorMemory separating causal historical error write-routing from conditional read-routing.

    Inherits ``OperatorMemory('operator_{WRITE}_both_unit_{E}_{K}_{SUB}')`` for identical
    backbone, memory, query, ``salient_u``, ``operator_a``, and ``_run`` / ``traces`` logic.
    Overrides ``route_writes`` to construct per-expert states ``[B, T, E, K]`` via learned
    write keys ``k = E * softmax(bind_keys(...))`` and overrides ``revise`` to apply each
    expert's row-vector operator ``state_e @ operator_a[e]`` without materializing ``E x V``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, key_mode, pool_mode, read_mode, experts, dim_k, sub = _parse_binding_arm(arm)
        super().__init__(
            f"operator_{write_mode}_both_unit_{experts}_{dim_k}_{sub}",
            **kw,
        )
        self.arm = arm
        self.bind_write = write_mode
        self.bind_key = key_mode
        self.bind_pool = pool_mode
        self.bind_read = read_mode

        # Fixed extra parameter allocation & init order across all KEY/POOL/READ modes.
        self.bind_keys = nn.Linear(self.dim, experts, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.bind_keys.weight, mean=0.0, std=0.02)
            self.bind_keys.bias.zero_()
        self.bind_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def keys(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        disable_set: Union[str, Iterable[str]] = (),
    ) -> torch.Tensor:
        """Compute FP32 write-routing keys ``k [B, T, E]`` (``sum_e k == E``) with optional disables."""
        if h.ndim != 3 or h.shape[-1] != self.dim:
            raise ValueError(f"h must have shape [B, T, {self.dim}], got {tuple(h.shape)}")
        if x.ndim != 2 or x.shape != h.shape[:2]:
            raise ValueError(f"x must have shape {tuple(h.shape[:2])}, got {tuple(x.shape)}")
        disable = _to_disable_set(disable_set)

        bsz, seq_len = x.shape
        key_mode = self.bind_key
        if key_mode in ("prev", "both"):
            if seq_len == 0:
                h_prev = h
            else:
                zero_h = torch.zeros((bsz, 1, self.dim), dtype=h.dtype, device=h.device)
                h_prev = torch.cat([zero_h, h[:, :-1, :]], dim=1) if seq_len > 1 else zero_h
        else:
            h_prev = None

        if key_mode == "prev":
            assert h_prev is not None
            key_in = h_prev
        elif key_mode == "event":
            key_in = _rms_last(self.tok_emb(x))
        else:  # "both"
            assert h_prev is not None
            key_in = (h_prev.float() + _rms_last(self.tok_emb(x))) / math.sqrt(2.0)

        k_logits = self.bind_keys(key_in.to(dtype=self.bind_keys.weight.dtype)).float()
        k = float(self.salient_experts) * k_logits.softmax(dim=-1)  # [B, T, E] FP32

        if "equalwrite" in disable:
            k = torch.ones_like(k)
        if "rollwrite" in disable:
            k = torch.roll(k, shifts=1, dims=-1)
        return k

    def route_writes(
        self,
        D: torch.Tensor,
        u: torch.Tensor,
        h: torch.Tensor,
        x: torch.Tensor,
        disable_set: set[str],
    ) -> torch.Tensor:
        """Return FP32 per-expert read state ``[B, T, E, K]`` combining shared ``u`` and routed history."""
        disable = _to_disable_set(disable_set)
        experts = self.salient_experts
        u_f = u.float()
        if "extras" in disable:
            return u_f.unsqueeze(-2).expand(*u_f.shape[:-1], experts, u_f.shape[-1])

        _, seq_len, _ = D.shape
        d_f = D.float()
        S = torch.cumsum(d_f, dim=1)  # [B, T, K] FP32
        k = self.keys(h, x, disable)  # [B, T, E] FP32

        pool = self.bind_pool
        if pool == "tied":
            t_mat = k.unsqueeze(-1) * S.unsqueeze(-2)  # [B, T, E, K]
        else:
            a_mat = torch.cumsum(k.unsqueeze(-1) * d_f.unsqueeze(-2), dim=1)  # [B, T, E, K]
            if pool == "raw":
                t_mat = a_mat
            else:  # "center"
                k_sum = torch.cumsum(k, dim=1)  # [B, T, E]
                denom = torch.arange(
                    1, seq_len + 1, dtype=torch.float32, device=D.device
                ).view(1, seq_len, 1)
                t_mat = a_mat - (k_sum / denom).unsqueeze(-1) * S.unsqueeze(-2)

        t_norm = t_mat * torch.rsqrt(
            t_mat.pow(2).mean(dim=(-2, -1), keepdim=True) + _RMS_EPS
        )  # [B, T, E, K] FP32
        return u_f.unsqueeze(-2) + self.bind_scale.float() * t_norm

    def revise(
        self,
        z: torch.Tensor,
        state: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return FP32 revised logits ``z + 2 * (sum_e r_eff[e] * (state_e @ A_e)) @ U.T`` (2D/3D)."""
        if z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        experts = self.salient_experts
        dim_k = self.salient_dim
        if state.shape != (*lead, experts, dim_k):
            raise ValueError(
                f"state must have shape {(*lead, experts, dim_k)}, got {tuple(state.shape)}"
            )
        if r.shape != (*lead, experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, experts + 1)}, got {tuple(r.shape)}"
            )

        n_lead = 1
        for s in lead:
            n_lead *= s

        r_exp = r[..., 1:].float()  # [*lead, E] FP32
        if self.bind_read == "uniform":
            r_exp = r_exp.mean(dim=-1, keepdim=True).expand_as(r_exp)

        # Row-vector convention matching OperatorMemory: v_e = state_e @ operator_a[e].
        a_mat = self.operator_a  # [E, K_in, K_out]
        st_e = state.reshape(n_lead, experts, dim_k).transpose(0, 1)  # [E, N, K]
        proj_e = torch.bmm(st_e.to(dtype=a_mat.dtype), a_mat).float()  # [E, N, K] FP32
        proj = proj_e.transpose(0, 1).reshape(*lead, experts, dim_k)  # [*lead, E, K] FP32

        mixed = (proj * r_exp.unsqueeze(-1)).sum(dim=-2)  # [*lead, K] FP32
        delta = _OPERATOR_SCALE * torch.matmul(
            mixed.to(dtype=self.salient_u.dtype), self.salient_u.T
        ).float()
        return z.float() + delta
