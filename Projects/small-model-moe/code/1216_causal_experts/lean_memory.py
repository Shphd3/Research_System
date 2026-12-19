"""Single-vocab-projection in-document residual memory with learned write gates."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .expert import Predictor
except ImportError:
    try:
        from expert import Predictor
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from expert import Predictor

_VALID_WRITES = ("sum", "novel", "free", "error", "debias")
_VALID_READS = ("direct", "map", "low", "lag")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_RMS_EPS = 1e-5
_LAG_WINDOW = 9
_LEAN_LOCAL_DISABLE = frozenset(
    {"lean", "exchange", "flatgate", "rollgate", "unweighted", "rawtoken"}
)


def _rms(v: torch.Tensor) -> torch.Tensor:
    """FP32 parameter-free RMS normalization: v / sqrt(mean(v^2) + 1e-5)."""
    v_f = v.float()
    return v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _to_disable_set(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    return set(disable)


def _parse_lean_arm(arm: str) -> tuple[str, str, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 5 or parts[0] != "lean":
        raise ValueError(
            f"arm must match 'lean_{{WRITE}}_{{READ}}_{{G}}_{{SUB}}', got {arm!r}"
        )
    write_mode, read_mode, g_str, sub = parts[1], parts[2], parts[3], parts[4]
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if read_mode not in _VALID_READS:
        raise ValueError(f"READ must be one of {_VALID_READS}, got {read_mode!r}")
    if not g_str.isdigit() or g_str.startswith("0"):
        raise ValueError(f"G must be a positive integer, got {g_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, read_mode, int(g_str), sub


class LeanMemory(Predictor):
    """Single-``lm_head`` document memory operating entirely in hidden/embedding dim ``d``.

    Accumulates causal token embeddings (optionally novelty-weighted and debiased
    against ``h_{t-1}``) into ``u = RMS(cumsum(D))``, gates ``G`` equal groups of ``u``,
    maps to a hidden residual ``delta = revise(u, r)``, and projects ONCE through the
    tied output head: ``lp = log_softmax(lm_head(h + delta).float())``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, read_mode, groups, sub = _parse_lean_arm(arm)
        super().__init__(sub, **kw)
        if self.dim % groups != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by G ({groups})")
        if read_mode == "low" and self.dim % 4 != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by 4 for READ='low'")

        self.arm = arm
        self.lean_write = write_mode
        self.lean_read = read_mode
        self.lean_groups = groups
        self.lean_group_dim = self.dim // groups
        self.lean_sub = sub

        # 1. Shared zero-initialized G-group gate (consumes no RNG).
        self.lean_w = nn.Linear(self.dim, groups, bias=True)
        with torch.no_grad():
            self.lean_w.weight.zero_()
            self.lean_w.bias.zero_()

        # 2. Deterministic write-gate scalars (consume no RNG).
        if write_mode in ("novel", "free", "error", "debias"):
            a_init = 0.0 if write_mode == "free" else 0.25
            self.lean_write_a = nn.Parameter(torch.full((1,), a_init, dtype=torch.float32))
            self.lean_write_b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.register_parameter("lean_write_a", None)
            self.register_parameter("lean_write_b", None)

        if write_mode == "error":
            self.lean_err_c = nn.Parameter(torch.full((1,), 0.1, dtype=torch.float32))
        else:
            self.register_parameter("lean_err_c", None)

        # 3. Readout parameters (placed before debias_p so different WRITE modes share READ init).
        if read_mode == "direct":
            self.lean_beta = nn.Parameter(torch.full((1,), 0.1, dtype=torch.float32))
        else:
            self.register_parameter("lean_beta", None)

        if read_mode in ("map", "lag"):
            self.lean_map = nn.Linear(self.dim, self.dim, bias=False)
            with torch.no_grad():
                eye = torch.eye(self.dim, dtype=self.lean_map.weight.dtype)
                noise = torch.randn(self.dim, self.dim, dtype=self.lean_map.weight.dtype) * 0.01
                self.lean_map.weight.copy_(0.10 * eye + noise)
        else:
            self.lean_map = None

        if read_mode == "lag":
            self.lean_lag_k = nn.Parameter(torch.full((_LAG_WINDOW,), 1.0 / 3.0))
        else:
            self.register_parameter("lean_lag_k", None)

        if read_mode == "low":
            bottleneck = self.dim // 4
            self.lean_low_in = nn.Linear(self.dim, bottleneck, bias=False)
            self.lean_low_out = nn.Linear(bottleneck, self.dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.lean_low_in.weight, mean=0.0, std=0.02)
                nn.init.normal_(self.lean_low_out.weight, mean=0.0, std=0.02)
        else:
            self.lean_low_in = None
            self.lean_low_out = None

        # 4. Debias linear predictor Wp(hprev.detach()).
        if write_mode == "debias":
            self.lean_debias_p = nn.Linear(self.dim, self.dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.lean_debias_p.weight, mean=0.0, std=0.02)
        else:
            self.lean_debias_p = None

    def revise(self, u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Compute hidden residual ``delta`` [..., d] from ``u`` [..., d] and ``r`` [..., G]."""
        if not isinstance(u, torch.Tensor) or not u.is_floating_point():
            raise TypeError("u must be a floating-point tensor")
        if not isinstance(r, torch.Tensor) or not r.is_floating_point():
            raise TypeError("r must be a floating-point tensor")
        if u.ndim < 1 or u.shape[-1] != self.dim:
            raise ValueError(f"u must have shape [..., {self.dim}], got {tuple(u.shape)}")
        lead = u.shape[:-1]
        if r.shape != (*lead, self.lean_groups):
            raise ValueError(
                f"r must have shape {(*lead, self.lean_groups)}, got {tuple(r.shape)}"
            )

        u_f = u.float()
        r_f = r.float()
        v = (
            u_f.reshape(*lead, self.lean_groups, self.lean_group_dim) * r_f.unsqueeze(-1)
        ).reshape(*lead, self.dim)

        rmode = self.lean_read
        if rmode == "direct":
            assert self.lean_beta is not None
            return v * self.lean_beta.float()
        if rmode in ("map", "lag"):
            assert self.lean_map is not None
            return self.lean_map(v.to(dtype=self.lean_map.weight.dtype)).float()
        # "low"
        assert self.lean_low_in is not None and self.lean_low_out is not None
        v_in = v.to(dtype=self.lean_low_in.weight.dtype)
        mlp = self.lean_low_out(F.silu(self.lean_low_in(v_in))).float()
        return 0.10 * v + mlp

    def _run(
        self,
        x: torch.Tensor,
        disable: Union[str, Iterable[str]],
        return_traces: bool,
    ):
        disable_set = _to_disable_set(disable)
        self._validate_tokens(x, "x")
        bsz, seq_len = x.shape
        if bsz < 1 or seq_len < 1:
            raise ValueError(
                f"LeanMemory requires non-empty batch and sequence length, got {tuple(x.shape)}"
            )

        h = self.encode(x)  # [B, T, D]
        e = _rms(self.tok_emb(x))  # [B, T, D] FP32

        zero_h = torch.zeros((bsz, 1, self.dim), dtype=h.dtype, device=h.device)
        hprev = torch.cat([zero_h, h[:, :-1, :]], dim=1) if seq_len > 1 else zero_h
        hprev_det = hprev.detach()
        hprev_rms = _rms(hprev_det)  # [B, T, D] FP32 (0 at t=0)

        with torch.no_grad():
            s = (hprev_rms * e.detach()).sum(dim=-1) / math.sqrt(self.dim)  # [B, T] FP32

        wmode = self.lean_write
        if wmode == "sum" or "unweighted" in disable_set or seq_len == 1:
            w = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)
        else:
            assert self.lean_write_a is not None and self.lean_write_b is not None
            w_tail = 2.0 * torch.sigmoid(
                self.lean_write_b.float() - self.lean_write_a.float() * s[:, 1:]
            )
            w = torch.cat(
                [torch.ones((bsz, 1), dtype=torch.float32, device=x.device), w_tail],
                dim=1,
            )

        rawtoken = "rawtoken" in disable_set
        if wmode == "error" and not rawtoken and seq_len > 1:
            assert self.lean_err_c is not None
            vec = e - torch.tanh(self.lean_err_c.float()) * hprev_rms
        elif wmode == "debias" and not rawtoken and seq_len > 1:
            assert self.lean_debias_p is not None
            pred = self.lean_debias_p(
                hprev_det.to(dtype=self.lean_debias_p.weight.dtype)
            ).float()
            vec = e - pred
        else:
            vec = e

        D = w.unsqueeze(-1) * vec  # [B, T, D] FP32
        u = _rms(torch.cumsum(D, dim=1))  # [B, T, D] FP32

        if self.lean_read == "lag":
            assert self.lean_lag_k is not None
            e_pad = F.pad(e, (0, 0, _LAG_WINDOW - 1, 0))
            k_rev = self.lean_lag_k.float().flip(0)
            lag_sum = (e_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)
            gate_in = (h.float() + _rms(lag_sum)) / math.sqrt(2.0)
        else:
            gate_in = h

        r = 2.0 * torch.sigmoid(
            self.lean_w(gate_in.to(dtype=self.lean_w.weight.dtype)).float()
        )  # [B, T, G] FP32

        if "flatgate" in disable_set:
            r = r.mean(dim=-1, keepdim=True).expand_as(r)
        if "rollgate" in disable_set:
            r = torch.roll(r, shifts=1, dims=-1)
        if "exchange" in disable_set:
            u = torch.roll(u, shifts=1, dims=0)

        if "lean" in disable_set:
            delta = torch.zeros((bsz, seq_len, self.dim), dtype=torch.float32, device=h.device)
        else:
            delta = self.revise(u, r)

        # Single tied-vocab projection for the entire model.
        lp = self.lm_head(h + delta.to(dtype=h.dtype)).float().log_softmax(dim=-1)

        if self.parts and "memory" not in disable_set:
            addr_disable = disable_set - _LEAN_LOCAL_DISABLE
            parts = (lp, *self.address(h, x, lp, addr_disable))
        else:
            parts = (lp, None, None)

        if return_traces:
            info: dict[str, Any] = dict(
                h=h,
                u=u,
                r=r,
                delta=delta,
                D=D,
                weight=w,
                similarity=s,
            )
            return parts, info
        return parts

    def predict(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        return self._run(x, disable, return_traces=False)

    def traces(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        """Return (parts, info) where info has h, u, r, delta, D, weight, similarity."""
        return self._run(x, disable, return_traces=True)
