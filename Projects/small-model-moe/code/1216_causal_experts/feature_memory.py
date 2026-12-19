"""Sparse high-dimensional in-document feature memory built on top of Study."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .study import Study, _RMS_EPS, _to_disable_set
except ImportError:
    try:
        from study import Study, _RMS_EPS, _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from study import Study, _RMS_EPS, _to_disable_set

_VALID_WRITES = ("post", "select", "count", "sig", "gated", "signp", "gatep")
_VALID_CONDS = ("hidden", "lag", "both", "static")
_VALID_MAPS = ("relu", "top16", "top32", "joint16", "joint32", "signed")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_STUDY_EXPERTS = 4
_LAG_WINDOW = 9
_FEATURE_LOCAL_DISABLE = frozenset(
    {"study", "feature", "flatgate", "rollgate", "flatgain", "rotate", "exchange", "unweighted"}
)


def _rms_norm(v: torch.Tensor) -> torch.Tensor:
    v_f = v.float()
    return v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _parse_feature_arm(arm: str) -> tuple[str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 7 or parts[0] != "feature":
        raise ValueError(
            "arm must match 'feature_{WRITE}_{COND}_{MAP}_{M}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    write_mode, cond_mode, map_mode, m_str, k_str, sub = (
        parts[1],
        parts[2],
        parts[3],
        parts[4],
        parts[5],
        parts[6],
    )
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if cond_mode not in _VALID_CONDS:
        raise ValueError(f"COND must be one of {_VALID_CONDS}, got {cond_mode!r}")
    if map_mode not in _VALID_MAPS:
        raise ValueError(f"MAP must be one of {_VALID_MAPS}, got {map_mode!r}")
    if not m_str.isdigit() or m_str.startswith("0"):
        raise ValueError(f"M must be a positive integer, got {m_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    dim_k = int(k_str)
    if dim_k % _STUDY_EXPERTS != 0:
        raise ValueError(f"K ({dim_k}) must be divisible by {_STUDY_EXPERTS}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, cond_mode, map_mode, int(m_str), dim_k, sub


class FeatureMemory(Study):
    """High-dimensional context-modulated feature expansion on top of Study's K-dim memory.

    Computes Study's base vocabulary coordinate ``v0`` and adds a context-gated feature
    correction ``delta = Dout(scale * features)`` inside the shared ``K``-dim basis so
    only one ``K -> V`` projection ``(v0 + delta) @ U.T`` is performed.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, cond_mode, map_mode, width_m, dim_k, sub = _parse_feature_arm(arm)
        if write_mode in ("post", "select", "count"):
            parent_kind = write_mode
        elif write_mode in ("sig", "signp"):
            parent_kind = "count"
        else:  # "gated", "gatep"
            parent_kind = "post"

        super().__init__(f"study_{parent_kind}_{_STUDY_EXPERTS}_{dim_k}_{sub}", **kw)
        self.arm = arm
        self.feature_write = write_mode
        self.feature_cond = cond_mode
        self.feature_mode = map_mode
        self.feature_width = width_m

        if write_mode in ("sig", "gated", "signp", "gatep"):
            a_init = 0.2 if write_mode in ("signp", "gatep") else 0.0
            self.feature_write_a = nn.Parameter(torch.full((1,), a_init, dtype=torch.float32))
            self.feature_write_b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.register_parameter("feature_write_a", None)
            self.register_parameter("feature_write_b", None)

        # Initialize A (feature_in) and Dout (feature_out) before C so COND='static'
        # shares bit-for-bit identical A and Dout under the same RNG seed.
        self.feature_in = nn.Linear(dim_k, width_m, bias=True)
        with torch.no_grad():
            raw_a = torch.randn(width_m, dim_k)
            norms = raw_a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            self.feature_in.weight.copy_(raw_a / norms)
            self.feature_in.bias.zero_()

        self.feature_out = nn.Linear(width_m, dim_k, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.feature_out.weight, mean=0.0, std=0.02)

        if cond_mode != "static":
            self.feature_cond_proj = nn.Linear(self.dim, width_m, bias=True)
            with torch.no_grad():
                nn.init.normal_(
                    self.feature_cond_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.dim)
                )
                self.feature_cond_proj.bias.zero_()
        else:
            self.feature_cond_proj = None

        if cond_mode in ("lag", "both"):
            self.feature_lag_k = nn.Parameter(torch.full((_LAG_WINDOW,), 1.0 / 3.0))
        else:
            self.register_parameter("feature_lag_k", None)

    def _build_context_and_gain(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        bsz, seq_len = x.shape
        cond = self.feature_cond
        if cond == "static":
            gain = torch.ones(
                (bsz, seq_len, self.feature_width), dtype=torch.float32, device=x.device
            )
            return None, gain

        if cond == "hidden":
            context = h.float()
        else:
            assert self.feature_lag_k is not None
            emb = self.tok_emb(x).float()  # [B, T, D]
            emb_pad = F.pad(emb, (0, 0, _LAG_WINDOW - 1, 0))  # [B, T + 8, D]
            k_rev = self.feature_lag_k.float().flip(0)
            lag_sum = (emb_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)
            lag_ctx = _rms_norm(lag_sum)
            if cond == "lag":
                context = lag_ctx
            else:  # "both"
                context = (lag_ctx + h.float()) / math.sqrt(2.0)

        assert self.feature_cond_proj is not None
        proj_dtype = self.feature_cond_proj.weight.dtype
        gain = 2.0 * torch.sigmoid(
            self.feature_cond_proj(context.to(dtype=proj_dtype)).float()
        )
        return context, gain

    def correction(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        gain: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(v0 + delta, features, pre)`` in the shared K-dim coordinate space.

        Supports 2D ``[B, ...]`` and 3D ``[B, T, ...]`` inputs and intervention flags
        ``feature``, ``flatgate``, ``rollgate``, ``flatgain``, ``rotate``, ``exchange``.
        ``features`` is the weighted (pre-scale) activation fed to ``Dout``.
        """
        disable_set = _to_disable_set(disable)
        if u.ndim < 2 or u.shape[-1] != self.study_dim:
            raise ValueError(
                f"u must have shape [..., {self.study_dim}], got {tuple(u.shape)}"
            )
        lead = u.shape[:-1]
        if r.shape != (*lead, self.study_experts):
            raise ValueError(
                f"r must have shape {(*lead, self.study_experts)}, got {tuple(r.shape)}"
            )
        if gain.shape != (*lead, self.feature_width):
            raise ValueError(
                f"gain must have shape {(*lead, self.feature_width)}, got {tuple(gain.shape)}"
            )

        u_f = u.float()
        r_f = r.float()
        gain_f = gain.float()

        if "flatgate" in disable_set:
            r_f = r_f.mean(dim=-1, keepdim=True).expand_as(r_f)
        if "rollgate" in disable_set:
            r_f = torch.roll(r_f, shifts=1, dims=-1)
        if "exchange" in disable_set:
            u_f = torch.roll(u_f, shifts=1, dims=0)
        if "flatgain" in disable_set:
            gain_f = gain_f.mean(dim=-1, keepdim=True).expand_as(gain_f)
        if "rotate" in disable_set:
            gain_f = torch.roll(gain_f, shifts=1, dims=-1)

        v0 = (
            u_f.reshape(*lead, self.study_experts, self.study_group_dim) * r_f.unsqueeze(-1)
        ).reshape(*lead, self.study_dim)

        pre = self.feature_in(u_f.to(dtype=self.feature_in.weight.dtype)).float()

        if "feature" in disable_set:
            features = torch.zeros_like(pre)
            return v0, features, pre

        mode = self.feature_mode
        width_m = self.feature_width
        scale = 1.0

        if mode == "relu":
            features = F.relu(pre) * gain_f
        elif mode == "signed":
            features = pre * gain_f
        elif mode in ("top16", "top32"):
            k_eff = min(16 if mode == "top16" else 32, width_m)
            act = F.relu(pre)
            if k_eff < width_m:
                top_val, top_idx = torch.topk(act, k=k_eff, dim=-1)
                act = torch.zeros_like(act).scatter(-1, top_idx, top_val)
            features = act * gain_f
            scale = math.sqrt(width_m / k_eff)
        else:  # "joint16", "joint32"
            k_eff = min(16 if mode == "joint16" else 32, width_m)
            weighted = F.relu(pre) * gain_f
            if k_eff < width_m:
                top_val, top_idx = torch.topk(weighted, k=k_eff, dim=-1)
                features = torch.zeros_like(weighted).scatter(-1, top_idx, top_val)
            else:
                features = weighted
            scale = math.sqrt(width_m / k_eff)

        delta = (
            scale * self.feature_out(features.to(dtype=self.feature_out.weight.dtype)).float()
        )
        return v0 + delta, features, pre

    def _run(
        self,
        x: torch.Tensor,
        disable: Union[str, Iterable[str]],
        return_traces: bool,
    ):
        disable_set = _to_disable_set(disable)
        h = self.encode(x)
        z = self.lm_head(h).float()
        lp = z.log_softmax(dim=-1)

        if self.parts and "memory" not in disable_set:
            addr_disable = disable_set - _FEATURE_LOCAL_DISABLE
            common = (lp, *self.address(h, x, lp, addr_disable))
        else:
            common = (lp, None, None)

        bsz, seq_len = x.shape
        if "study" in disable_set or bsz == 0 or seq_len == 0:
            if return_traces:
                return common, common, dict(
                    r=None,
                    u=None,
                    D=None,
                    gamma=None,
                    strength=None,
                    features=None,
                    gain=None,
                    pre=None,
                    context=None,
                )
            return common

        wmode = self.feature_write
        u_x = F.embedding(x, self.study_u).float()  # [B, T, K] FP32
        gamma: Optional[torch.Tensor] = None
        strength: Optional[torch.Tensor] = None

        if wmode == "count":
            D = u_x
        elif wmode in ("post", "select"):
            gamma = self._public_posterior(common, x)
            if seq_len == 1:
                D = u_x
            else:
                p_prev = lp[:, :-1, :].detach().exp()
                expected = torch.matmul(
                    p_prev.to(dtype=self.study_u.dtype), self.study_u
                ).float()
                err = u_x[:, 1:, :] - expected
                if wmode == "select":
                    with torch.no_grad():
                        prev = lp[:, :-1, :].detach()
                        observed = prev.gather(-1, x[:, 1:, None])
                        excess = (p_prev * prev).sum(-1, keepdim=True) - observed
                    strength = (
                        self.write_slope * (excess - self.write_threshold)
                    ).sigmoid()
                    if "unweighted" in disable_set:
                        strength = torch.ones_like(strength)
                    err = (
                        err.unflatten(-1, (self.study_experts, self.study_group_dim))
                        * strength.unsqueeze(-1)
                    ).flatten(-2)
                err = gamma[:, 1:].unsqueeze(-1) * err
                D = torch.cat([u_x[:, :1, :], err], dim=1)
        elif wmode in ("sig", "signp"):
            assert self.feature_write_a is not None and self.feature_write_b is not None
            if seq_len == 1:
                excess = torch.zeros((bsz, 1), dtype=torch.float32, device=x.device)
            else:
                with torch.no_grad():
                    prev = lp[:, :-1, :].detach()
                    p_prev = prev.exp()
                    observed = prev.gather(-1, x[:, 1:, None]).squeeze(-1)
                    excess_tail = (p_prev * prev).sum(-1) - observed
                    excess = torch.cat(
                        [
                            torch.zeros((bsz, 1), dtype=torch.float32, device=x.device),
                            excess_tail,
                        ],
                        dim=1,
                    )
            w = 2.0 * torch.sigmoid(
                4.0 * (self.feature_write_a.float() * excess + self.feature_write_b.float())
            )
            if "unweighted" in disable_set:
                w = torch.ones_like(w)
            strength = w
            D = w.unsqueeze(-1) * u_x
        else:  # "gated", "gatep"
            assert self.feature_write_a is not None and self.feature_write_b is not None
            gamma = self._public_posterior(common, x)
            if seq_len == 1:
                D = u_x
            else:
                with torch.no_grad():
                    prev = lp[:, :-1, :].detach()
                    p_prev = prev.exp()
                    observed = prev.gather(-1, x[:, 1:, None]).squeeze(-1)
                    excess_tail = (p_prev * prev).sum(-1) - observed
                expected = torch.matmul(
                    p_prev.to(dtype=self.study_u.dtype), self.study_u
                ).float()
                err = u_x[:, 1:, :] - expected
                sig_tail = 2.0 * torch.sigmoid(
                    4.0
                    * (
                        self.feature_write_a.float() * excess_tail
                        + self.feature_write_b.float()
                    )
                )
                if "unweighted" in disable_set:
                    sig_tail = torch.ones_like(sig_tail)
                strength = sig_tail
                D = torch.cat(
                    [u_x[:, :1, :], (gamma[:, 1:] * sig_tail).unsqueeze(-1) * err],
                    dim=1,
                )

        S = torch.cumsum(D, dim=1)
        u = _rms_norm(S)
        r = 2.0 * torch.sigmoid(self.study_w(h).float())
        context, gain = self._build_context_and_gain(x, h)

        # Apply trace-visible interventions once before correction().
        if "flatgate" in disable_set:
            r = r.mean(dim=-1, keepdim=True).expand_as(r)
        if "rollgate" in disable_set:
            r = torch.roll(r, shifts=1, dims=-1)
        if "exchange" in disable_set:
            u = torch.roll(u, shifts=1, dims=0)
        if "flatgain" in disable_set:
            gain = gain.mean(dim=-1, keepdim=True).expand_as(gain)
        if "rotate" in disable_set:
            gain = torch.roll(gain, shifts=1, dims=-1)

        corr_disable = ("feature",) if "feature" in disable_set else ()
        v_total, features, pre = self.correction(u, r, gain, disable=corr_disable)
        vocab_delta = torch.matmul(
            v_total.to(dtype=self.study_u.dtype), self.study_u.T
        ).float()
        lp_prime = (z + vocab_delta).log_softmax(dim=-1)
        revised = (lp_prime, common[1], common[2])

        if return_traces:
            info: dict[str, Any] = dict(
                r=r,
                u=u,
                D=D,
                gamma=gamma,
                strength=strength,
                features=features,
                gain=gain,
                pre=pre,
                context=context,
            )
            return common, revised, info
        return revised
