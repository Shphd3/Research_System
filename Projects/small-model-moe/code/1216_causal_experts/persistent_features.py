"""High-dimensional sparse persistent prediction features with learned timescales and gated readout."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .operator_memory import OperatorMemory
    from .salient import _to_disable_set
except ImportError:
    try:
        from operator_memory import OperatorMemory
        from salient import _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_memory import OperatorMemory
        from salient import _to_disable_set

_VALID_WRITES = ("flat", "sig", "post", "gated")
_VALID_MAPS = ("signed", "relu", "abs32", "top32", "abs64")
_VALID_TIMESCALES = ("full", "equal", "multi")
_VALID_ROUTINGS = ("dynamic", "static")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")

_EXPERTS = 4
_RATE_DENOM = 16.0
_EQUAL_INIT_TAU = 64.0
_MULTI_TAU_MIN = 18.0
_MULTI_TAU_MAX = 384.0
_FEAT_RMS_EPS = 1e-6
_MASS_EPS = 1e-30
_OPERATOR_SCALE = 2.0


def _parse_pos_int(token: str, field: str) -> int:
    if not token or not token.isascii() or not token.isdigit() or token.startswith("0"):
        raise ValueError(f"{field} must be a positive integer without leading zeros, got {token!r}")
    return int(token)


def _parse_persist_arm(arm: str) -> tuple[str, str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 8 or parts[0] != "persist":
        raise ValueError(
            "arm must match 'persist_{write}_{map}_{timescale}_{routing}_{W}_{K}_{sub}', "
            f"got {arm!r}"
        )
    _, write_mode, map_mode, timescale, routing, w_str, k_str, sub = parts
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"write must be one of {_VALID_WRITES}, got {write_mode!r}")
    if map_mode not in _VALID_MAPS:
        raise ValueError(f"map must be one of {_VALID_MAPS}, got {map_mode!r}")
    if timescale not in _VALID_TIMESCALES:
        raise ValueError(f"timescale must be one of {_VALID_TIMESCALES}, got {timescale!r}")
    if routing not in _VALID_ROUTINGS:
        raise ValueError(f"routing must be one of {_VALID_ROUTINGS}, got {routing!r}")
    width = _parse_pos_int(w_str, "W")
    if width < 32:
        raise ValueError(f"W must be >= 32, got {width}")
    if map_mode == "abs64" and width < 64:
        raise ValueError(f"W must be >= 64 for map='abs64', got {width}")
    dim_k = _parse_pos_int(k_str, "K")
    if sub not in _VALID_SUBS:
        raise ValueError(f"sub must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, map_mode, timescale, routing, width, dim_k, sub


class PersistentFeatures(OperatorMemory):
    """OperatorMemory variant replacing the KxK bank with W timescale-persistent sparse features.

    Inherits all write-weighting and 4-expert prefix-query machinery from
    ``OperatorMemory('operator_{write}_both_unit_4_{K}_{sub}')`` and removes ``operator_a``
    so there are no idle parameters.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, map_mode, timescale, routing, width, dim_k, sub = _parse_persist_arm(arm)
        super().__init__(
            f"operator_{write_mode}_both_unit_{_EXPERTS}_{dim_k}_{sub}",
            **kw,
        )
        del self.operator_a

        self.arm = arm
        self.persist_write = write_mode
        self.persist_map = map_mode
        self.persist_timescale = timescale
        self.persist_routing = routing
        self.persist_width = width

        self.win = nn.Parameter(torch.empty(width, dim_k))
        self.wout = nn.Parameter(torch.empty(width, dim_k))
        self.route_r = nn.Parameter(torch.empty(_EXPERTS, width))
        with torch.no_grad():
            nn.init.normal_(self.win, mean=0.0, std=1.0 / math.sqrt(dim_k))
            nn.init.normal_(self.wout, mean=0.0, std=0.1 / math.sqrt(width))
            nn.init.normal_(self.route_r, mean=0.0, std=1.0)

        if timescale == "full":
            self.register_parameter("rate_theta", None)
        elif timescale == "equal":
            # rate = 1/64 = sigmoid(theta)/16 => sigmoid(theta) = 1/4 => theta = -ln(3)
            init_theta = math.log(_RATE_DENOM / (_EQUAL_INIT_TAU - _RATE_DENOM))
            self.rate_theta = nn.Parameter(torch.tensor([init_theta], dtype=torch.float32))
        else:  # "multi"
            taus = torch.exp(
                torch.linspace(
                    math.log(_MULTI_TAU_MIN),
                    math.log(_MULTI_TAU_MAX),
                    width,
                    dtype=torch.float32,
                )
            )
            init_theta = torch.log(_RATE_DENOM / (taus - _RATE_DENOM))
            self.rate_theta = nn.Parameter(init_theta)

    def decay_rates(self) -> Optional[torch.Tensor]:
        """Return FP32 per-feature decay rates ``sigmoid(theta)/16`` or ``None`` for ``full``."""
        if self.rate_theta is None:
            return None
        return torch.sigmoid(self.rate_theta.float()) / _RATE_DENOM

    def _apply_map(self, pre: torch.Tensor) -> torch.Tensor:
        mode = self.persist_map
        if mode == "signed":
            return pre
        if mode == "relu":
            return F.relu(pre)
        if mode == "top32":
            pos = F.relu(pre)
            top_idx = torch.topk(pos, k=32, dim=-1).indices
            return torch.zeros_like(pos).scatter(-1, top_idx, pos.gather(-1, top_idx))
        # "abs32" or "abs64": keep top-k by magnitude with original sign.
        k = 32 if mode == "abs32" else 64
        top_idx = torch.topk(pre.abs(), k=k, dim=-1).indices
        return torch.zeros_like(pre).scatter(-1, top_idx, pre.gather(-1, top_idx))

    def build_state(
        self,
        D: torch.Tensor,
        u: torch.Tensor,
        disable_set: Union[str, Iterable[str]] = (),
    ) -> torch.Tensor:
        """Build causal state ``cat([u, RMS(M)])`` of shape ``[B, T, K + W]`` in FP32."""
        if not isinstance(D, torch.Tensor) or D.ndim != 3:
            raise ValueError(f"D must be a 3D tensor [B, T, K], got {type(D).__name__}")
        if not isinstance(u, torch.Tensor) or u.shape != D.shape:
            raise ValueError(f"u must match D shape {tuple(D.shape)}")
        if u.device != D.device:
            raise ValueError(f"u device {u.device} does not match D device {D.device}")
        if D.shape[-1] != self.salient_dim:
            raise ValueError(f"D last dim must be K ({self.salient_dim}), got {D.shape[-1]}")

        dis = _to_disable_set(disable_set)
        bsz, seq_len, _ = D.shape
        width = self.persist_width

        if bsz == 0 or seq_len == 0:
            return torch.empty(
                (bsz, seq_len, self.salient_dim + width),
                dtype=torch.float32,
                device=D.device,
            )

        if "no_features" in dis:
            zeros = torch.zeros((bsz, seq_len, width), dtype=torch.float32, device=D.device)
            return torch.cat([u.float(), zeros], dim=-1)

        pre = F.linear(D.to(dtype=self.win.dtype), self.win).float()  # [B, T, W] FP32
        with torch.autocast(device_type=D.device.type, enabled=False):
            y = self._apply_map(pre)  # [B, T, W] FP32

            if self.persist_timescale == "full" or "no_decay" in dis:
                m_acc = torch.cumsum(y, dim=1)
            else:
                rate = self.decay_rates()
                assert rate is not None
                # Center time index around (T-1)/2 so |s * rate| <= 16 for T <= 512 (bounded FP32).
                s = torch.arange(seq_len, device=D.device, dtype=torch.float32) - 0.5 * float(
                    seq_len - 1
                )
                log_scale = s[:, None] * rate[None, :]  # [T, 1] or [T, W]
                pos_scale = torch.exp(log_scale).unsqueeze(0)
                neg_scale = torch.exp(-log_scale).unsqueeze(0)
                m_acc = torch.cumsum(y * pos_scale, dim=1) * neg_scale

            norm_m = m_acc * torch.rsqrt(
                m_acc.pow(2).mean(dim=-1, keepdim=True) + _FEAT_RMS_EPS
            )
            return torch.cat([u.float(), norm_m], dim=-1)

    def feature_gain(self, r: torch.Tensor) -> torch.Tensor:
        """Compute per-feature readout gain ``g = 2 * sigmoid(q @ R)`` of shape ``[..., W]`` in FP32."""
        if not isinstance(r, torch.Tensor) or r.ndim not in (2, 3):
            raise ValueError(f"r must be a 2D or 3D tensor, got ndim={getattr(r, 'ndim', None)}")
        if r.shape[-1] != self.salient_experts + 1:
            raise ValueError(
                f"r last dim must be {self.salient_experts + 1}, got {r.shape[-1]}"
            )

        with torch.autocast(device_type=r.device.type, enabled=False):
            if self.persist_routing == "static":
                q = torch.full(
                    (*r.shape[:-1], self.salient_experts),
                    1.0 / float(self.salient_experts),
                    dtype=torch.float32,
                    device=r.device,
                )
            else:
                r_exp = r[..., 1:].float()
                mass = r_exp.sum(dim=-1, keepdim=True)
                positive = mass > _MASS_EPS
                safe_mass = torch.where(positive, mass, torch.ones_like(mass))
                uniform = torch.full_like(r_exp, 1.0 / float(self.salient_experts))
                q = torch.where(positive, r_exp / safe_mass, uniform)

            return 2.0 * torch.sigmoid(torch.matmul(q, self.route_r.float()))

    def revise(
        self,
        z: torch.Tensor,
        state: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return revised logits ``z + 2 * (m * (u + (N * g) @ Wout)) @ salient_u.T`` for 2D/3D inputs."""
        if not isinstance(z, torch.Tensor) or z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        dim_k = self.salient_dim
        width = self.persist_width
        if not isinstance(state, torch.Tensor) or state.shape != (*lead, dim_k + width):
            raise ValueError(
                f"state must have shape {(*lead, dim_k + width)}, got {tuple(state.shape)}"
            )
        if not isinstance(r, torch.Tensor) or r.shape != (*lead, self.salient_experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, self.salient_experts + 1)}, got {tuple(r.shape)}"
            )

        u = state[..., :dim_k].float()
        n_feat = state[..., dim_k:].float()
        mass = r[..., 1:].float().sum(dim=-1, keepdim=True)
        g = self.feature_gain(r)  # [*lead, W] FP32

        gated = n_feat * g
        feat_delta = torch.matmul(gated.to(dtype=self.wout.dtype), self.wout).float()  # [*lead, K]
        combined = mass * (u + feat_delta)
        delta = _OPERATOR_SCALE * torch.matmul(
            combined.to(dtype=self.salient_u.dtype),
            self.salient_u.T,
        ).float()
        return z.float() + delta
