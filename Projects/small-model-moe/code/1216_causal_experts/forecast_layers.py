"""Causal forecast-residual grouped MoE mixin on top of GroupedLayers.

Predicts per-group zero-mean routing scores from lagged past FFN inputs (or same-step
for ``d0`` equal-parameter control), splits/combines forecast ``f`` and centered router
signal ``s`` into primary (``P``) and complementary (``C``) routing scores, and tracks
per-layer normalized forecast MSE in ``self.forecast_aux`` during training ``encode()``.

Zero-initialization boundary note:
At initialization ``intra_forecasters`` weights are all zero, so ``f = 0``. For modes
``split``, ``assist``, ``innov``, ``sum``, and ``reserve``, this yields ``P = C = s``
everywhere and matches ``GroupedLayers(..., style="top")`` (up to any exact-logit ties).
For ``prior`` (``P = f``, ``C = s - f`` on ``t >= lag``), positions ``t < lag`` use
``P = C = s`` (matching ``top``), whereas ``t >= lag`` have all-zero ``P = 0`` (ties
broken by ``bal`` bias or lowest expert index) paired with ``C = s`` for the second slot.
"""
from __future__ import annotations

import re
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .fair_layers import _NUM_EXPERTS, _TOP_K
    from .grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES
except ImportError:
    try:
        from fair_layers import _NUM_EXPERTS, _TOP_K
        from grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from fair_layers import _NUM_EXPERTS, _TOP_K
        from grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES

_FORECAST_STYLE_RE = re.compile(
    r"fc(split|assist|prior|innov|sum|reserve)d(0|1|4)c(0|1|10|100)"
)
_ERROR_DENOM_MIN = 0.01


def parse_forecast_style(style: str) -> tuple[str, int, float]:
    """Parse ``fc{mode}d{lag}c{coef}`` into ``(mode, lag, coef_float)`` or raise ``ValueError``."""
    if not isinstance(style, str):
        raise ValueError(f"style must be a str, got {style!r}")
    match = _FORECAST_STYLE_RE.fullmatch(style)
    if match is None:
        raise ValueError(
            "style must match fc(split|assist|prior|innov|sum|reserve)d(0|1|4)c(0|1|10|100), "
            f"got {style!r}"
        )
    mode = match.group(1)
    lag = int(match.group(2))
    coef = int(match.group(3)) / 100.0
    return mode, lag, coef


class ForecastLayers(GroupedLayers):
    """Grouped MoE mixin combining causal lagged score forecasts with residual secondary routing.

    Placed first in multiple inheritance (e.g. ``class M(ForecastLayers, Predictor)``) and
    configured via ``install_forecast(groups, style, feature, balance, weight)``.
    Inherits ``GroupedLayers`` FFN execution, base-logit ``aux``, per-group ``bal`` bias,
    ``intra_counts``, ``fair_watch``/``fair_trace``, and eval-only ``fair_override``.
    """

    def install_forecast(
        self,
        groups: int = 8,
        style: str = "fcsplitd1c10",
        feature: str = "plain",
        balance: str = "bal",
        weight: str = "soft",
    ) -> ForecastLayers:
        if getattr(self, "_fair_installed", False):
            raise RuntimeError(
                "install_forecast()/install_grouped()/install_fair() has already been called on this module"
            )
        if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
            raise ValueError(f"groups must be a positive int, got {groups!r}")
        mode, lag, coef = parse_forecast_style(style)
        if feature != "plain":
            raise ValueError(f"ForecastLayers only supports feature='plain', got {feature!r}")
        if weight != "soft":
            raise ValueError(f"ForecastLayers only supports weight='soft', got {weight!r}")
        if balance not in _VALID_GROUPED_BALANCES:
            raise ValueError(f"balance must be one of {_VALID_GROUPED_BALANCES}, got {balance!r}")

        # Install grouped base with style="top" first to preserve baseline RNG init order & state_dict.
        self.install_grouped(
            groups=groups,
            style="top",
            feature="plain",
            balance=balance,
            weight="soft",
        )

        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        num_moe = len(self.intra_layers)
        out_dim = _NUM_EXPERTS * groups

        forecasters = nn.ModuleList(
            [nn.Linear(self.dim, out_dim, bias=False) for _ in range(num_moe)]
        )
        with torch.no_grad():
            for fc in forecasters:
                fc.weight.zero_()
        self.intra_forecasters = forecasters.to(device=device, dtype=dtype)

        self.forecast_style: str = style
        self.forecast_mode: str = mode
        self.forecast_lag: int = lag
        self.forecast_coef: float = coef
        self.forecast_aux: Optional[torch.Tensor] = None
        self._forecast_collecting: bool = False
        self._forecast_errors: list[torch.Tensor] = []
        self._forecast_installed: bool = True
        return self

    def _check_forecast_ready(self, moe_idx: int) -> None:
        if not getattr(self, "_forecast_installed", False):
            raise RuntimeError("install_forecast() must be called on ForecastLayers before routing")
        if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
            raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
        if not (0 <= moe_idx < len(self.intra_layers)):
            raise IndexError(
                f"moe_idx {moe_idx} out of range [0, {len(self.intra_layers) - 1}]"
            )

    def _compute_forecast_route(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Compute FP32 forecast routing outputs and per-layer prediction error."""
        self._check_forecast_ready(moe_idx)

        bsz, seq_len = key.shape[:2]
        groups = self.fair_groups
        mode = self.forecast_mode
        lag = self.forecast_lag

        with torch.autocast(device_type=key.device.type, enabled=False):
            key_f = key.float()
            router = self.intra_routers[moe_idx]
            logits = F.linear(key_f, router.weight.float()).reshape(
                bsz, seq_len, groups, _NUM_EXPERTS
            )
            signal = logits - logits.mean(dim=-1, keepdim=True)

            forecaster = self.intra_forecasters[moe_idx]
            raw_f = F.linear(key_f, forecaster.weight.float()).reshape(
                bsz, seq_len, groups, _NUM_EXPERTS
            )
            raw_f = raw_f - raw_f.mean(dim=-1, keepdim=True)

            if lag == 0:
                forecast = raw_f
            elif seq_len <= lag:
                forecast = torch.zeros_like(raw_f)
            else:
                pad = torch.zeros(
                    (bsz, lag, groups, _NUM_EXPERTS),
                    dtype=raw_f.dtype,
                    device=raw_f.device,
                )
                forecast = torch.cat([pad, raw_f[:, :-lag, :, :]], dim=1)

            if bsz == 0 or seq_len <= lag:
                error = raw_f.sum() * 0.0
            else:
                f_valid = forecast[:, lag:, :, :]
                s_target = signal[:, lag:, :, :].detach()
                num = (f_valid - s_target).pow(2).mean()
                den = s_target.pow(2).mean().clamp_min(_ERROR_DENOM_MIN)
                error = num / den

            if mode == "split":
                p_score = signal + forecast
                c_score = signal - forecast
            elif mode == "assist":
                p_score = signal
                c_score = signal - forecast
            elif mode == "prior":
                c_score = signal - forecast
                if lag == 0:
                    p_score = forecast
                elif seq_len <= lag:
                    p_score = signal
                else:
                    p_score = torch.cat([signal[:, :lag], forecast[:, lag:]], dim=1)
            elif mode == "innov":
                p_score = signal - forecast
                c_score = p_score
            elif mode == "sum":
                p_score = signal + forecast
                c_score = p_score
            else:  # "reserve"
                p_score = signal + forecast
                c_score = signal

            bias = self.intra_bias[moe_idx].float() if self.fair_balance == "bal" else None

            if mode in ("innov", "sum"):
                sel_scores = p_score + bias if bias is not None else p_score
                top2_idx = torch.topk(sel_scores, k=_TOP_K, dim=-1).indices  # [B, T, G, 2]
                primary_idx = top2_idx[..., :1]
                secondary_idx = top2_idx[..., 1:2]
                top2_raw = p_score.gather(-1, top2_idx)
            else:
                p_sel = p_score + bias if bias is not None else p_score
                c_sel = c_score + bias if bias is not None else c_score
                primary_idx = p_sel.argmax(dim=-1, keepdim=True)  # [B, T, G, 1]
                is_primary = torch.zeros_like(logits, dtype=torch.bool).scatter(
                    -1, primary_idx, True
                )
                secondary_idx = c_sel.masked_fill(is_primary, float("-inf")).argmax(
                    dim=-1, keepdim=True
                )
                top2_idx = torch.cat([primary_idx, secondary_idx], dim=-1)  # [B, T, G, 2]
                p_raw = p_score.gather(-1, primary_idx)
                c_raw = c_score.gather(-1, secondary_idx)
                top2_raw = torch.cat([p_raw, c_raw], dim=-1)

            selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)
            top2_weights = torch.softmax(top2_raw, dim=-1)
            gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)

            return dict(
                gate=gate,
                mask=selected,
                logits=logits,
                forecast=forecast,
                signal=signal,
                primary=primary_idx.squeeze(-1),
                secondary=secondary_idx.squeeze(-1),
                error=error,
            )

    def _route_detailed(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 gate [B, T, G, 4], boolean mask [B, T, G, 4], and base logits [B, T, G, 4]."""
        info = self._compute_forecast_route(key, moe_idx)
        if self._forecast_collecting:
            self._forecast_errors.append(info["error"])
        return info["gate"], info["mask"], info["logits"]

    def route_diagnostics(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Inspect forecast routing details without recording into ``self.forecast_aux``."""
        return self._compute_forecast_route(key, moe_idx)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_fair_installed", False):
            return super().encode(x)

        self.forecast_aux = None
        self._forecast_errors = []
        self._forecast_collecting = self.training
        try:
            out = super().encode(x)
            if self._forecast_collecting and self._forecast_errors:
                self.forecast_aux = torch.stack(self._forecast_errors).mean()
            return out
        finally:
            self._forecast_collecting = False
            self._forecast_errors = []
