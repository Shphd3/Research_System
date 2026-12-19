"""Two-stage decision MoE mixin: select primary expert, then refine secondary choice from computed features.

Inherits ``GroupedLayers`` encoding, base-logit ``aux``, per-group ``bal`` bias,
``intra_counts``, ``fair_trace`` / ``fair_watch``, and eval-only ``fair_override``
while replacing ``_grouped_moe_ffn`` and ``_route_detailed`` / ``route`` so both
FFN execution and direct routing calls always use the two-stage decision policy.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .fair_layers import _NUM_EXPERTS, _SPARSE_K, _TOP_K, _rms_norm
    from .grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES
    from .model import SwiGLU
except ImportError:
    try:
        from fair_layers import _NUM_EXPERTS, _SPARSE_K, _TOP_K, _rms_norm
        from grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES
        from model import SwiGLU
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from fair_layers import _NUM_EXPERTS, _SPARSE_K, _TOP_K, _rms_norm
        from grouped_layers import GroupedLayers, _VALID_GROUPED_BALANCES
        from model import SwiGLU

_VALID_DECISION_BASES = (
    "refine",
    "refinedetach",
    "refineabs",
    "refinetop",
    "direct",
    "first",
)
_ST_SUFFIXES: tuple[tuple[str, float], ...] = (
    ("st100", 1.0),
    ("st25", 0.25),
)


def parse_decision_style(style: str) -> tuple[str, float]:
    """Parse ``style`` into ``(base_style, st_alpha)`` or raise ``ValueError``."""
    if not isinstance(style, str):
        raise ValueError(f"style must be a str, got {style!r}")
    base = style
    alpha = 0.0
    for suffix, val in _ST_SUFFIXES:
        if style.endswith(suffix):
            base = style[: -len(suffix)]
            alpha = val
            break
    if base not in _VALID_DECISION_BASES:
        raise ValueError(
            f"style base must be one of {_VALID_DECISION_BASES} with optional suffix "
            f"'st25'/'st100', got {style!r}"
        )
    return base, alpha


def _direct_feature(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Build equal-parameter control feature ``concat(x, silu(x), ...)[:target_dim]`` in FP32."""
    x_f = x.float()
    pair = torch.cat([x_f, F.silu(x_f)], dim=-1)
    width = pair.shape[-1]
    if width >= target_dim:
        return pair[..., :target_dim]
    reps = (target_dim + width - 1) // width
    return pair.repeat(*([1] * (x_f.ndim - 1)), reps)[..., :target_dim]


def _topk_sparse_abs(z_f: torch.Tensor, k_max: int = _SPARSE_K) -> torch.Tensor:
    """Keep signed values of the ``min(k_max, dim)`` largest-magnitude coordinates."""
    dim = z_f.shape[-1]
    k_top = min(k_max, dim)
    if k_top >= dim:
        return z_f
    top_idx = torch.topk(z_f.abs(), k=k_top, dim=-1).indices
    return torch.zeros_like(z_f).scatter(-1, top_idx, z_f.gather(-1, top_idx))


def _topk_sparse_relu(z_f: torch.Tensor, k_max: int = _SPARSE_K) -> torch.Tensor:
    """Keep the ``min(k_max, dim)`` largest ReLU coordinates."""
    z_pos = F.relu(z_f)
    dim = z_pos.shape[-1]
    k_top = min(k_max, dim)
    if k_top >= dim:
        return z_pos
    top_idx = torch.topk(z_pos, k=k_top, dim=-1).indices
    return torch.zeros_like(z_pos).scatter(-1, top_idx, z_pos.gather(-1, top_idx))


class DecisionLayers(GroupedLayers):
    """Grouped MoE mixin that selects a primary expert first, then refines the second choice.

    Places ``DecisionLayers`` first in multiple inheritance (e.g.
    ``class M(DecisionLayers, Predictor)``) and calls ``install_decision(...)``.
    Maintains ``self.fair_style = "top"`` and ``self.decision_style = style`` so
    ``GroupedLayers.encode`` handles base-logit ``aux``, per-group ``bal`` bias,
    ``intra_counts``, ``fair_trace``, and eval-only ``fair_override`` identically.

    Interfaces:
    - ``install_decision(groups, style, feature, balance, weight)``: installs grouped
      ``top`` base parameters first (preserving RNG draw order) and adds zero-init
      bias-free ``intra_refiners`` (``H/2 -> 4G``) for all styles except ``first*``.
    - ``_grouped_moe_ffn(ffn, x_in, key, moe_idx)``: computes SwiGLU pre-``w_down``
      activations once, evaluates two-stage decision routing, applies optional eval
      ``fair_override``, and projects via ``w_down`` with the original grouped layout.
    - ``_route_detailed(key, moe_idx, hid01=None, hid23=None)`` and ``route(key, moe_idx)``:
      recomputes layer SwiGLU intermediates from ``key`` (plain input) when not supplied,
      preventing external callers from silently falling back to single-stage ``top``.
    - ``route_diagnostics(key, moe_idx, hid01=None, hid23=None)``: returns a dict with
      ``gate``, ``mask``, ``logits``, ``primary``, ``secondary``, ``delta``, and ``changed``.
    """

    def install_decision(
        self,
        groups: int = 8,
        style: str = "refine",
        feature: str = "plain",
        balance: str = "bal",
        weight: str = "soft",
    ) -> DecisionLayers:
        if getattr(self, "_fair_installed", False):
            raise RuntimeError(
                "install_decision()/install_grouped()/install_fair() has already been called on this module"
            )
        if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
            raise ValueError(f"groups must be a positive int, got {groups!r}")
        base_style, alpha = parse_decision_style(style)
        if feature != "plain":
            raise ValueError(f"DecisionLayers only supports feature='plain', got {feature!r}")
        if weight != "soft":
            raise ValueError(f"DecisionLayers only supports weight='soft', got {weight!r}")
        if balance not in _VALID_GROUPED_BALANCES:
            raise ValueError(f"balance must be one of {_VALID_GROUPED_BALANCES}, got {balance!r}")

        # Install grouped base with style="top" first to preserve exact RNG init order.
        self.install_grouped(
            groups=groups,
            style="top",
            feature="plain",
            balance=balance,
            weight="soft",
        )

        self.decision_style: str = style
        self.decision_base: str = base_style
        self.decision_st_alpha: float = alpha

        if base_style == "first":
            self.intra_refiners: Optional[nn.ModuleList] = None
        else:
            device = self.tok_emb.weight.device
            dtype = self.tok_emb.weight.dtype
            out_dim = _NUM_EXPERTS * groups
            refiners = nn.ModuleList(
                [
                    nn.Linear(self.blocks[layer_idx].ffn.hidden_dim // 2, out_dim, bias=False)
                    for layer_idx in self.intra_layers
                ]
            )
            with torch.no_grad():
                for refiner in refiners:
                    refiner.weight.zero_()
            self.intra_refiners = refiners.to(device=device, dtype=dtype)

        self._decision_installed = True
        return self

    def _check_decision_ready(self, moe_idx: int) -> None:
        if not getattr(self, "_decision_installed", False):
            raise RuntimeError("install_decision() must be called on DecisionLayers before routing")
        if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
            raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
        if not (0 <= moe_idx < len(self.intra_layers)):
            raise IndexError(
                f"moe_idx {moe_idx} out of range [0, {len(self.intra_layers) - 1}]"
            )

    def _compute_ffn_intermediates(
        self,
        ffn: SwiGLU,
        extra_ffn: SwiGLU,
        x_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute pre-w_down SwiGLU activations for experts (0, 1) and (2, 3) once."""
        hid01 = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)
        hid23 = F.silu(extra_ffn.w_gate(x_in)) * extra_ffn.w_up(x_in)
        return hid01, hid23

    def _needs_ffn_intermediates(self) -> bool:
        return self.decision_base in ("refine", "refinedetach", "refineabs", "refinetop")

    def _extract_refiner_input(
        self,
        key: torch.Tensor,
        primary_idx: torch.Tensor,
        groups: int,
        half_h: int,
        unit_dim: int,
        hid01: Optional[torch.Tensor],
        hid23: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build FP32 refiner feature tensor [B, T, H/2] according to ``self.decision_base``."""
        base = self.decision_base
        if base == "direct":
            return _direct_feature(key, half_h)

        assert hid01 is not None and hid23 is not None
        bsz, seq_len = key.shape[:2]
        # View pre-down SwiGLU activations as [B, T, G, 4, H / (2G)] without recomputing.
        h01_g = hid01.reshape(bsz, seq_len, 2, groups, unit_dim).transpose(2, 3)
        h23_g = hid23.reshape(bsz, seq_len, 2, groups, unit_dim).transpose(2, 3)
        all_hid = torch.cat([h01_g, h23_g], dim=3)  # [B, T, G, 4, unit_dim]

        gather_idx = primary_idx.unsqueeze(-1).expand(bsz, seq_len, groups, 1, unit_dim)
        z = all_hid.gather(dim=3, index=gather_idx).squeeze(3).reshape(bsz, seq_len, half_h)
        if base == "refinedetach":
            z = z.detach()
        z_f = z.float()
        if base == "refineabs":
            return _topk_sparse_abs(z_f, _SPARSE_K)
        if base == "refinetop":
            return _topk_sparse_relu(z_f, _SPARSE_K)
        return z_f

    def _compute_decision_route(
        self,
        key: torch.Tensor,
        moe_idx: int,
        hid01: Optional[torch.Tensor] = None,
        hid23: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Run two-stage decision routing and return full FP32 routing outputs/diagnostics."""
        self._check_decision_ready(moe_idx)

        bsz, seq_len = key.shape[:2]
        groups = self.fair_groups
        layer_idx = self.intra_layers[moe_idx]
        ffn = self.blocks[layer_idx].ffn
        half_h = ffn.hidden_dim // 2
        unit_dim = half_h // groups

        # Recompute SwiGLU intermediates under the caller's active autocast context when
        # route()/_route_detailed() is called externally with only plain key.
        if self._needs_ffn_intermediates() and (hid01 is None or hid23 is None):
            hid01, hid23 = self._compute_ffn_intermediates(
                ffn, self.intra_extra_ffns[moe_idx], key
            )

        with torch.autocast(device_type=key.device.type, enabled=False):
            router = self.intra_routers[moe_idx]
            logits = F.linear(key.float(), router.weight.float()).reshape(
                bsz, seq_len, groups, _NUM_EXPERTS
            )
            bias = self.intra_bias[moe_idx].float() if self.fair_balance == "bal" else None
            sel_scores = logits + bias if bias is not None else logits

            base_top2 = torch.topk(sel_scores, k=_TOP_K, dim=-1).indices  # [B, T, G, 2]
            primary_idx = base_top2[..., :1]  # [B, T, G, 1]
            base_second = base_top2[..., 1]   # [B, T, G]

            if self.decision_base == "first":
                secondary_idx = base_top2[..., 1:2]
                delta = torch.zeros_like(logits)
                top2_idx = base_top2
                top2_raw = logits.gather(-1, top2_idx)
            else:
                assert self.intra_refiners is not None
                z_feat = self._extract_refiner_input(
                    key, primary_idx, groups, half_h, unit_dim, hid01, hid23
                )
                z_norm = _rms_norm(z_feat)  # FP32 RMS normalization with _RMS_EPS
                refiner = self.intra_refiners[moe_idx]
                delta = F.linear(z_norm, refiner.weight.float()).reshape(
                    bsz, seq_len, groups, _NUM_EXPERTS
                )

                refined_logits = logits + delta
                refined_scores = refined_logits + bias if bias is not None else refined_logits
                is_primary = torch.zeros_like(logits, dtype=torch.bool).scatter(
                    -1, primary_idx, True
                )
                secondary_idx = refined_scores.masked_fill(is_primary, float("-inf")).argmax(
                    dim=-1, keepdim=True
                )
                top2_idx = torch.cat([primary_idx, secondary_idx], dim=-1)  # [B, T, G, 2]
                l_p = logits.gather(-1, primary_idx)
                ld_c = refined_logits.gather(-1, secondary_idx)
                top2_raw = torch.cat([l_p, ld_c], dim=-1)

            selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)
            top2_weights = torch.softmax(top2_raw, dim=-1)
            gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)

            if self.training and self.decision_st_alpha != 0.0:
                probs = torch.softmax(logits, dim=-1)
                gate = gate + self.decision_st_alpha * (probs - probs.detach())

            secondary = secondary_idx.squeeze(-1)
            return dict(
                gate=gate,
                mask=selected,
                logits=logits,
                primary=primary_idx.squeeze(-1),
                secondary=secondary,
                delta=delta,
                changed=secondary.ne(base_second),
            )

    def _route_detailed(
        self,
        key: torch.Tensor,
        moe_idx: int,
        hid01: Optional[torch.Tensor] = None,
        hid23: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 gate [B, T, G, 4], boolean mask [B, T, G, 4], and base logits [B, T, G, 4]."""
        info = self._compute_decision_route(key, moe_idx, hid01=hid01, hid23=hid23)
        return info["gate"], info["mask"], info["logits"]

    def route(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 decision gate [B, T, G, 4] and boolean mask [B, T, G, 4]."""
        gate, selected, _ = self._route_detailed(key, moe_idx)
        return gate, selected

    def route_diagnostics(
        self,
        key: torch.Tensor,
        moe_idx: int,
        hid01: Optional[torch.Tensor] = None,
        hid23: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return full decision routing diagnostics (gate, mask, logits, primary, secondary, delta, changed)."""
        return self._compute_decision_route(key, moe_idx, hid01=hid01, hid23=hid23)

    def _grouped_moe_ffn(
        self,
        ffn: SwiGLU,
        x_in: torch.Tensor,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._check_decision_ready(moe_idx)

        bsz, seq_len, _ = x_in.shape
        groups = self.fair_groups
        extra_ffn = self.intra_extra_ffns[moe_idx]
        hidden_dim = ffn.hidden_dim
        unit_dim = hidden_dim // (2 * groups)

        # Compute pre-w_down SwiGLU intermediates once and reuse for both routing and w_down.
        hid01, hid23 = self._compute_ffn_intermediates(ffn, extra_ffn, x_in)
        gate, selected, logits = self._route_detailed(key, moe_idx, hid01=hid01, hid23=hid23)

        if self.fair_override is not None:
            if self.training:
                raise RuntimeError("fair_override is only allowed in eval mode")
            if not callable(self.fair_override):
                raise TypeError("fair_override must be callable or None")
            overridden = self.fair_override(moe_idx, key, logits, gate)
            if not isinstance(overridden, torch.Tensor) or overridden.shape != gate.shape:
                raise ValueError(
                    f"fair_override must return a Tensor of shape {tuple(gate.shape)}"
                )
            gate = overridden.to(device=logits.device, dtype=torch.float32)

        w01 = gate[..., :2].transpose(-2, -1).to(dtype=hid01.dtype).unsqueeze(-1)
        weighted01 = hid01.reshape(bsz, seq_len, 2, groups, unit_dim) * w01
        out01 = ffn.w_down(weighted01.reshape(bsz, seq_len, hidden_dim))

        w23 = gate[..., 2:].transpose(-2, -1).to(dtype=hid23.dtype).unsqueeze(-1)
        weighted23 = hid23.reshape(bsz, seq_len, 2, groups, unit_dim) * w23
        out23 = extra_ffn.w_down(weighted23.reshape(bsz, seq_len, hidden_dim))

        return out01 + out23, gate, selected, logits
