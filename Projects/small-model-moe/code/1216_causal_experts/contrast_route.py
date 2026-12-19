"""Autonomous routing with common transform plus signed/normalized contrast residuals."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

_VALID_MODES: tuple[str, ...] = ("sphere", "temp", "normsoft", "tanh", "linear")
_VALID_SCALES: tuple[str, ...] = ("25", "50", "100", "150", "200")
_VALID_FLOORS: tuple[str, ...] = ("5", "25", "100")

_INNOVATION_IMPORT_ERROR: Optional[ImportError] = None
Innovation = None
parse_innovation = None
_LAG_WINDOW: int = 9
_VALID_SUBS: tuple[str, ...] = ("dense", "gridpast1", "gridpast")


def _load_innovation_deps() -> None:
    """Import real Innovation/OperatorMemory/Queries dependencies if available."""
    global Innovation, parse_innovation, _LAG_WINDOW, _VALID_SUBS, _INNOVATION_IMPORT_ERROR
    import sys
    from pathlib import Path

    module_dir = str(Path(__file__).resolve().parent)
    try:
        from innovation import (
            Innovation as _Innovation,
            parse_innovation as _parse_innovation,
        )
        from operator_memory import _VALID_SUBS as _SUBS
        from queries import _LAG_WINDOW as _LAG
    except ImportError:
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        try:
            from innovation import (
                Innovation as _Innovation,
                parse_innovation as _parse_innovation,
            )
            from operator_memory import _VALID_SUBS as _SUBS
            from queries import _LAG_WINDOW as _LAG
        except ImportError as exc:
            _INNOVATION_IMPORT_ERROR = exc
            return
    Innovation = _Innovation
    parse_innovation = _parse_innovation
    _VALID_SUBS = _SUBS
    _LAG_WINDOW = _LAG


_load_innovation_deps()


def contrasts(
    logits: torch.Tensor,
    mode: str,
    scale: float,
    floor: float,
) -> torch.Tensor:
    """Map routing logits ``[..., E]`` to FP32 weights summing to 1 along the last dim.

    Signed weights are preserved without clamping for ``sphere``, ``tanh``, and ``linear``.
    Compatible with ``torch.compile`` and CUDA Graphs (no ``.item()`` or tensor-value branches).
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a Tensor, got {type(logits).__name__}")
    if logits.ndim < 1:
        raise ValueError(
            f"logits must have at least 1 dimension, got shape {tuple(logits.shape)}"
        )
    experts = logits.shape[-1]
    if experts < 2:
        raise ValueError(f"logits last dimension E must be >= 2, got {experts}")
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0.0
    ):
        raise ValueError(f"scale must be a positive finite real number, got {scale!r}")
    if (
        isinstance(floor, bool)
        or not isinstance(floor, (int, float))
        or not math.isfinite(floor)
        or floor <= 0.0
    ):
        raise ValueError(f"floor must be a positive finite real number, got {floor!r}")

    scale_f = float(scale)
    floor_f = float(floor)
    L = logits.float()

    if mode == "temp":
        return (scale_f * L).softmax(dim=-1)

    t = L - L.mean(dim=-1, keepdim=True)
    if mode == "linear":
        beta = scale_f * math.sqrt(experts - 1) / experts
        return (1.0 / experts) + beta * t

    if mode == "tanh":
        beta = scale_f * math.sqrt(experts - 1) / experts
        u = torch.tanh(t)
        return (1.0 / experts) + beta * (u - u.mean(dim=-1, keepdim=True))

    v = t / torch.sqrt(t.square().mean(dim=-1, keepdim=True) + (floor_f * floor_f))
    if mode == "sphere":
        beta = scale_f * math.sqrt(experts - 1) / experts
        return (1.0 / experts) + beta * v

    # "normsoft"
    return (scale_f * v).softmax(dim=-1)


def parse_contrast_arm(arm: str) -> tuple[str, float, float, str, str, int, int, str]:
    """Parse ``contrast_{MODE}_{SCALE}_{FLOOR}_{GATE}_{CONTENT}_{E}_{K}_{SUB}``."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 9 or parts[0] != "contrast":
        raise ValueError(
            "arm must match "
            "'contrast_{MODE}_{SCALE}_{FLOOR}_{GATE}_{CONTENT}_{E}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    _, mode, scale_str, floor_str, gate, content, e_str, k_str, sub = parts
    if mode not in _VALID_MODES:
        raise ValueError(f"MODE must be one of {_VALID_MODES}, got {mode!r}")
    if scale_str not in _VALID_SCALES:
        raise ValueError(f"SCALE must be one of {_VALID_SCALES}, got {scale_str!r}")
    if floor_str not in _VALID_FLOORS:
        raise ValueError(f"FLOOR must be one of {_VALID_FLOORS}, got {floor_str!r}")
    if not e_str.isdigit() or e_str.startswith("0") or int(e_str) < 2:
        raise ValueError(f"E must be an integer >= 2, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    if parse_innovation is None:
        raise ImportError(
            "innovation.parse_innovation is unavailable in this environment"
        ) from _INNOVATION_IMPORT_ERROR
    parse_innovation(f"innov_{gate}_{content}_0_{e_str}_{k_str}_{sub}")
    return (
        mode,
        int(scale_str) / 100.0,
        int(floor_str) / 100.0,
        gate,
        content,
        int(e_str),
        int(k_str),
        sub,
    )


if Innovation is not None:

    class ContrastRoute(Innovation):
        """``Innovation`` subclass replacing only expert routing softmax with ``contrasts``.

        Preserves all ``Innovation`` / ``OperatorMemory`` parameter names, ordering,
        initialization (``init=0``), write rules, and dual-source routing logits
        ``L = 8 * z_q + operator_both(h)``.
        """

        def __init__(self, arm: str, **kw) -> None:
            mode, scale, floor, gate, content, experts, dim_k, sub = parse_contrast_arm(arm)
            super().__init__(f"innov_{gate}_{content}_0_{experts}_{dim_k}_{sub}", **kw)
            self.arm = arm
            self.contrast_mode = mode
            self.contrast_scale = scale
            self.contrast_floor = floor

        def _read_route(
            self,
            h: torch.Tensor,
            x: torch.Tensor,
            common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
            disable_set: set[str],
        ) -> torch.Tensor:
            assert self.query_q is not None and self.query_k is not None
            assert self.operator_both is not None

            logits = self.salient_w(h).float()
            c = torch.sigmoid(-logits[..., :1] + math.log(self.salient_experts))

            q_x = F.embedding(x, self.query_q).float()  # [B, T, E]
            if x.shape[1] > 1:
                p_prev = common[0][:, :-1, :].detach().exp()
                expected_q = torch.matmul(
                    p_prev.to(dtype=self.query_q.dtype), self.query_q
                ).float()
                u_tok = torch.cat([q_x[:, :1, :], q_x[:, 1:, :] - expected_q], dim=1)
            else:
                u_tok = q_x

            u_pad = F.pad(u_tok, (0, 0, _LAG_WINDOW - 1, 0))
            k_rev = self.query_k.float().flip(0)
            z_q = (u_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)
            route_logits = 8.0 * z_q + self.operator_both(h).float()
            q = contrasts(
                route_logits,
                self.contrast_mode,
                self.contrast_scale,
                self.contrast_floor,
            )
            return torch.cat([1.0 - c, c * q], dim=-1)
