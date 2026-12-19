"""Parent-modulated signed sub-routing weights for 4-way expert readout."""
from __future__ import annotations

import math
from typing import Optional

import torch

_VALID_MODES: tuple[str, ...] = ("tree", "flat", "product", "coupled", "linear")
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


def _check_positive_real(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite real number, got {value!r}")
    return float(value)


def tree_weights(
    logits: torch.Tensor,
    mode: str,
    gain: float = 1.0,
    scale: float = 1.0,
    live: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map 4-way logits ``[..., 4]`` to FP32 routing weights summing to 1 along the last dim.

    Computes orthogonal parent/child contrasts ``p = (a+b-c-d)/2``, ``u = (a-b)/sqrt(2)``,
    ``v = (c-d)/sqrt(2)`` in FP32 with autocast disabled, avoids tensor-value branches and
    CPU syncs, and returns ``1/4 + (scale/4) * [X+Y, X-Y, -X+Z, -X-Z]`` without clamping
    or re-normalization.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a Tensor, got {type(logits).__name__}")
    if not logits.is_floating_point():
        raise ValueError(f"logits must be a floating-point Tensor, got dtype {logits.dtype}")
    if logits.ndim < 1 or logits.shape[-1] != 4:
        raise ValueError(
            f"logits must have shape [..., 4], got {tuple(logits.shape)}"
        )
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")

    gain_f = _check_positive_real("gain", gain)
    scale_f = _check_positive_real("scale", scale)

    prefix = logits.shape[:-1]
    if live is not None:
        if not isinstance(live, torch.Tensor):
            raise TypeError(f"live must be a Tensor or None, got {type(live).__name__}")
        if not live.is_floating_point():
            raise ValueError(f"live must be a floating-point Tensor, got dtype {live.dtype}")
        if live.device != logits.device:
            raise ValueError("live must be on the same device as logits")
        try:
            bcast = torch.broadcast_shapes(live.shape, prefix)
        except RuntimeError as exc:
            raise ValueError(
                f"live shape {tuple(live.shape)} is not broadcastable to prefix {prefix}"
            ) from exc
        if bcast != prefix:
            raise ValueError(
                f"live shape {tuple(live.shape)} must broadcast to prefix {prefix}, got {bcast}"
            )

    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        a, b, c, d = logits.float().unbind(dim=-1)
        p_raw = 0.5 * (a + b - c - d)
        u_raw = _INV_SQRT2 * (a - b)
        v_raw = _INV_SQRT2 * (c - d)
        lv = 1.0 if live is None else live.float()

        if mode == "linear":
            x_coord = gain_f * p_raw
            y_coord = lv * (gain_f * u_raw)
            z_coord = lv * (gain_f * v_raw)
        elif mode == "flat":
            x_coord = torch.tanh(gain_f * p_raw)
            y_coord = lv * torch.tanh(gain_f * u_raw)
            z_coord = lv * torch.tanh(gain_f * v_raw)
        elif mode == "tree":
            p = torch.tanh(gain_f * p_raw)
            u = torch.tanh(gain_f * u_raw)
            v = torch.tanh(gain_f * v_raw)
            x_coord = p
            y_coord = lv * (1.0 + p) * u
            z_coord = lv * (1.0 - p) * v
        elif mode == "product":
            p = torch.tanh(gain_f * p_raw)
            u_shared = torch.tanh(gain_f * (_INV_SQRT2 * (u_raw + v_raw)))
            x_coord = p
            y_coord = lv * (1.0 + p) * u_shared
            z_coord = lv * (1.0 - p) * u_shared
        else:  # "coupled"
            p = torch.tanh(gain_f * p_raw)
            u = torch.tanh(gain_f * u_raw)
            x_coord = p
            y_coord = lv * (1.0 + p) * u
            z_coord = lv * (1.0 - p) * (-u)

        delta = torch.stack(
            (x_coord + y_coord, x_coord - y_coord, -x_coord + z_coord, -x_coord - z_coord),
            dim=-1,
        )
        return 0.25 + (0.25 * scale_f) * delta
