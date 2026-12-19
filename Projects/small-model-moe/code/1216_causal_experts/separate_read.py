from __future__ import annotations

import contextlib

import torch

__all__ = ["separate_latent"]

_VALID_MODES = frozenset(
    {"add", "protect", "prev", "joint", "split", "event", "context", "separate"}
)
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)
_EPS = 1e-5


def _validate_float_tensor(x: object, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_floating_point():
        raise TypeError(
            f"{name} must be a floating-point tensor, got dtype {x.dtype}"
        )
    return x


def _compute_dtype(*tensors: torch.Tensor) -> torch.dtype:
    if all(t.dtype == torch.float64 for t in tensors):
        return torch.float64
    return torch.float32


def _disable_autocast(device: torch.device):
    device_type = device.type
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if device_type in _AUTOCAST_DEVICE_TYPES:
            return torch.amp.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    if device_type == "cpu":
        return torch.cpu.amp.autocast(enabled=False)
    return contextlib.nullcontext()


def separate_latent(
    event: torch.Tensor,
    context: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    mode: str = "add",
) -> torch.Tensor:
    """Combine separately transformed event and context representations.

    Args:
        event: Non-empty floating-point tensor of shape [B, T, K] or [N, K].
        context: Non-empty floating-point tensor matching event.shape and device.
        a: Non-empty floating-point tensor strictly matching (*event.shape[:-1], 1).
        b: Non-empty floating-point tensor strictly matching (*event.shape[:-1], 1).
        mode: One of {'add', 'protect', 'prev', 'joint', 'split', 'event',
            'context', 'separate'}.

    Returns:
        Floating-point tensor of shape event.shape on the same device, computed
        with autocast disabled in float64 if all four inputs are float64, else
        float32.
    """
    event = _validate_float_tensor(event, "event")
    context = _validate_float_tensor(context, "context")
    a = _validate_float_tensor(a, "a")
    b = _validate_float_tensor(b, "b")

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
        )

    device = event.device
    if context.device != device or a.device != device or b.device != device:
        raise ValueError(
            f"event, context, a, and b must be on the same device, "
            f"got {event.device}, {context.device}, {a.device}, {b.device}"
        )

    if event.ndim not in (2, 3):
        raise ValueError(
            f"event must be 2D [N, K] or 3D [B, T, K], got shape {tuple(event.shape)}"
        )
    if context.shape != event.shape:
        raise ValueError(
            f"context shape {tuple(context.shape)} must strictly match "
            f"event shape {tuple(event.shape)}"
        )

    expected_coeff_shape = (*event.shape[:-1], 1)
    if a.shape != expected_coeff_shape:
        raise ValueError(
            f"a shape {tuple(a.shape)} must strictly match {expected_coeff_shape}"
        )
    if b.shape != expected_coeff_shape:
        raise ValueError(
            f"b shape {tuple(b.shape)} must strictly match {expected_coeff_shape}"
        )

    if event.numel() == 0:
        raise ValueError(
            f"Inputs must be non-empty, got shape {tuple(event.shape)}"
        )

    K = event.shape[-1]
    if mode == "split" and K % 2 != 0:
        raise ValueError(
            f"mode='split' requires K to be a positive even integer, got K={K}"
        )

    dtype = _compute_dtype(event, context, a, b)

    with _disable_autocast(device):
        ev = event.to(dtype=dtype)
        ctx = context.to(dtype=dtype)
        a_c = a.to(dtype=dtype)
        b_c = b.to(dtype=dtype)

        if mode == "add":
            return a_c * ev + b_c * ctx

        if mode == "protect":
            e = ev.detach()
            dot_ec = (e * ctx).sum(dim=-1, keepdim=True)
            dot_ee = (e * e).sum(dim=-1, keepdim=True)
            ctx_res = ctx - e * (dot_ec / (dot_ee + _EPS))
            return a_c * ev + b_c * ctx_res

        if mode == "prev":
            c = ctx.detach()
            dot_ce = (c * ev).sum(dim=-1, keepdim=True)
            dot_cc = (c * c).sum(dim=-1, keepdim=True)
            ev_res = ev - c * (dot_ce / (dot_cc + _EPS))
            return b_c * ctx + a_c * ev_res

        if mode == "joint":
            dot_ec = (ev * ctx).sum(dim=-1, keepdim=True)
            dot_ee = (ev * ev).sum(dim=-1, keepdim=True)
            ctx_res = ctx - ev * (dot_ec / (dot_ee + _EPS))
            return a_c * ev + b_c * ctx_res

        if mode == "split":
            half = K // 2
            left = 2.0 * a_c * ev[..., :half]
            right = 2.0 * b_c * ctx[..., half:]
            return torch.cat((left, right), dim=-1)

        if mode == "event":
            return a_c * ev + 0.0 * b_c + 0.0 * ctx

        if mode == "context":
            return b_c * ctx + 0.0 * a_c + 0.0 * ev

        # mode == "separate"
        return a_c * ev + b_c * ctx.detach()
