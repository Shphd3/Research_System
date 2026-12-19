from __future__ import annotations

import contextlib
import math
import numbers
from typing import Tuple

import torch
import torch.nn.functional as F

__all__ = ["feature_residual", "evidence_keys"]

_FEATURE_MODES = frozenset({"dense", "signed", "positive", "fixed"})
_EVIDENCE_MODES = frozenset(
    {"posterior", "rotate", "opposite", "stop", "residual", "prior", "only"}
)
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _validate_float_tensor(x: object, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_floating_point():
        raise TypeError(
            f"{name} must be a floating-point tensor, got dtype {x.dtype}"
        )
    return x


def _validate_int_param(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an int (not bool), got {type(value).__name__}"
        )
    return value


def _validate_nonneg_finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a finite non-negative real number (not bool), "
            f"got {type(value).__name__}"
        )
    val_f = float(value)
    if not math.isfinite(val_f) or val_f < 0.0:
        raise ValueError(
            f"{name} must be a finite non-negative real number, got {value!r}"
        )
    return 0.0 if val_f == 0.0 else val_f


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


def feature_residual(
    error: torch.Tensor,
    basis: torch.Tensor,
    k: int,
    mode: str,
) -> torch.Tensor:
    """Project prediction residual onto learned basis with optional top-k sparsification.

    Args:
        error: Floating-point tensor of shape [B, T, K] with positive dimensions.
        basis: Floating-point tensor of shape [H, K] on the same device as error.
        k: Non-bool integer with 1 <= k <= H.
        mode: One of {'dense', 'signed', 'positive', 'fixed'}.

    Returns:
        Floating-point tensor code of shape [B, T, H] on the same device,
        computed with autocast disabled in float64 if both inputs are float64,
        else float32.
    """
    error = _validate_float_tensor(error, "error")
    basis = _validate_float_tensor(basis, "basis")

    if error.ndim != 3:
        raise ValueError(
            f"error must be 3D [B, T, K], got shape {tuple(error.shape)}"
        )
    if basis.ndim != 2:
        raise ValueError(
            f"basis must be 2D [H, K], got shape {tuple(basis.shape)}"
        )

    device = error.device
    if basis.device != device:
        raise ValueError(
            f"error and basis must be on the same device, "
            f"got {error.device} and {basis.device}"
        )

    B, T, K = error.shape
    H, K_b = basis.shape
    if B <= 0 or T <= 0 or K <= 0 or H <= 0:
        raise ValueError(
            f"All dimensions B, T, K, H must be positive, "
            f"got B={B}, T={T}, K={K}, H={H}"
        )
    if K != K_b:
        raise ValueError(
            f"error last dim ({K}) must match basis last dim ({K_b})"
        )

    k_int = _validate_int_param(k, "k")
    if k_int < 1 or k_int > H:
        raise ValueError(f"k must be in [1, {H}], got {k_int}")

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in _FEATURE_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_FEATURE_MODES)}"
        )

    dtype = _compute_dtype(error, basis)

    with _disable_autocast(device):
        err_c = error.to(dtype=dtype)
        basis_c = basis.to(dtype=dtype)
        basis_eff = basis_c.detach() if mode == "fixed" else basis_c

        z = F.linear(err_c, basis_eff)  # [B, T, H]

        if mode == "dense":
            return z

        if mode == "positive":
            act = F.relu(z)
            scores = act
        else:  # 'signed' or 'fixed'
            act = z
            scores = z.abs()

        with torch.no_grad():
            idx = torch.topk(
                scores, k=k_int, dim=-1, largest=True, sorted=False
            ).indices
            mask = torch.zeros(z.shape, dtype=torch.bool, device=device)
            mask.scatter_(-1, idx, True)

        return torch.where(mask, act, act.new_zeros(()))


def evidence_keys(
    prior: torch.Tensor,
    evidence: torch.Tensor,
    mode: str = "posterior",
    gain: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine previous-step prior logits with current-step evidence logits.

    At t = 0, prior logits L[:, 0] = 0; at t >= 1, L[:, t] = prior[:, t - 1].
    p0 = softmax(L), post = softmax(L + gain * F).

    Args:
        prior: Floating-point logits tensor of shape [B, T, E], B > 0, T > 0, E >= 2.
        evidence: Floating-point logits tensor matching prior.shape and device.
        mode: One of {'posterior', 'rotate', 'opposite', 'stop', 'residual',
            'prior', 'only'}.
        gain: Non-bool finite non-negative real scalar.

    Returns:
        Tuple (keys, p0, post), each of shape [B, T, E] on the same device,
        computed with autocast disabled in float64 if both inputs are float64,
        else float32.
    """
    prior = _validate_float_tensor(prior, "prior")
    evidence = _validate_float_tensor(evidence, "evidence")

    if prior.ndim != 3:
        raise ValueError(
            f"prior must be 3D [B, T, E], got shape {tuple(prior.shape)}"
        )
    if evidence.ndim != 3:
        raise ValueError(
            f"evidence must be 3D [B, T, E], got shape {tuple(evidence.shape)}"
        )

    device = prior.device
    if evidence.device != device:
        raise ValueError(
            f"prior and evidence must be on the same device, "
            f"got {prior.device} and {evidence.device}"
        )

    if evidence.shape != prior.shape:
        raise ValueError(
            f"evidence shape {tuple(evidence.shape)} must strictly match "
            f"prior shape {tuple(prior.shape)}"
        )

    B, T, E = prior.shape
    if B <= 0 or T <= 0:
        raise ValueError(
            f"Batch and time dims must be positive, got B={B}, T={T}"
        )
    if E < 2:
        raise ValueError(f"E must be >= 2, got {E}")

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in _EVIDENCE_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_EVIDENCE_MODES)}"
        )

    gain_f = _validate_nonneg_finite_real(gain, "gain")
    dtype = _compute_dtype(prior, evidence)
    e_scale = float(E)

    with _disable_autocast(device):
        prior_c = prior.to(dtype=dtype)
        ev_c = evidence.to(dtype=dtype)

        # Shift prior by 1 step causally: L[:, 0] = 0, L[:, t] = prior[:, t - 1].
        # Works uniformly for T == 1 (prior_c[:, :-1, :] is empty [B, 0, E]).
        zeros_first = torch.zeros((B, 1, E), dtype=dtype, device=device)
        L = torch.cat((zeros_first, prior_c[:, :-1, :]), dim=1)

        if mode == "stop":
            L = L.detach()

        if mode == "rotate":
            F_ev = ev_c.roll(1, dims=-1)
        elif mode == "opposite":
            F_ev = -ev_c
        else:
            F_ev = ev_c

        p0 = torch.softmax(L, dim=-1)
        post = torch.softmax(L + gain_f * F_ev, dim=-1)

        if mode in ("posterior", "rotate", "opposite", "stop"):
            keys = e_scale * post
        elif mode == "residual":
            keys = e_scale * (post - p0)
        elif mode == "prior":
            keys = e_scale * p0
        else:  # mode == "only"
            keys = e_scale * torch.softmax(gain_f * F_ev, dim=-1)

        return keys, p0, post
