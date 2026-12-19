"""Expert-axis spectral contrast preconditioning preserving shared mean updates."""
from __future__ import annotations

import math

import torch

_VALID_MODES: tuple[str, ...] = ("white", "boost", "row", "identity")
_ENERGY_EPS: float = 1e-30


def _newton_schulz_inv_sqrt(a_mat: torch.Tensor, eye: torch.Tensor, steps: int) -> torch.Tensor:
    """Compute ``A^{-1/2}`` via coupled Newton-Schulz iterations without SVD/eigh/inv."""
    y_mat = a_mat
    z_mat = eye
    three_eye = 3.0 * eye
    for _ in range(steps):
        w_mat = 0.5 * (three_eye - z_mat @ y_mat)
        y_mat = y_mat @ w_mat
        z_mat = w_mat @ z_mat
    return z_mat


def reshape_contrast(
    grad: torch.Tensor,
    axis: int,
    mode: str = "white",
    ridge: float = 0.03,
    steps: int = 6,
) -> torch.Tensor:
    """Reweight expert-difference directions while preserving the expert-mean update.

    Optimizer-side non-differentiable transform (never tracks autograd). Runs internally in
    FP32 with autocast disabled, avoids ``N x N`` matrices, SVD/eigh/inv, device syncs, and
    data-dependent branches so it is CUDA-Graph / ``torch.compile`` compatible.
    """
    if not isinstance(grad, torch.Tensor):
        raise TypeError(f"grad must be a Tensor, got {type(grad).__name__}")
    if not grad.is_floating_point():
        raise ValueError(f"grad must be a floating-point Tensor, got dtype {grad.dtype}")
    if grad.ndim < 1:
        raise ValueError(f"grad must have at least 1 dimension, got shape {tuple(grad.shape)}")
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"axis must be an int, got {type(axis).__name__}")
    if axis < -grad.ndim or axis >= grad.ndim:
        raise ValueError(f"axis {axis} out of range for ndim {grad.ndim}")
    ax = axis + grad.ndim if axis < 0 else axis

    experts = grad.shape[ax]
    if experts < 2:
        raise ValueError(f"expert axis length E must be >= 2, got {experts}")
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or ridge <= 0.0
    ):
        raise ValueError(f"ridge must be a positive finite real number, got {ridge!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")

    with torch.no_grad(), torch.amp.autocast(device_type=grad.device.type, enabled=False):
        if mode == "identity":
            return grad.detach().clone()

        moved = grad.detach().movedim(ax, 0)
        moved_shape = moved.shape
        g_mat = moved.reshape(experts, -1).to(dtype=torch.float32)  # [E, N]

        m_mean = g_mat.mean(dim=0, keepdim=True)  # [1, N]
        d_mat = g_mat - m_mean  # [E, N]

        gram = d_mat @ d_mat.transpose(0, 1)  # [E, E]
        energy = gram.diagonal().sum()  # trace(H) >= 0

        eye = torch.eye(experts, dtype=torch.float32, device=grad.device)
        t_mat = gram / energy.clamp_min(_ENERGY_EPS) + (float(ridge) / experts) * eye

        if mode == "white":
            t_norm = t_mat / t_mat.diagonal().sum().clamp_min(_ENERGY_EPS)
            inv_sqrt = _newton_schulz_inv_sqrt(t_norm, eye, steps)
            d_trans = inv_sqrt @ d_mat
        elif mode == "boost":
            d_trans = t_mat @ d_mat
        else:  # "row"
            inv_std = torch.rsqrt(t_mat.diagonal().clamp_min(_ENERGY_EPS))
            d_trans = d_mat * inv_std.unsqueeze(1)

        d_out = d_trans - d_trans.mean(dim=0, keepdim=True)
        out_energy = d_out.square().sum()
        scale = torch.sqrt(energy / out_energy.clamp_min(_ENERGY_EPS))
        g_out = m_mean + d_out * scale

        return g_out.reshape(moved_shape).movedim(0, ax).to(dtype=grad.dtype)
