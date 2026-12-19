"""Causal prefix covariance regression for de-correlating explained readout directions."""
from __future__ import annotations

import math

import torch

_VALID_MODES: tuple[str, ...] = ("joint", "diag", "reverse", "plain", "misaligned")
_TRACE_RIDGE_RATIO: float = 0.03


def prefix_fit(
    keys: torch.Tensor,
    queries: torch.Tensor,
    errors: torch.Tensor,
    mode: str = "joint",
    ridge: float = 1.0,
    steps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal prefix cross-covariance ``C`` and finite-step regression coefficients.

    For each position ``t`` using only ``0..t`` (inclusive, ``n = t + 1``) via ``cumsum``
    without looping over ``T`` or materializing ``[T, T]`` or ``[B, T, E, E, K]``:

    - ``C_t = sum_{i<=t} k_i (x) e_i - (sum k_i) (x) (sum e_i) / n``  ``[B, T, E, K]``
    - ``S_t = sum_{i<=t} k_i (x) k_i - (sum k_i) (x) (sum k_i) / n``  ``[B, T, E, E]``
    - ``M_t = S_t + (ridge + 0.03 * clamp_min(trace(S_t), 0) / E) * I``
    - ``m_t = max_i sum_j |M_{t,ij}|``, ``A_t = M_t / m_t``

    Finite-step approximation notice:
        ``joint``, ``diag``, and ``misaligned`` run ``steps`` (1..16) fixed-point Neumann
        updates ``r <- r + q - A r`` starting from ``r = q``, producing a finite-step
        approximation to ``A^{-1} q = m M^{-1} q`` (not an exact matrix inverse). The raw
        unnormalized ``r`` (not divided by ``m``) is returned for downstream normalization.

    Runs all inner products and accumulations in FP32 with autocast disabled, preserves
    gradients to ``keys``, ``queries``, and ``errors``, avoids tensor-value branches and
    CPU syncs, and supports arbitrary ``B, T >= 0`` (including 0), ``E >= 2``, ``K >= 1``.
    """
    for name, tensor in (("keys", keys), ("queries", queries), ("errors", errors)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must be a floating-point Tensor, got dtype {tensor.dtype}")

    if keys.ndim != 3:
        raise ValueError(f"keys must have shape [B, T, E], got {tuple(keys.shape)}")
    if queries.ndim != 3:
        raise ValueError(f"queries must have shape [B, T, E], got {tuple(queries.shape)}")
    if errors.ndim != 3:
        raise ValueError(f"errors must have shape [B, T, K], got {tuple(errors.shape)}")

    bsz, seq_len, num_e = keys.shape
    if num_e < 2:
        raise ValueError(f"expert dimension E must be >= 2, got {num_e}")
    if queries.shape != (bsz, seq_len, num_e):
        raise ValueError(
            f"queries must have shape {(bsz, seq_len, num_e)}, got {tuple(queries.shape)}"
        )
    if errors.shape[:2] != (bsz, seq_len) or errors.shape[2] < 1:
        raise ValueError(
            f"errors must have shape ({bsz}, {seq_len}, K>=1), got {tuple(errors.shape)}"
        )
    if queries.device != keys.device or errors.device != keys.device:
        raise ValueError("keys, queries, and errors must be on the same device")

    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or ridge <= 0.0
    ):
        raise ValueError(f"ridge must be a positive finite real number, got {ridge!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= 16):
        raise ValueError(f"steps must be an int in 1..16, got {steps!r}")

    ridge_f = float(ridge)
    device = keys.device

    with torch.amp.autocast(device_type=device.type, enabled=False):
        k = keys.float()
        q = queries.float()
        err = errors.float()

        inv_n = (1.0 / torch.arange(1, seq_len + 1, dtype=torch.float32, device=device)).view(
            1, seq_len, 1, 1
        )
        s = torch.cumsum(k, dim=1)  # [B, T, E]
        u = torch.cumsum(err, dim=1)  # [B, T, K]
        sum_ke = torch.cumsum(k.unsqueeze(-1) * err.unsqueeze(-2), dim=1)  # [B, T, E, K]
        cov_ke = sum_ke - (s.unsqueeze(-1) * u.unsqueeze(-2)) * inv_n

        if mode == "plain":
            return cov_ke, q.clone()

        sum_kk = torch.cumsum(k.unsqueeze(-1) * k.unsqueeze(-2), dim=1)  # [B, T, E, E]
        cov_kk = sum_kk - (s.unsqueeze(-1) * s.unsqueeze(-2)) * inv_n

        trace_s = cov_kk.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)  # [B, T]
        eye = torch.eye(num_e, dtype=torch.float32, device=device)
        reg = ridge_f + (_TRACE_RIDGE_RATIO / num_e) * trace_s
        m_mat = cov_kk + reg.unsqueeze(-1).unsqueeze(-1) * eye  # [B, T, E, E]

        m_norm = m_mat.abs().sum(dim=-1).amax(dim=-1)  # [B, T]
        a_mat = m_mat / m_norm.unsqueeze(-1).unsqueeze(-1)  # [B, T, E, E]

        if mode == "reverse":
            coeff = torch.matmul(a_mat, q.unsqueeze(-1)).squeeze(-1)
            return cov_ke, coeff

        if mode == "diag":
            a_diag = a_mat.diagonal(dim1=-2, dim2=-1)  # [B, T, E]
            r = q
            for _ in range(steps):
                r = r + q - a_diag * r
            return cov_ke, r

        a_use = (
            torch.roll(a_mat, shifts=(1, 1), dims=(-2, -1))
            if mode == "misaligned"
            else a_mat
        )
        r = q
        for _ in range(steps):
            r = r + q - torch.matmul(a_use, r.unsqueeze(-1)).squeeze(-1)
        return cov_ke, r
