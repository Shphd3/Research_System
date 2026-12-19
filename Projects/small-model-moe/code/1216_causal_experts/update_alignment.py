"""Cross-document parameter-update alignment objective for autonomous routing."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_VALID_MODES: tuple[str, ...] = ("cross", "self", "shuffle", "state", "error")
_WEIGHT_EPS: float = 1e-12
_NORM_EPS: float = 1e-8


def _half_stats(
    q_h: torch.Tensor,
    u_h: torch.Tensor,
    e_h: torch.Tensor,
    w_h: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 cross-moment ``S`` and weighted covariance ``C`` for one split half."""
    b_h, t_len, num_e = q_h.shape
    n_h = b_h * t_len

    w_pos = w_h.clamp_min(0.0).reshape(n_h)
    w = w_pos / w_pos.sum().clamp_min(_WEIGHT_EPS)  # [N_h]

    q_flat = q_h.reshape(n_h, num_e)
    q_mean = (w.unsqueeze(-1) * q_flat).sum(dim=0, keepdim=True)
    q_c = q_flat - q_mean  # [N_h, E]
    wq = w.unsqueeze(-1) * q_c  # [N_h, E]
    cov = q_c.transpose(0, 1) @ wq  # [E, E]

    if mode == "state":
        u_hat = F.normalize(u_h, p=2, dim=-1, eps=_NORM_EPS).reshape(n_h, u_h.shape[-1])
        return wq.transpose(0, 1) @ u_hat, cov

    if mode == "error":
        e_hat = F.normalize(e_h, p=2, dim=-1, eps=_NORM_EPS).reshape(n_h, e_h.shape[-1])
        return wq.transpose(0, 1) @ e_hat, cov

    u_hat = F.normalize(u_h, p=2, dim=-1, eps=_NORM_EPS)  # [B_h, T, k]
    e_hat = F.normalize(e_h, p=2, dim=-1, eps=_NORM_EPS)  # [B_h, T, r]
    if mode == "shuffle":
        u_hat = torch.roll(u_hat, shifts=1, dims=0)
        e_hat = torch.roll(e_hat, shifts=1, dims=0)

    dim_k = u_hat.shape[-1]
    dim_r = e_hat.shape[-1]
    u_flat = u_hat.reshape(n_h, dim_k)
    e_flat = e_hat.reshape(n_h, dim_r)

    # Contract sum_n wq[n, a] * u_flat[n, i] * e_flat[n, j] -> [E, k, r]
    # without materializing any [N_h, k * r] or [N_h, N_h] matrix.
    if dim_k <= dim_r:
        wu = (wq.unsqueeze(2) * u_flat.unsqueeze(1)).reshape(n_h, num_e * dim_k)
        s_mat = (wu.transpose(0, 1) @ e_flat).reshape(num_e, dim_k, dim_r)
    else:
        we = (wq.unsqueeze(2) * e_flat.unsqueeze(1)).reshape(n_h, num_e * dim_r)
        s_mat = (we.transpose(0, 1) @ u_flat).reshape(num_e, dim_r, dim_k).transpose(1, 2)
    return s_mat, cov


def _pair_score(
    s1: torch.Tensor,
    s2: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    ridge_sq: float,
) -> torch.Tensor:
    num = (s1 * s2).sum()
    den = torch.sqrt((c1 * c2).sum().clamp_min(0.0) + ridge_sq)
    return num / den


def alignment(
    q: torch.Tensor,
    u: torch.Tensor,
    e: torch.Tensor,
    weight: torch.Tensor,
    mode: str = "cross",
    ridge: float = 0.01,
) -> torch.Tensor:
    """Compute a differentiable FP32 scalar alignment score between routing and update directions.

    Splits documents into even rows ``A = 0::2`` and odd rows ``B = 1::2`` (supporting odd
    ``B >= 2``). Only ``q`` receives gradients; ``u``, ``e``, and ``weight`` are detached and
    no input is modified. Runs in FP32 even under half-precision autocast and is compatible
    with CUDA Graphs / ``torch.compile``.
    """
    for name, tensor in (("q", q), ("u", u), ("e", e), ("weight", weight)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")

    if q.ndim != 3:
        raise ValueError(f"q must have shape [B, T, E], got {tuple(q.shape)}")
    if u.ndim != 3:
        raise ValueError(f"u must have shape [B, T, k], got {tuple(u.shape)}")
    if e.ndim != 3:
        raise ValueError(f"e must have shape [B, T, r], got {tuple(e.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must have shape [B, T], got {tuple(weight.shape)}")

    bsz, seq_len, num_e = q.shape
    if bsz < 2:
        raise ValueError(f"batch size B must be >= 2, got {bsz}")
    if seq_len < 1 or num_e < 1:
        raise ValueError(f"T and E must be >= 1, got T={seq_len}, E={num_e}")
    if u.shape[:2] != (bsz, seq_len) or u.shape[2] < 1:
        raise ValueError(f"u must have shape ({bsz}, {seq_len}, k>=1), got {tuple(u.shape)}")
    if e.shape[:2] != (bsz, seq_len) or e.shape[2] < 1:
        raise ValueError(f"e must have shape ({bsz}, {seq_len}, r>=1), got {tuple(e.shape)}")
    if weight.shape != (bsz, seq_len):
        raise ValueError(f"weight must have shape ({bsz}, {seq_len}), got {tuple(weight.shape)}")

    if u.device != q.device or e.device != q.device or weight.device != q.device:
        raise ValueError("q, u, e, and weight must be on the same device")

    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or ridge <= 0.0
    ):
        raise ValueError(f"ridge must be a positive finite real number, got {ridge!r}")

    ridge_sq = float(ridge) * float(ridge)
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_f = q.float()
        u_f = u.detach().float()
        e_f = e.detach().float()
        w_f = weight.detach().float()

        s_a, c_a = _half_stats(q_f[0::2], u_f[0::2], e_f[0::2], w_f[0::2], mode)
        s_b, c_b = _half_stats(q_f[1::2], u_f[1::2], e_f[1::2], w_f[1::2], mode)

        if mode == "self":
            return 0.5 * (
                _pair_score(s_a, s_a, c_a, c_a, ridge_sq)
                + _pair_score(s_b, s_b, c_b, c_b, ridge_sq)
            )
        return _pair_score(s_a, s_b, c_a, c_b, ridge_sq)
