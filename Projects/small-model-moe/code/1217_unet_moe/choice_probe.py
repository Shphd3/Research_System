"""Held-out empirical-Bayes, linear, and sparse feature probes for 6-pair MoE NLLs."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = ["calibrate", "predict", "calibrate_sparse", "predict_sparse"]

_PRIOR = 32.0
_RIDGE_SCALE = 0.01
_N_PAIRS = 6


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _as_int_array(arr: np.ndarray, name: str, ndim: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {a.dtype}")
    return a


def _as_float64_array(arr: np.ndarray, name: str, ndim: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"{name} must have floating dtype, got {a.dtype}")
    return np.asarray(a, dtype=np.float64)


def calibrate(
    token: np.ndarray,
    x: np.ndarray,
    losses: np.ndarray,
    vocab: int,
) -> Dict[str, np.ndarray]:
    """Fit global mean, Empirical-Bayes token table, and ridge linear probe in float64."""
    if not _is_int(vocab) or int(vocab) < 1:
        raise ValueError(f"vocab must be a positive int, got {vocab!r}")
    vocab_i = int(vocab)

    tok = _as_int_array(token, "token", 1)
    xf = _as_float64_array(x, "x", 2)
    lf = _as_float64_array(losses, "losses", 2)

    N = tok.shape[0]
    if N < 1:
        raise ValueError("N must be >= 1")
    if xf.shape[0] != N or xf.shape[1] < 1:
        raise ValueError(f"x must have shape ({N}, D>=1), got {xf.shape}")
    if lf.shape != (N, _N_PAIRS):
        raise ValueError(f"losses must have shape ({N}, {_N_PAIRS}), got {lf.shape}")
    if tok.min() < 0 or tok.max() >= vocab_i:
        raise ValueError(f"token indices must be in [0, {vocab_i})")

    D = xf.shape[1]
    r = lf - lf.mean(axis=1, keepdims=True)
    glob = r.mean(axis=0)

    counts = np.bincount(tok, minlength=vocab_i).astype(np.float64)
    sums = np.empty((vocab_i, _N_PAIRS), dtype=np.float64)
    for c in range(_N_PAIRS):
        sums[:, c] = np.bincount(tok, weights=r[:, c], minlength=vocab_i)
    table = (sums + _PRIOR * glob[None, :]) / (counts[:, None] + _PRIOR)

    residual = r - table[tok]
    center = xf.mean(axis=0)
    z = xf - center
    gram = z.T @ z
    ridge = _RIDGE_SCALE * np.trace(gram) / float(D)
    beta = np.linalg.solve(gram + np.eye(D, dtype=np.float64) * ridge, z.T @ residual)

    return {
        "global": glob,
        "table": table,
        "residual": residual,
        "center": center,
        "beta": beta,
    }


def predict(
    fit: Dict[str, np.ndarray],
    token: np.ndarray,
    x: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Predict constant, token-table, and linear-probe 6-pair scores in float64."""
    glob = _as_float64_array(fit["global"], "fit['global']", 1)
    table = _as_float64_array(fit["table"], "fit['table']", 2)
    center = _as_float64_array(fit["center"], "fit['center']", 1)
    beta = _as_float64_array(fit["beta"], "fit['beta']", 2)

    if glob.shape != (_N_PAIRS,):
        raise ValueError(f"fit['global'] must have shape ({_N_PAIRS},), got {glob.shape}")
    vocab_i = table.shape[0]
    if table.shape != (vocab_i, _N_PAIRS) or vocab_i < 1:
        raise ValueError(f"fit['table'] must have shape (vocab>=1, {_N_PAIRS}), got {table.shape}")
    D = center.shape[0]
    if beta.shape != (D, _N_PAIRS):
        raise ValueError(f"fit['beta'] must have shape ({D}, {_N_PAIRS}), got {beta.shape}")

    tok = _as_int_array(token, "token", 1)
    xf = _as_float64_array(x, "x", 2)
    M = tok.shape[0]
    if M < 1:
        raise ValueError("M must be >= 1")
    if xf.shape != (M, D):
        raise ValueError(f"x must have shape ({M}, {D}), got {xf.shape}")
    if tok.min() < 0 or tok.max() >= vocab_i:
        raise ValueError(f"token indices must be in [0, {vocab_i})")

    constant = np.broadcast_to(glob, (M, _N_PAIRS)).copy()
    tok_pred = table[tok].copy()
    linear = tok_pred + (xf - center) @ beta
    return {
        "constant": constant,
        "token": tok_pred,
        "linear": linear,
    }


def calibrate_sparse(
    residual: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate shrunk per-feature residual means [width, 6] and activation counts [width]."""
    if not _is_int(width) or int(width) < 1:
        raise ValueError(f"width must be a positive int, got {width!r}")
    width_i = int(width)

    res = _as_float64_array(residual, "residual", 2)
    idx_a = _as_int_array(idx, "idx", 2)
    val_a = _as_float64_array(val, "val", 2)

    N = res.shape[0]
    if N < 1 or res.shape[1] != _N_PAIRS:
        raise ValueError(f"residual must have shape (N>=1, {_N_PAIRS}), got {res.shape}")
    if idx_a.shape[0] != N or val_a.shape != idx_a.shape:
        raise ValueError(
            f"idx and val must share shape ({N}, K), got {idx_a.shape} and {val_a.shape}"
        )
    if idx_a.size > 0 and (idx_a.min() < 0 or idx_a.max() >= width_i):
        raise ValueError(f"idx entries must be in [0, {width_i})")

    rows, cols = np.nonzero(val_a > 0.0)
    feat_idx = idx_a[rows, cols]
    count = np.bincount(feat_idx, minlength=width_i).astype(np.int64)
    sums = np.empty((width_i, _N_PAIRS), dtype=np.float64)
    for c in range(_N_PAIRS):
        sums[:, c] = np.bincount(feat_idx, weights=res[rows, c], minlength=width_i)
    means = sums / (count.astype(np.float64)[:, None] + _PRIOR)
    return means, count


def predict_sparse(
    base: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    means: np.ndarray,
) -> np.ndarray:
    """Add equal-weighted mean of active (val > 0) feature means to base [M, 6]."""
    base_f = _as_float64_array(base, "base", 2)
    idx_a = _as_int_array(idx, "idx", 2)
    val_a = _as_float64_array(val, "val", 2)
    means_f = _as_float64_array(means, "means", 2)

    M = base_f.shape[0]
    if M < 1 or base_f.shape[1] != _N_PAIRS:
        raise ValueError(f"base must have shape (M>=1, {_N_PAIRS}), got {base_f.shape}")
    if idx_a.shape[0] != M or val_a.shape != idx_a.shape:
        raise ValueError(
            f"idx and val must share shape ({M}, K), got {idx_a.shape} and {val_a.shape}"
        )
    width_i = means_f.shape[0]
    if width_i < 1 or means_f.shape[1] != _N_PAIRS:
        raise ValueError(f"means must have shape (width>=1, {_N_PAIRS}), got {means_f.shape}")
    if idx_a.size > 0 and (idx_a.min() < 0 or idx_a.max() >= width_i):
        raise ValueError(f"idx entries must be in [0, {width_i})")

    active = val_a > 0.0
    active_count = active.sum(axis=1)
    rows, cols = np.nonzero(active)
    delta = np.zeros((M, _N_PAIRS), dtype=np.float64)
    if rows.size > 0:
        feat_means = means_f[idx_a[rows, cols]]
        for c in range(_N_PAIRS):
            delta[:, c] = np.bincount(rows, weights=feat_means[:, c], minlength=M)
        has_active = active_count > 0
        delta[has_active] /= active_count[has_active, None].astype(np.float64)
    return base_f + delta
