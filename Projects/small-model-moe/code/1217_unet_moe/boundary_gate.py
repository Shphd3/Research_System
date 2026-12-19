"""Pure-NumPy ridge-calibrated boundary gate for swapping rank-2 and rank-3 MoE experts."""
from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np

__all__ = ["PAIRS", "calibrate_boundary", "apply_boundary"]

PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)
_N_EXPERTS = 4
_N_PAIRS = 6
_QUANTILE = 0.20
_RIDGE = 32.0


def _as_float64(arr: np.ndarray, name: str, ndim: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"{name} must have floating dtype, got {a.dtype}")
    return np.asarray(a, dtype=np.float64)


def _as_pair_idx(arr: np.ndarray, name: str, n: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(f"{name} must have shape ({n},), got {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {a.dtype}")
    if a.min() < 0 or a.max() >= _N_PAIRS:
        raise ValueError(f"{name} indices must be in [0, {_N_PAIRS})")
    return np.asarray(a, dtype=np.int64)


def _as_optional_pred(arr: Optional[np.ndarray], name: str, n: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    p = _as_float64(arr, name, 2)
    if p.shape != (n, _N_PAIRS):
        raise ValueError(f"{name} must have shape ({n}, {_N_PAIRS}), got {p.shape}")
    return p


def _sorted_gaps(logits_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.sort(logits_f, axis=1)[:, ::-1]
    d01 = s[:, 0] - s[:, 1]
    margin = s[:, 1] - s[:, 2]
    d23 = s[:, 2] - s[:, 3]
    distinct = (d01 > 0.0) & (margin > 0.0) & (d23 > 0.0)
    return margin, d01, d23, distinct


def _design_matrix(
    margin: np.ndarray,
    d01: np.ndarray,
    d23: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    token_pred: Optional[np.ndarray],
    extra: Optional[np.ndarray],
) -> np.ndarray:
    n = margin.shape[0]
    rows = np.arange(n)
    oh_a = np.zeros((n, _N_PAIRS), dtype=np.float64)
    oh_a[rows, a] = 1.0
    oh_b = np.zeros((n, _N_PAIRS), dtype=np.float64)
    oh_b[rows, b] = 1.0

    cols = [
        np.ones((n, 1), dtype=np.float64),
        margin[:, None],
        d01[:, None],
        d23[:, None],
        oh_a,
        oh_b,
    ]
    if token_pred is not None:
        cols.append((token_pred[rows, b] - token_pred[rows, a])[:, None])
    if extra is not None:
        cols.append((extra[rows, b] - extra[rows, a])[:, None])
    return np.concatenate(cols, axis=1)


def calibrate_boundary(
    logits: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    forced_losses: np.ndarray,
    token_pred: Optional[np.ndarray] = None,
    extra: Optional[np.ndarray] = None,
) -> Dict[str, Union[np.ndarray, int, float, bool]]:
    """Calibrate boundary-swap ridge regression on eligible DEV rows (margin <= q20, distinct logits)."""
    logits_f = _as_float64(logits, "logits", 2)
    n = logits_f.shape[0]
    if n < 1 or logits_f.shape[1] != _N_EXPERTS:
        raise ValueError(f"logits must have shape (N>=1, {_N_EXPERTS}), got {logits_f.shape}")

    a_i = _as_pair_idx(a, "a", n)
    b_i = _as_pair_idx(b, "b", n)
    losses_f = _as_float64(forced_losses, "forced_losses", 2)
    if losses_f.shape != (n, _N_PAIRS):
        raise ValueError(f"forced_losses must have shape ({n}, {_N_PAIRS}), got {losses_f.shape}")
    tok_f = _as_optional_pred(token_pred, "token_pred", n)
    ext_f = _as_optional_pred(extra, "extra", n)

    margin, d01, d23, distinct = _sorted_gaps(logits_f)
    cutoff = float(np.quantile(margin, _QUANTILE))
    eligible = distinct & (margin <= cutoff)
    n_fit = int(eligible.sum())
    if n_fit < 1:
        raise ValueError("no eligible calibration rows with distinct logits and margin <= cutoff")

    x_all = _design_matrix(margin, d01, d23, a_i, b_i, tok_f, ext_f)
    x_fit = x_all[eligible]
    p = x_fit.shape[1]

    mean = np.zeros(p, dtype=np.float64)
    std = np.ones(p, dtype=np.float64)
    mean[1:] = x_fit[:, 1:].mean(axis=0)
    raw_std = x_fit[:, 1:].std(axis=0)
    std[1:] = np.where(raw_std == 0.0, 1.0, raw_std)

    xs_fit = (x_fit - mean[None, :]) / std[None, :]
    rows_fit = np.nonzero(eligible)[0]
    y_fit = losses_f[rows_fit, b_i[eligible]] - losses_f[rows_fit, a_i[eligible]]

    pen = np.full(p, _RIDGE, dtype=np.float64)
    pen[0] = 0.0
    weight = np.linalg.solve(xs_fit.T @ xs_fit + np.diag(pen), xs_fit.T @ y_fit)

    return {
        "cutoff": cutoff,
        "mean": mean,
        "std": std,
        "weight": weight,
        "use_token_pred": bool(tok_f is not None),
        "use_extra": bool(ext_f is not None),
        "fit_count": n_fit,
    }


def apply_boundary(
    fit: Dict[str, Union[np.ndarray, int, float, bool]],
    logits: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    token_pred: Optional[np.ndarray] = None,
    extra: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply calibrated boundary gate without reading labels; swap to b iff eligible and predicted < 0."""
    cutoff = float(fit["cutoff"])
    mean = _as_float64(fit["mean"], "fit['mean']", 1)
    std = _as_float64(fit["std"], "fit['std']", 1)
    weight = _as_float64(fit["weight"], "fit['weight']", 1)
    use_token_pred = bool(fit["use_token_pred"])
    use_extra = bool(fit["use_extra"])

    logits_f = _as_float64(logits, "logits", 2)
    n = logits_f.shape[0]
    if n < 1 or logits_f.shape[1] != _N_EXPERTS:
        raise ValueError(f"logits must have shape (N>=1, {_N_EXPERTS}), got {logits_f.shape}")

    a_i = _as_pair_idx(a, "a", n)
    b_i = _as_pair_idx(b, "b", n)
    tok_f = _as_optional_pred(token_pred, "token_pred", n)
    ext_f = _as_optional_pred(extra, "extra", n)

    if use_token_pred != (tok_f is not None):
        raise ValueError(f"token_pred presence mismatch: fit expects use_token_pred={use_token_pred}")
    if use_extra != (ext_f is not None):
        raise ValueError(f"extra presence mismatch: fit expects use_extra={use_extra}")

    margin, d01, d23, distinct = _sorted_gaps(logits_f)
    eligible = distinct & (margin <= cutoff)

    x_all = _design_matrix(margin, d01, d23, a_i, b_i, tok_f, ext_f)
    p = x_all.shape[1]
    if mean.shape != (p,) or std.shape != (p,) or weight.shape != (p,):
        raise ValueError(
            f"fit parameter shapes must be ({p},), got {mean.shape}, {std.shape}, {weight.shape}"
        )

    xs = (x_all - mean[None, :]) / std[None, :]
    predicted = xs @ weight
    choice = np.where(eligible & (predicted < 0.0), b_i, a_i).astype(np.int64)
    return choice, predicted, eligible
