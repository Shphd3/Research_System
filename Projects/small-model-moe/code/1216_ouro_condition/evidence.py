"""Pure-NumPy evidence scoring and group-paired bootstrap statistics."""

from __future__ import annotations

import numpy as np

__all__ = ["score", "paired"]


def _as_real_array(values, name: str, *, allow_bool: bool = False) -> np.ndarray:
    arr = np.asarray(values)
    is_real = np.issubdtype(arr.dtype, np.floating) or np.issubdtype(
        arr.dtype, np.integer
    )
    if allow_bool:
        is_real = is_real or np.issubdtype(arr.dtype, np.bool_)
    if not is_real:
        raise ValueError(f"{name} must have a real numeric dtype")
    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _as_int_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype")
    return arr


def _as_bounded_int_1d(
    values, name: str, *, min_value: int, max_value: int, expected_len: int
) -> np.ndarray:
    arr = _as_int_1d(values, name)
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} does not match {expected_len}")
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        if min_value > 0 and np.any(arr < min_value):
            raise ValueError(f"{name} values must be within [{min_value}, {max_value}]")
        if np.any(arr > max_value):
            raise ValueError(f"{name} values must be within [{min_value}, {max_value}]")
    else:
        if np.any((arr < min_value) | (arr > max_value)):
            raise ValueError(f"{name} values must be within [{min_value}, {max_value}]")
    return arr.astype(np.int64, copy=False)


def score(weights, pred, target) -> dict[str, np.ndarray]:
    """Score attention selection, answer accuracy, joint hits, mass, and margin.

    Parameters
    ----------
    weights:
        Non-negative unnormalized attention weights of shape ``[N, L, H, 4]``.
    pred:
        1D integer array of length ``N`` with predicted record indices in
        ``0..3`` or ``-1`` for out-of-vocabulary answers.
    target:
        1D integer array of length ``N`` with expected record indices in ``0..3``.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with 1D arrays for ``picked``, ``hit``, ``answer``,
        ``joint``, ``mass``, and ``margin``.
    """
    w = _as_real_array(weights, "weights", allow_bool=False)
    if w.ndim != 4:
        raise ValueError("weights must be a 4D array with shape [N, L, H, 4]")
    if w.shape[3] != 4:
        raise ValueError("weights last dimension must be 4")
    if w.shape[0] == 0 or w.shape[1] == 0 or w.shape[2] == 0:
        raise ValueError("weights must be non-empty along all dimensions")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative")

    n_items = w.shape[0]
    pred_arr = _as_bounded_int_1d(
        pred, "pred", min_value=-1, max_value=3, expected_len=n_items
    )
    target_arr = _as_bounded_int_1d(
        target, "target", min_value=0, max_value=3, expected_len=n_items
    )

    mean_w = w.mean(axis=(1, 2), dtype=np.float64)
    if not np.all(np.isfinite(mean_w)):
        raise ValueError("mean weights must be finite")

    max_w = mean_w.max(axis=1)
    is_max = mean_w == max_w[:, None]
    unique_max = is_max.sum(axis=1) == 1
    argmax_idx = np.argmax(mean_w, axis=1).astype(np.int64)
    picked = np.where(unique_max, argmax_idx, -1).astype(np.int64)

    hit = picked == target_arr
    answer = pred_arr == target_arr
    joint = hit & answer

    row_idx = np.arange(n_items)
    mass = mean_w[row_idx, target_arr]

    other_w = mean_w.copy()
    other_w[row_idx, target_arr] = -np.inf
    best_other = other_w.max(axis=1)
    margin = mass - best_other

    return {
        "picked": picked,
        "hit": hit,
        "answer": answer,
        "joint": joint,
        "mass": mass,
        "margin": margin,
    }


def paired(
    x, y, groups, draws: int = 2000, seed: int = 1216
) -> dict[str, float | int]:
    """Compute group-equal-weighted paired difference and bootstrap 95% CI.

    Parameters
    ----------
    x, y:
        1D equal-length numeric (or boolean) arrays.
    groups:
        1D integer array of group labels with the same length as ``x`` and ``y``.
    draws:
        Number of bootstrap resamples (positive integer, default 2000).
    seed:
        Seed passed to ``np.random.default_rng(seed)`` (default 1216).

    Returns
    -------
    dict[str, float | int]
        Python-scalar dictionary with keys ``diff``, ``lo``, ``hi``, and
        ``n_groups``.
    """
    x_arr = _as_real_array(x, "x", allow_bool=True)
    y_arr = _as_real_array(y, "y", allow_bool=True)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x and y must be 1D arrays")
    if x_arr.size == 0 or y_arr.size == 0:
        raise ValueError("x and y must be non-empty")

    g_arr = _as_int_1d(groups, "groups")
    if not (x_arr.shape[0] == y_arr.shape[0] == g_arr.shape[0]):
        raise ValueError("x, y, and groups must have the same length")

    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)):
        raise ValueError("draws must be a positive integer")
    draws_int = int(draws)
    if draws_int <= 0:
        raise ValueError("draws must be positive")

    if isinstance(seed, (bool, np.bool_)) or isinstance(seed, (float, np.floating)):
        raise ValueError("seed must not be bool or float")
    rng = np.random.default_rng(seed)

    delta = x_arr - y_arr
    if not np.all(np.isfinite(delta)):
        raise ValueError("x - y produced non-finite values")

    unique_groups, inv = np.unique(g_arr, return_inverse=True)
    n_groups = int(unique_groups.size)
    counts = np.bincount(inv, minlength=n_groups)
    sums = np.bincount(inv, weights=delta, minlength=n_groups)
    group_means = sums / counts
    if not np.all(np.isfinite(group_means)):
        raise ValueError("group means must be finite")

    diff = float(np.mean(group_means))

    max_elems = 20_000_000
    if draws_int * n_groups <= max_elems:
        idx = rng.integers(0, n_groups, size=(draws_int, n_groups))
        boot = group_means[idx].mean(axis=1)
    else:
        chunk = max(1, max_elems // n_groups)
        boot = np.empty(draws_int, dtype=np.float64)
        for start in range(0, draws_int, chunk):
            end = min(start + chunk, draws_int)
            idx = rng.integers(0, n_groups, size=(end - start, n_groups))
            boot[start:end] = group_means[idx].mean(axis=1)

    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "diff": diff,
        "lo": float(lo),
        "hi": float(hi),
        "n_groups": n_groups,
    }
