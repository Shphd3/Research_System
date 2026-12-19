"""Pure NumPy statistical utilities for frozen-model low-rank experiments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["effective_rank", "summarize"]

_NEG_REL_TOL = 1e-9
_CHUNK_ELEM_BUDGET = 2_000_000


def _validate_ranks(ranks: Any) -> list[int]:
    """Validate distinct positive integer ranks and return them as Python ints."""
    if isinstance(ranks, (str, bytes, set, frozenset, dict)):
        raise ValueError("ranks must be a 1D sequence of positive integers.")

    if isinstance(ranks, np.ndarray):
        if ranks.ndim != 1 or ranks.size == 0:
            raise ValueError("ranks must be a non-empty 1D sequence.")
        if ranks.dtype == np.bool_:
            raise ValueError("ranks must contain integers, not booleans.")
        if np.issubdtype(ranks.dtype, np.integer):
            rank_list = [int(r) for r in ranks.tolist()]
        elif ranks.dtype == object:
            rank_list = []
            for item in ranks.tolist():
                if isinstance(item, (bool, np.bool_)) or not isinstance(
                    item, (int, np.integer)
                ):
                    raise ValueError("ranks must contain positive integers.")
                rank_list.append(int(item))
        else:
            raise ValueError("ranks must contain positive integers.")
    else:
        try:
            items = list(ranks)
        except TypeError as exc:
            raise ValueError(
                "ranks must be a 1D sequence of positive integers."
            ) from exc
        if len(items) == 0:
            raise ValueError("ranks must be a non-empty 1D sequence.")
        rank_list = []
        for item in items:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, np.integer)
            ):
                raise ValueError("ranks must contain positive integers.")
            rank_list.append(int(item))

    if any(r <= 0 for r in rank_list):
        raise ValueError("ranks must be strictly positive integers.")
    if len(set(rank_list)) != len(rank_list):
        raise ValueError("ranks must be distinct.")
    return rank_list


def _validate_delta(delta: Any, n_ranks: int) -> np.ndarray:
    """Validate a finite 2D real array of shape [n_ranks, n_sequences]."""
    if isinstance(delta, (str, bytes)):
        raise ValueError("delta must be a 2D real numeric array.")
    try:
        raw = np.asarray(delta)
    except (TypeError, ValueError) as exc:
        raise ValueError("delta must be a 2D real numeric array.") from exc

    if raw.ndim != 2:
        raise ValueError("delta must be a 2D array with shape [n_ranks, n_sequences].")
    if raw.shape[0] != n_ranks or raw.shape[1] == 0:
        raise ValueError(
            "delta shape must be [len(ranks), n_sequences] with n_sequences >= 1."
        )
    if (
        raw.dtype == np.bool_
        or np.iscomplexobj(raw)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError("delta must contain real numeric values.")

    if isinstance(delta, (list, tuple)):
        for row in delta:
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_:
                    raise ValueError("delta must not contain boolean values.")
            elif isinstance(row, (list, tuple)) and any(
                isinstance(v, (bool, np.bool_)) for v in row
            ):
                raise ValueError("delta must not contain boolean values.")

    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("delta values must all be finite.")
    return arr


def effective_rank(eigenvalues: Any) -> float:
    """Compute effective rank exp(H(p)) for 1D non-negative covariance eigenvalues.

    Returns 0.0 when all eigenvalues are zero. Small negative rounding errors
    within 1e-9 * max(eigenvalues) are clipped to zero; larger negative values,
    non-finite entries, non-real/boolean inputs, or non-1D/empty shapes raise
    ValueError.
    """
    if isinstance(eigenvalues, (str, bytes)):
        raise ValueError("eigenvalues must be a 1D real numeric array.")

    if isinstance(eigenvalues, np.ndarray):
        raw = eigenvalues
    else:
        try:
            raw = np.asarray(eigenvalues)
        except (TypeError, ValueError) as exc:
            raise ValueError("eigenvalues must be a 1D real numeric array.") from exc

    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("eigenvalues must be a non-empty 1D array.")
    if (
        raw.dtype == np.bool_
        or np.iscomplexobj(raw)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError("eigenvalues must contain real numeric values.")

    if isinstance(eigenvalues, (list, tuple)):
        if any(isinstance(v, (bool, np.bool_)) for v in eigenvalues):
            raise ValueError("eigenvalues must not contain boolean values.")

    vals = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("eigenvalues must all be finite.")

    max_val = float(np.max(vals))
    min_val = float(np.min(vals))
    if max_val < 0.0 or min_val < -_NEG_REL_TOL * max_val:
        raise ValueError(
            "eigenvalues contain negative values exceeding 1e-9 * max(eigenvalues)."
        )
    if max_val == 0.0:
        return 0.0

    scaled = np.clip(vals, 0.0, None) / max_val
    probs = scaled / float(np.sum(scaled))
    pos = probs[probs > 0.0]
    entropy = -float(np.sum(pos * np.log(pos)))
    if entropy < 0.0:
        entropy = 0.0
    return float(np.exp(entropy))


def summarize(
    ranks: Any,
    delta: Any,
    tol: float = 0.010,
    seed: int | None = 1216,
    draws: int = 2000,
) -> dict[str, Any]:
    """Summarize paired per-sequence loss deltas across tested low-rank settings.

    Args:
        ranks: Unsorted or sorted 1D sequence of distinct positive integer ranks.
        delta: 2D array of shape [len(ranks), n_sequences] containing finite
            paired per-sequence mean loss deltas aligned with ``ranks``.
        tol: Finite threshold; a rank passes when its mean delta <= ``tol``.
        seed: Non-negative integer seed (or None) for ``np.random.default_rng``.
        draws: Positive integer number of paired bootstrap resamples.

    Returns:
        JSON-serializable dict with keys:
        - ``ranks``: Ascending list of tested integer ranks.
        - ``means``: Mean deltas aligned with ascending ``ranks``.
        - ``minimum``: Smallest tested rank with mean <= ``tol``, or None.
        - ``stable``: Smallest tested rank where it and all higher tested ranks
          have mean <= ``tol`` (without assuming monotonicity), or None.
        - ``left_censored``: Whether the lowest tested rank passes (mean <= ``tol``).
        - ``reversals``: Count of adjacent ascending-rank pairs where mean
          strictly increases.
        - ``ci``: Two-element list ``[low, high]`` for the 2.5% and 97.5%
          quantiles of bootstrapped ``stable`` using paired sequence resampling
          (shared indices across all ranks per draw). Non-passing draws are
          treated as +inf and serialized as None. Quantiles use the discrete
          inverse-empirical-CDF order statistic ``x_(ceil(q * draws))``
          (0-based indices ``(draws - 1) // 40`` for q=0.025 and
          ``(39 * draws - 1) // 40`` for q=0.975 on sorted draws).
        - ``miss_rate``: Fraction of bootstrap draws with no passing ``stable`` rank.
    """
    rank_list = _validate_ranks(ranks)
    delta_arr = _validate_delta(delta, len(rank_list))

    if isinstance(tol, (bool, np.bool_)) or np.iscomplexobj(tol):
        raise ValueError("tol must be a finite real scalar.")
    if not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError("tol must be a finite real scalar.")
    tol_val = float(tol)
    if not math.isfinite(tol_val):
        raise ValueError("tol must be finite.")

    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)):
        raise ValueError("draws must be a positive integer.")
    draws_int = int(draws)
    if draws_int <= 0:
        raise ValueError("draws must be a positive integer.")

    if seed is None:
        rng = np.random.default_rng()
    else:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be a non-negative integer or None.")
        seed_int = int(seed)
        if seed_int < 0:
            raise ValueError("seed must be a non-negative integer or None.")
        rng = np.random.default_rng(seed_int)

    order = sorted(range(len(rank_list)), key=rank_list.__getitem__)
    sorted_ranks = [rank_list[i] for i in order]
    sorted_delta = delta_arr[order, :]
    n_ranks, n_seqs = sorted_delta.shape

    means_arr = np.mean(sorted_delta, axis=1, dtype=np.float64)
    if not np.all(np.isfinite(means_arr)):
        raise ValueError("delta means must be finite.")
    passed = means_arr <= tol_val

    passing_idx = np.flatnonzero(passed)
    minimum: int | None = (
        sorted_ranks[int(passing_idx[0])] if passing_idx.size > 0 else None
    )

    suffix_all = np.logical_and.accumulate(passed[::-1])[::-1]
    stable: int | None = (
        sorted_ranks[int(np.argmax(suffix_all))] if bool(suffix_all[-1]) else None
    )

    left_censored = bool(passed[0])
    reversals = int(np.sum(np.diff(means_arr) > 0.0))

    # Paired bootstrap: share resampled sequence indices across all ranks per draw.
    # Encode stable rank by its sorted index in [0, n_ranks - 1], and +inf as n_ranks.
    boot_stable_idx = np.empty(draws_int, dtype=np.intp)
    chunk_size = max(1, min(draws_int, _CHUNK_ELEM_BUDGET // max(n_ranks * n_seqs, 1)))

    for start in range(0, draws_int, chunk_size):
        stop = min(start + chunk_size, draws_int)
        c = stop - start
        idx = rng.integers(0, n_seqs, size=(c, n_seqs))
        chunk_means = np.mean(sorted_delta[:, idx], axis=2, dtype=np.float64).T
        chunk_passed = chunk_means <= tol_val
        chunk_suffix = np.logical_and.accumulate(chunk_passed[:, ::-1], axis=1)[:, ::-1]
        has_stable = chunk_suffix[:, -1]
        first_stable = np.argmax(chunk_suffix, axis=1)
        boot_stable_idx[start:stop] = np.where(has_stable, first_stable, n_ranks)

    miss_rate = float(np.mean(boot_stable_idx == n_ranks))
    boot_stable_idx.sort()

    # Discrete inverse-empirical-CDF order statistics for q = 2.5% (1/40) and 97.5% (39/40).
    lo_pos = (draws_int - 1) // 40
    hi_pos = (39 * draws_int - 1) // 40
    lo_idx = int(boot_stable_idx[lo_pos])
    hi_idx = int(boot_stable_idx[hi_pos])
    ci: list[int | None] = [
        None if lo_idx == n_ranks else sorted_ranks[lo_idx],
        None if hi_idx == n_ranks else sorted_ranks[hi_idx],
    ]

    return {
        "ranks": sorted_ranks,
        "means": [float(m) for m in means_arr.tolist()],
        "minimum": minimum,
        "stable": stable,
        "left_censored": left_censored,
        "reversals": reversals,
        "ci": ci,
        "miss_rate": miss_rate,
    }
