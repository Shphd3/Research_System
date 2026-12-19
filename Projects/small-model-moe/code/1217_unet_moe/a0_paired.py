"""Paired sequence-bootstrap NLL interval accounting for matched A0 evaluations."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["paired_summary"]


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_label(label: object, kind: str) -> str:
    if not isinstance(label, str) or len(label) == 0:
        raise ValueError(f"{kind} label must be a non-empty str, got {label!r}")
    return label


def paired_summary(
    losses: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
    comparisons: Sequence[Tuple[str, str]],
    *,
    draws: int = 4096,
    seed: int = 121713,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute position-weighted bucket NLLs and paired sequence-bootstrap 95% CIs."""
    if not isinstance(losses, dict) or len(losses) == 0:
        raise ValueError("losses must be a non-empty dict")
    if not isinstance(masks, dict) or len(masks) == 0:
        raise ValueError("masks must be a non-empty dict")
    if not isinstance(comparisons, (list, tuple)) or len(comparisons) == 0:
        raise ValueError("comparisons must be a non-empty sequence of (model, ref) pairs")
    if not _is_int(draws) or int(draws) < 1:
        raise ValueError(f"draws must be a positive int, got {draws!r}")
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    draws_i = int(draws)
    seed_i = int(seed)

    losses64: Dict[str, np.ndarray] = {}
    shape: Tuple[int, int] | None = None
    for name, arr in losses.items():
        _validate_label(name, "model")
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"loss for {name!r} must be np.ndarray, got {type(arr).__name__}")
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"loss for {name!r} must be non-empty 2D, got shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"loss for {name!r} must be floating, got {arr.dtype}")
        a64 = np.asarray(arr, dtype=np.float64)
        if not np.isfinite(a64).all():
            raise ValueError(f"loss for {name!r} contains non-finite values")
        if (a64 < 0.0).any():
            raise ValueError(f"loss for {name!r} contains negative values")
        if shape is None:
            shape = (int(a64.shape[0]), int(a64.shape[1]))
        elif a64.shape != shape:
            raise ValueError(f"loss for {name!r} has shape {a64.shape}, expected {shape}")
        losses64[name] = a64

    assert shape is not None
    n_seq, n_pos = shape

    mask_info: Dict[str, Tuple[np.ndarray, np.ndarray, int, int]] = {}
    for bucket, m in masks.items():
        _validate_label(bucket, "bucket")
        if not isinstance(m, np.ndarray):
            raise ValueError(f"mask for {bucket!r} must be np.ndarray, got {type(m).__name__}")
        if m.dtype != np.bool_:
            raise ValueError(f"mask for {bucket!r} must have bool dtype, got {m.dtype}")
        if m.shape != (n_seq, n_pos):
            raise ValueError(f"mask for {bucket!r} has shape {m.shape}, expected {(n_seq, n_pos)}")
        row_n = m.sum(axis=1, dtype=np.int64)
        total_n = int(row_n.sum())
        if total_n < 1:
            raise ValueError(f"mask for {bucket!r} has zero active positions")
        seqs = int(np.count_nonzero(row_n > 0))
        mask_info[bucket] = (m, row_n, total_n, seqs)

    comp_pairs: List[Tuple[str, str]] = []
    for item in comparisons:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"each comparison must be a (model, ref) pair, got {item!r}")
        model_name = _validate_label(item[0], "comparison model")
        ref_name = _validate_label(item[1], "comparison ref")
        if model_name not in losses64 or ref_name not in losses64:
            raise ValueError(f"comparison {(model_name, ref_name)!r} references unknown model")
        if model_name == ref_name:
            raise ValueError(f"comparison cannot pair a model with itself: {model_name!r}")
        comp_pairs.append((model_name, ref_name))

    # Single shared sequence-level bootstrap index table (independent of dict/comparison order)
    sample_rows = np.random.default_rng(seed_i).integers(0, n_seq, size=(draws_i, n_seq))

    boot_den_by_bucket: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    for bucket, (_, row_n, _, _) in mask_info.items():
        boot_den = row_n[sample_rows].sum(axis=1, dtype=np.int64)
        valid = boot_den > 0
        valid_draws = int(np.count_nonzero(valid))
        if valid_draws < 1:
            raise ValueError(f"no valid bootstrap draws with positive denominator for bucket {bucket!r}")
        boot_den_by_bucket[bucket] = (boot_den[valid].astype(np.float64), valid, valid_draws)

    model_rows: List[Dict[str, Any]] = []
    for model_name, loss_arr in losses64.items():
        for bucket, (m, _, total_n, _) in mask_info.items():
            nll = float(loss_arr[m].mean(dtype=np.float64))
            model_rows.append(
                {
                    "model": model_name,
                    "bucket": bucket,
                    "n": total_n,
                    "nll": nll,
                }
            )

    comp_rows: List[Dict[str, Any]] = []
    for model_name, ref_name in comp_pairs:
        diff = losses64[model_name] - losses64[ref_name]
        for bucket, (m, row_n, total_n, seqs) in mask_info.items():
            row_diff_sum = np.where(m, diff, 0.0).sum(axis=1, dtype=np.float64)
            delta = float(row_diff_sum.sum() / float(total_n))

            d_masked = diff[m]
            lower = int(np.count_nonzero(d_masked < 0.0))
            higher = int(np.count_nonzero(d_masked > 0.0))
            ties = int(np.count_nonzero(d_masked == 0.0))
            seqs_lower = int(np.count_nonzero(row_diff_sum[row_n > 0] < 0.0))

            valid_den, valid_mask, valid_draws = boot_den_by_bucket[bucket]
            boot_num = row_diff_sum[sample_rows[valid_mask]].sum(axis=1, dtype=np.float64)
            boot_deltas = boot_num / valid_den
            lo, hi = np.percentile(boot_deltas, [2.5, 97.5], method="linear")

            comp_rows.append(
                {
                    "model": model_name,
                    "ref": ref_name,
                    "bucket": bucket,
                    "n": total_n,
                    "seqs": seqs,
                    "delta": delta,
                    "lo": float(lo),
                    "hi": float(hi),
                    "lower": lower,
                    "higher": higher,
                    "ties": ties,
                    "seqs_lower": seqs_lower,
                    "valid_draws": valid_draws,
                }
            )

    return model_rows, comp_rows
