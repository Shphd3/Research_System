"""Independent NumPy verification for natural-text streams, rarity/first-occurrence masks, and metrics."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = ["train_audit", "masks", "verify"]

_BRIEF_SLICES = (
    ("tail", "tail_n", "tail_nll"),
    ("first", "first_n", "first_nll"),
    ("tail_first", "tail_first_n", "tail_first_nll"),
    ("tail_seen", "tail_seen_n", "tail_seen_nll"),
)


def train_audit(
    bank: np.ndarray,
    plan: Optional[np.ndarray],
    groups: np.ndarray,
    rows: int,
    batch: int,
    seed: int,
) -> Tuple[str, np.ndarray, np.ndarray]:
    """Recompute exact training stream SHA256, per-step token counts, and cumulative tail token counts."""
    assert isinstance(bank, np.ndarray) and bank.ndim == 2 and bank.dtype == np.uint16
    N, L = bank.shape
    assert N >= 1 and L >= 2
    T = L - 1

    assert isinstance(groups, np.ndarray) and groups.ndim == 1 and groups.shape[0] >= 1
    assert np.issubdtype(groups.dtype, np.integer) and int(groups.min()) >= 0
    assert int(bank.max()) < groups.shape[0]

    if plan is None:
        plan_arr = np.arange(N, dtype=np.int64)
    else:
        assert isinstance(plan, np.ndarray) and plan.ndim == 1 and plan.shape[0] >= 1
        assert np.issubdtype(plan.dtype, np.integer)
        assert int(plan.min()) >= 0 and int(plan.max()) < N
        assert np.unique(plan).size == plan.size
        plan_arr = plan

    assert not isinstance(rows, bool) and isinstance(rows, int) and 1 <= rows <= len(plan_arr)
    assert not isinstance(batch, bool) and isinstance(batch, int) and batch >= 1
    assert not isinstance(seed, bool) and isinstance(seed, int) and seed >= 0

    order = np.random.default_rng(seed).permutation(len(plan_arr))[:rows]
    ids = plan_arr[order]

    # Hash exact ordered unpadded rows (including column 0) in C-contiguous uint16 order
    host = np.ascontiguousarray(bank[ids], dtype=np.uint16)
    stream = hashlib.sha256(host.tobytes(order="C")).hexdigest()

    steps = (rows + batch - 1) // batch
    _, rem = divmod(rows, batch)
    step_rows = np.full(steps, batch, dtype=np.int64)
    if rem:
        step_rows[-1] = rem
    counts = step_rows * T

    is_tail = groups >= 2
    tail_per_row = is_tail[host[:, 1:]].sum(axis=1, dtype=np.int64)
    padded_tail = np.zeros(steps * batch, dtype=np.int64)
    padded_tail[:rows] = tail_per_row
    tail_count = np.cumsum(padded_tail.reshape(steps, batch).sum(axis=1), dtype=np.int64)

    return stream, counts, tail_count


def masks(rows: np.ndarray, groups: np.ndarray) -> Dict[str, np.ndarray]:
    """Build [M, T] bool evaluation masks via column-by-column vocabulary seen-table updates."""
    assert isinstance(rows, np.ndarray) and rows.ndim == 2 and rows.dtype == np.uint16
    M, L = rows.shape
    assert M >= 1 and L >= 2
    T = L - 1

    assert isinstance(groups, np.ndarray) and groups.ndim == 1 and groups.shape[0] >= 1
    assert np.issubdtype(groups.dtype, np.integer) and int(groups.min()) >= 0
    V = int(groups.shape[0])
    assert int(rows.max()) < V

    first = np.empty((M, T), dtype=np.bool_)
    chunk_rows = max(1, min(M, (16 << 20) // V))
    for start in range(0, M, chunk_rows):
        end = min(start + chunk_rows, M)
        block = rows[start:end]
        c = end - start
        seen_tbl = np.zeros((c, V), dtype=np.bool_)
        row_idx = np.arange(c)
        for j in range(T):
            seen_tbl[row_idx, block[:, j]] = True
            first[start:end, j] = ~seen_tbl[row_idx, block[:, j + 1]]

    targets = rows[:, 1:]
    all_m = np.ones((M, T), dtype=np.bool_)
    tail_m = groups[targets] >= 2
    common_m = ~tail_m
    seen_m = ~first

    return {
        "all": all_m,
        "common": common_m,
        "tail": tail_m,
        "first": first,
        "seen": seen_m,
        "tail_first": tail_m & first,
        "tail_seen": tail_m & seen_m,
    }


def verify(
    rows: np.ndarray,
    panels: Dict[str, np.ndarray],
    loss: np.ndarray,
    pred: np.ndarray,
    brief: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-sample per-panel (counts, nll_sums, hits) and verify reported brief statistics."""
    assert isinstance(rows, np.ndarray) and rows.ndim == 2 and rows.dtype == np.uint16
    M, L = rows.shape
    assert M >= 1 and L >= 2
    T = L - 1

    assert isinstance(panels, dict) and len(panels) >= 1
    for mask in panels.values():
        assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (M, T)
    assert panels["all"].all()

    assert isinstance(loss, np.ndarray) and loss.dtype == np.float32 and loss.shape == (M, T)
    assert np.isfinite(loss).all() and float(loss.min()) >= 0.0

    assert isinstance(pred, np.ndarray) and pred.dtype == np.uint16 and pred.shape == (M, T)
    assert isinstance(brief, dict)

    targets = rows[:, 1:]
    correct = pred == targets
    loss64 = loss.astype(np.float64)

    P = len(panels)
    counts = np.empty((P, M), dtype=np.int64)
    nll_sums = np.empty((P, M), dtype=np.float64)
    hits = np.empty((P, M), dtype=np.int64)
    idx_of: Dict[str, int] = {}

    for p_idx, (name, mask) in enumerate(panels.items()):
        idx_of[name] = p_idx
        counts[p_idx] = mask.sum(axis=1, dtype=np.int64)
        nll_sums[p_idx] = np.where(mask, loss64, 0.0).sum(axis=1, dtype=np.float64)
        hits[p_idx] = (mask & correct).sum(axis=1, dtype=np.int64)

    # Verify 'all' summary: n, nll, acc
    all_i = idx_of["all"]
    n_all = int(counts[all_i].sum())
    assert n_all == M * T
    b_n = brief["n"]
    assert not isinstance(b_n, bool) and isinstance(b_n, (int, np.integer)) and int(b_n) == n_all

    b_nll = brief["nll"]
    assert not isinstance(b_nll, bool) and isinstance(b_nll, (int, float, np.number))
    assert math.isfinite(float(b_nll)) and abs(float(b_nll) - float(nll_sums[all_i].sum() / n_all)) <= 1e-8

    b_acc = brief["acc"]
    assert not isinstance(b_acc, bool) and isinstance(b_acc, (int, float, np.number))
    assert math.isfinite(float(b_acc)) and abs(float(b_acc) - float(hits[all_i].sum() / n_all)) <= 1e-8

    # Verify slice summaries: exact token counts, float64 mean within 1e-8 (0 when denominator is 0)
    for panel_name, n_key, nll_key in _BRIEF_SLICES:
        pi = idx_of[panel_name]
        cnt = int(counts[pi].sum())
        bc = brief[n_key]
        assert not isinstance(bc, bool) and isinstance(bc, (int, np.integer)) and int(bc) == cnt

        bv = brief[nll_key]
        assert not isinstance(bv, bool) and isinstance(bv, (int, float, np.number))
        assert math.isfinite(float(bv))
        if cnt == 0:
            assert float(bv) == 0.0
        else:
            expected_mean = float(nll_sums[pi].sum() / cnt)
            assert abs(float(bv) - expected_mean) <= 1e-8

    return counts, nll_sums, hits
