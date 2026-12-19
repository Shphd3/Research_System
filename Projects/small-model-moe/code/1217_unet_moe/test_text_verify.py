from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from text_verify import masks, train_audit, verify


def _loop_masks_and_verify(
    rows: np.ndarray,
    groups: np.ndarray,
    loss: np.ndarray,
    pred: np.ndarray,
):
    """Independent per-row, per-token reference implementation."""
    M, L = rows.shape
    T = L - 1
    names = ["all", "common", "tail", "first", "seen", "tail_first", "tail_seen"]
    ref_masks: Dict[str, np.ndarray] = {k: np.zeros((M, T), dtype=np.bool_) for k in names}
    ref_counts = np.zeros((len(names), M), dtype=np.int64)
    ref_nll_sums = np.zeros((len(names), M), dtype=np.float64)
    ref_hits = np.zeros((len(names), M), dtype=np.int64)

    for i in range(M):
        seen_tokens = set()
        for j in range(T):
            seen_tokens.add(int(rows[i, j]))
            tgt = int(rows[i, j + 1])
            is_tail = int(groups[tgt]) >= 2
            is_first = tgt not in seen_tokens
            flags = {
                "all": True,
                "common": not is_tail,
                "tail": is_tail,
                "first": is_first,
                "seen": not is_first,
                "tail_first": is_tail and is_first,
                "tail_seen": is_tail and (not is_first),
            }
            lval = float(loss[i, j])
            hit = int(int(pred[i, j]) == tgt)
            for p_idx, name in enumerate(names):
                if flags[name]:
                    ref_masks[name][i, j] = True
                    ref_counts[p_idx, i] += 1
                    ref_nll_sums[p_idx, i] += lval
                    ref_hits[p_idx, i] += hit

    def _mean(p_idx: int) -> float:
        c = int(ref_counts[p_idx].sum())
        return 0.0 if c == 0 else float(ref_nll_sums[p_idx].sum() / c)

    n_all = int(ref_counts[0].sum())
    brief = {
        "n": n_all,
        "nll": _mean(0),
        "acc": float(ref_hits[0].sum() / n_all),
        "tail_n": int(ref_counts[2].sum()),
        "tail_nll": _mean(2),
        "first_n": int(ref_counts[3].sum()),
        "first_nll": _mean(3),
        "tail_first_n": int(ref_counts[5].sum()),
        "tail_first_nll": _mean(5),
        "tail_seen_n": int(ref_counts[6].sum()),
        "tail_seen_nll": _mean(6),
    }
    return ref_masks, ref_counts, ref_nll_sums, ref_hits, brief


def test_train_audit_hash_tail_batch_plan_and_zero_token():
    # Token 0 is bucket 2 (tail), confirming 0 is valid and counted in tail_count
    groups = np.array([2, 0, 1, 2, 3, 0, 1, 4], dtype=np.int32)
    bank = np.array(
        [
            [1, 0, 2, 0, 3],
            [0, 1, 0, 4, 5],
            [6, 7, 1, 2, 0],
            [2, 2, 0, 3, 4],
            [3, 4, 5, 6, 7],
            [7, 6, 5, 4, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint16,
    )

    # 1) plan=None, partial final batch: rows=5, batch=3 -> steps=2, counts=[12, 8]
    stream, counts, tail_count = train_audit(bank, None, groups, rows=5, batch=3, seed=700017)
    perm = np.random.default_rng(700017).permutation(len(bank))[:5]
    expected_host = np.ascontiguousarray(bank[perm], dtype=np.uint16)
    assert stream == hashlib.sha256(expected_host.tobytes(order="C")).hexdigest()
    assert np.array_equal(counts, np.array([12, 8], dtype=np.int64))

    # Independent per-step tail count loop (no dropped tail batch, no padding targets)
    step0_tail = sum(int(groups[int(t)] >= 2) for row in expected_host[:3] for t in row[1:])
    step1_tail = sum(int(groups[int(t)] >= 2) for row in expected_host[3:5] for t in row[1:])
    assert np.array_equal(tail_count, np.array([step0_tail, step0_tail + step1_tail], dtype=np.int64))

    # Changing column 0 of a selected row MUST change stream (proves first token is hashed)
    bank_col0 = bank.copy()
    first_sel = int(perm[0])
    bank_col0[first_sel, 0] = (bank_col0[first_sel, 0] + 1) % len(groups)
    stream_col0, counts_col0, tail_col0 = train_audit(bank_col0, None, groups, rows=5, batch=3, seed=700017)
    assert stream_col0 != stream
    assert np.array_equal(counts_col0, counts)
    assert np.array_equal(tail_col0, tail_count)

    # 2) Explicit plan with len(plan)=6 < N=7, partial final batch rows=5, batch=2 -> counts=[8, 8, 4]
    plan = np.array([6, 4, 2, 0, 5, 1], dtype=np.int32)
    s_p, c_p, t_p = train_audit(bank, plan, groups, rows=5, batch=2, seed=42)
    ord_p = np.random.default_rng(42).permutation(len(plan))[:5]
    host_p = np.ascontiguousarray(bank[plan[ord_p]], dtype=np.uint16)
    assert s_p == hashlib.sha256(host_p.tobytes(order="C")).hexdigest()
    assert np.array_equal(c_p, np.array([8, 8, 4], dtype=np.int64))
    st = [
        sum(int(groups[int(tok)] >= 2) for row in host_p[0:2] for tok in row[1:]),
        sum(int(groups[int(tok)] >= 2) for row in host_p[2:4] for tok in row[1:]),
        sum(int(groups[int(tok)] >= 2) for row in host_p[4:5] for tok in row[1:]),
    ]
    assert np.array_equal(t_p, np.cumsum(st, dtype=np.int64))


def test_masks_token_loop_reference_and_partitions():
    groups = np.array([2, 0, 1, 2, 3, 0, 1, 2, 0, 4], dtype=np.int32)
    rows = np.array(
        [
            [0, 0, 1, 0, 1, 2],  # token 0 repeated then unseen 1,2
            [5, 7, 5, 7, 9, 0],  # cross-row isolation: 0 is first in row 1
            [3, 3, 3, 3, 3, 3],  # all seen, all tail
            [2, 1, 5, 6, 8, 1],  # all common, mostly first
        ],
        dtype=np.uint16,
    )
    loss = np.ones((4, 5), dtype=np.float32)
    pred = rows[:, 1:].copy()
    ref_m, _, _, _, _ = _loop_masks_and_verify(rows, groups, loss, pred)

    got = masks(rows, groups)
    assert list(got.keys()) == ["all", "common", "tail", "first", "seen", "tail_first", "tail_seen"]
    for name, arr in got.items():
        assert arr.dtype == np.bool_ and arr.shape == (4, 5)
        assert np.array_equal(arr, ref_m[name])

    # Partition invariants
    assert np.array_equal(got["common"] ^ got["tail"], got["all"])
    assert np.array_equal(got["first"] ^ got["seen"], got["all"])
    assert np.array_equal(got["tail_first"] ^ got["tail_seen"], got["tail"])

    # Randomized comparison against independent token loop
    rng = np.random.default_rng(123)
    rand_groups = rng.integers(0, 5, size=25, dtype=np.int64)
    rand_rows = rng.integers(0, 25, size=(19, 12), dtype=np.uint16)
    rand_loss = rng.uniform(0.0, 4.0, size=(19, 11)).astype(np.float32)
    rand_pred = rng.integers(0, 25, size=(19, 11), dtype=np.uint16)
    ref_rm, _, _, _, _ = _loop_masks_and_verify(rand_rows, rand_groups, rand_loss, rand_pred)
    got_r = masks(rand_rows, rand_groups)
    for name in ref_rm:
        assert np.array_equal(got_r[name], ref_rm[name])


def test_verify_token_loop_reference_and_zero_denominator_slices():
    rng = np.random.default_rng(77)
    groups = np.array([2, 0, 1, 0, 1, 3, 0, 1, 2, 4], dtype=np.int32)
    rows = np.array(
        [
            [1, 0, 1, 0, 5],
            [5, 5, 5, 5, 5],
            [2, 3, 4, 6, 7],
            [8, 9, 8, 9, 0],
            [1, 1, 2, 2, 1],
        ],
        dtype=np.uint16,
    )
    loss = rng.uniform(0.0, 5.0, size=(5, 4)).astype(np.float32)
    pred = rows[:, 1:].copy()
    pred[0, 1] = (pred[0, 1] + 1) % len(groups)
    pred[3, 0] = (pred[3, 0] + 1) % len(groups)
    pred[4, 2] = (pred[4, 2] + 1) % len(groups)

    ref_m, ref_c, ref_s, ref_h, brief = _loop_masks_and_verify(rows, groups, loss, pred)
    panels = masks(rows, groups)
    counts, nll_sums, hits = verify(rows, panels, loss, pred, brief)

    assert counts.shape == (7, 5) and counts.dtype == np.int64
    assert nll_sums.shape == (7, 5) and nll_sums.dtype == np.float64
    assert hits.shape == (7, 5) and hits.dtype == np.int64
    assert np.array_equal(counts, ref_c)
    np.testing.assert_allclose(nll_sums, ref_s, rtol=1e-12, atol=1e-12)
    assert np.array_equal(hits, ref_h)

    # Tolerance boundary: 5e-9 accepted, 2e-8 rejected
    verify(rows, panels, loss, pred, {**brief, "tail_nll": brief["tail_nll"] + 5e-9})
    with pytest.raises(AssertionError):
        verify(rows, panels, loss, pred, {**brief, "tail_nll": brief["tail_nll"] + 2e-8})

    # Zero-denominator slice 1: no tail tokens (row 2 only)
    rows_nt = rows[2:3]
    loss_nt = loss[2:3]
    pred_nt = pred[2:3]
    _, ref_cnt, ref_snt, ref_hnt, brief_nt = _loop_masks_and_verify(rows_nt, groups, loss_nt, pred_nt)
    assert brief_nt["tail_n"] == 0 and brief_nt["tail_nll"] == 0.0
    assert brief_nt["first_n"] == 4
    c_nt, s_nt, h_nt = verify(rows_nt, masks(rows_nt, groups), loss_nt, pred_nt, brief_nt)
    assert np.array_equal(c_nt, ref_cnt)
    np.testing.assert_allclose(s_nt, ref_snt, rtol=1e-12, atol=1e-12)
    assert np.array_equal(h_nt, ref_hnt)

    # Zero-denominator slice 2: no first tokens (row 1: [5,5,5,5,5])
    rows_nf = rows[1:2]
    loss_nf = loss[1:2]
    pred_nf = pred[1:2]
    _, _, _, _, brief_nf = _loop_masks_and_verify(rows_nf, groups, loss_nf, pred_nf)
    assert brief_nf["first_n"] == 0 and brief_nf["first_nll"] == 0.0
    assert brief_nf["tail_seen_n"] == 4
    verify(rows_nf, masks(rows_nf, groups), loss_nf, pred_nf, brief_nf)


def test_invalid_shapes_dtypes_and_tampered_stats():
    groups = np.array([0, 1, 2, 3, 0, 1], dtype=np.int32)
    bank = np.array([[0, 1, 2, 3], [2, 3, 4, 5], [1, 2, 2, 3]], dtype=np.uint16)
    loss = np.array([[0.5, 1.0, 1.5], [0.2, 0.4, 0.6], [1.1, 0.0, 2.2]], dtype=np.float32)
    pred = bank[:, 1:].copy()
    panels = masks(bank, groups)
    _, _, _, _, brief = _loop_masks_and_verify(bank, groups, loss, pred)
    assert brief["tail_first_n"] > 0 and brief["tail_seen_n"] > 0

    # train_audit invalid inputs
    with pytest.raises(AssertionError):
        train_audit(bank.astype(np.int32), None, groups, rows=2, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank[:, :1], None, groups, rows=2, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, np.array([0, 0], dtype=np.int32), groups, rows=2, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, np.array([0, 3], dtype=np.int32), groups, rows=2, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, None, groups, rows=0, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, None, groups, rows=4, batch=2, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, None, groups, rows=2, batch=0, seed=0)
    with pytest.raises(AssertionError):
        train_audit(bank, None, np.array([-1, 0, 1, 2, 0, 1], dtype=np.int32), rows=2, batch=2, seed=0)
    bad_bank = bank.copy()
    bad_bank[0, 0] = 6
    with pytest.raises(AssertionError):
        train_audit(bad_bank, None, groups, rows=2, batch=2, seed=0)

    # masks invalid inputs
    with pytest.raises(AssertionError):
        masks(bank.astype(np.int64), groups)
    with pytest.raises(AssertionError):
        masks(bank[:, :1], groups)
    with pytest.raises(AssertionError):
        masks(bad_bank, groups)

    # verify invalid shapes / dtypes / non-finite / negative loss
    with pytest.raises(AssertionError):
        verify(bank, panels, loss.astype(np.float64), pred, brief)
    with pytest.raises(AssertionError):
        verify(bank, panels, loss[:, :2], pred, brief)
    with pytest.raises(AssertionError):
        verify(bank, panels, loss, pred.astype(np.int64), brief)
    loss_neg = loss.copy()
    loss_neg[0, 0] = -1e-4
    with pytest.raises(AssertionError):
        verify(bank, panels, loss_neg, pred, brief)
    loss_nan = loss.copy()
    loss_nan[0, 0] = np.nan
    with pytest.raises(AssertionError):
        verify(bank, panels, loss_nan, pred, brief)
    loss_inf = loss.copy()
    loss_inf[0, 0] = np.inf
    with pytest.raises(AssertionError):
        verify(bank, panels, loss_inf, pred, brief)
    bad_panels = {**panels, "all": np.zeros((3, 3), dtype=np.bool_)}
    with pytest.raises(AssertionError):
        verify(bank, bad_panels, loss, pred, brief)

    # Missing required brief key exposes KeyError naturally
    brief_missing = {k: v for k, v in brief.items() if k != "tail_nll"}
    with pytest.raises(KeyError):
        verify(bank, panels, loss, pred, brief_missing)

    # Tampered brief statistics rejected
    for tampered in (
        {**brief, "n": brief["n"] + 1},
        {**brief, "nll": brief["nll"] + 1e-6},
        {**brief, "acc": brief["acc"] - 1e-6},
        {**brief, "tail_n": brief["tail_n"] - 1},
        {**brief, "first_n": brief["first_n"] + 1},
        {**brief, "first_nll": brief["first_nll"] + 1e-6},
        {**brief, "tail_first_n": brief["tail_first_n"] + 1},
        {**brief, "tail_first_nll": brief["tail_first_nll"] + 1e-6},
        {**brief, "tail_seen_n": brief["tail_seen_n"] + 1},
        {**brief, "tail_seen_nll": brief["tail_seen_nll"] + 1e-6},
    ):
        with pytest.raises(AssertionError):
            verify(bank, panels, loss, pred, tampered)

    # Tampered zero-denominator brief: non-zero nll when tail_n == 0 must fail
    rows_common_only = np.array([[0, 1, 4, 5]], dtype=np.uint16)
    loss_co = np.array([[0.3, 0.6, 0.9]], dtype=np.float32)
    pred_co = np.array([[1, 4, 5]], dtype=np.uint16)
    _, _, _, _, brief_co = _loop_masks_and_verify(rows_common_only, groups, loss_co, pred_co)
    assert brief_co["tail_n"] == 0
    with pytest.raises(AssertionError):
        verify(rows_common_only, masks(rows_common_only, groups), loss_co, pred_co, {**brief_co, "tail_nll": 1e-9})


if __name__ == "__main__":
    test_train_audit_hash_tail_batch_plan_and_zero_token()
    test_masks_token_loop_reference_and_partitions()
    test_verify_token_loop_reference_and_zero_denominator_slices()
    test_invalid_shapes_dtypes_and_tampered_stats()
    print("All text_verify tests passed.")
