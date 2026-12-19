from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln
import torch

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from function_bank import OperatorMoE, bank, partition


def _reference_score(mat: np.ndarray, alpha: float) -> float:
    d = mat.shape[0]
    total = 0.0
    for u in range(d):
        row_sum = float(mat[u].sum())
        total += float(gammaln(d * alpha) - gammaln(d * alpha + row_sum))
        for v in range(d):
            total += float(gammaln(alpha + mat[u, v]) - gammaln(alpha))
    return total


def _reference_partition(counts: np.ndarray, alpha: float, min_gain: float) -> np.ndarray:
    """Independent brute-force enumerative reference for partition()."""
    arr = np.asarray(counts, dtype=np.float64)
    c_count, d, _ = arr.shape
    out = np.full((c_count,), -1, dtype=np.int64)

    clusters: list[tuple[list[int], np.ndarray]] = []
    for c in range(c_count):
        has_off = any(arr[c, u, v] > 0.0 for u in range(d) for v in range(d) if u != v)
        if has_off:
            clusters.append(([c], arr[c].copy()))

    while len(clusters) >= 2:
        best_gain = -float("inf")
        best_pair: tuple[int, int] | None = None
        scores = [_reference_score(mat, alpha) for _, mat in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                gain = _reference_score(clusters[i][1] + clusters[j][1], alpha) - scores[i] - scores[j]
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (i, j)
        if best_pair is None or not (best_gain > min_gain):
            break
        i, j = best_pair
        merged_members = sorted(clusters[i][0] + clusters[j][0])
        merged_mat = clusters[i][1] + clusters[j][1]
        clusters[i] = (merged_members, merged_mat)
        clusters.pop(j)
        clusters.sort(key=lambda item: item[0][0])

    clusters.sort(key=lambda item: item[0][0])
    for new_id, (members, _) in enumerate(clusters):
        for ctx in members:
            out[ctx] = new_id
    return out


def test_partition_no_samples_and_diag_only() -> None:
    empty = np.zeros((0, 3, 3), dtype=np.int64)
    empty_ids = partition(empty)
    assert empty_ids.shape == (0,)
    assert empty_ids.dtype == np.int64

    counts = np.zeros((4, 3, 3), dtype=np.float64)
    # c=0: empty; c=1: diagonal only; c=2: off-diagonal; c=3: diagonal only
    counts[1] = np.diag([5.0, 2.0, 1.0])
    counts[2, 0, 1] = 4.0
    counts[3] = np.diag([3.0, 0.0, 7.0])
    ids = partition(counts)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, np.array([-1, -1, 0, -1], dtype=np.int64))

    # D=1 has no off-diagonal entries, so every context stays -1.
    d1 = np.array([[[5.0]], [[0.0]]])
    assert np.array_equal(partition(d1), np.array([-1, -1], dtype=np.int64))


def test_partition_non_overlapping_does_not_merge() -> None:
    counts = np.zeros((2, 3, 3), dtype=np.float64)
    counts[0, 0, 1] = 10.0  # only row u=0 observed
    counts[1, 1, 2] = 10.0  # only row u=1 observed
    ids = partition(counts, alpha=0.03, min_gain=0.5)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, np.array([0, 1], dtype=np.int64))


def test_partition_identical_merges_conflict_splits_and_tie_break() -> None:
    # Repeated identical transforms merge; conflicting transforms stay separate.
    counts = np.zeros((5, 3, 3), dtype=np.float64)
    counts[0] = np.diag([8.0, 8.0, 8.0])  # diagonal only -> -1
    # Swap 0<->1 on contexts 1 and 3
    for c in (1, 3):
        counts[c, 0, 1] = 12.0
        counts[c, 1, 0] = 12.0
    # Shift 0->2, 1->2 on contexts 2 and 4 (conflicts with swap)
    for c in (2, 4):
        counts[c, 0, 2] = 12.0
        counts[c, 1, 2] = 12.0

    ids = partition(counts, alpha=0.03, min_gain=0.5)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, np.array([-1, 0, 1, 0, 1], dtype=np.int64))

    # Exact tie-break: pairs (0, 1) and (1, 2) have bit-identical gain > 0.5 while (0, 2) conflicts.
    # Earliest pair (0, 1) must merge first, blocking merge with 2 -> [0, 0, 1].
    tie_counts = np.zeros((3, 3, 3), dtype=np.float64)
    tie_counts[0, 0, 1] = 10.0
    tie_counts[0, 1, 0] = 10.0
    tie_counts[1, 0, 1] = 10.0
    tie_counts[2, 0, 1] = 10.0
    tie_counts[2, 1, 2] = 10.0
    assert np.array_equal(partition(tie_counts, alpha=0.03, min_gain=0.5), np.array([0, 0, 1]))


def test_partition_matches_independent_enumeration() -> None:
    # Case 1: mixed inactive, multi-way merges, partial overlaps, and conflicts.
    counts_a = np.zeros((7, 3, 3), dtype=np.float64)
    counts_a[0] = np.diag([4.0, 4.0, 0.0])  # inactive
    counts_a[1, 0, 2] = 9.0
    counts_a[1, 1, 0] = 6.0
    counts_a[2, 0, 1] = 8.0
    counts_a[2, 2, 1] = 8.0
    counts_a[3, 0, 2] = 7.0
    counts_a[3, 1, 0] = 5.0
    counts_a[4, 2, 0] = 10.0  # disjoint from c1/c3 on row 2
    counts_a[5, 0, 1] = 6.0
    counts_a[5, 2, 1] = 7.0
    counts_a[6, 0, 2] = 5.0  # agrees with c1/c3 on row 0

    for alpha in (0.03, 0.2):
        for min_gain in (0.1, 0.5, 2.0):
            got = partition(counts_a, alpha=alpha, min_gain=min_gain)
            ref = _reference_partition(counts_a, alpha=alpha, min_gain=min_gain)
            assert got.dtype == np.int64
            assert np.array_equal(got, ref)

    # Case 2: chain where greedy order matters (c0/c1 merge changes score against c2/c3).
    counts_b = np.array(
        [
            [[1.0, 5.0, 0.0], [0.0, 2.0, 4.0], [0.0, 0.0, 3.0]],
            [[0.0, 4.0, 1.0], [0.0, 1.0, 5.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 6.0], [5.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[1.0, 6.0, 0.0], [0.0, 1.0, 6.0], [2.0, 0.0, 1.0]],
        ],
        dtype=np.float64,
    )
    got_b = partition(counts_b, alpha=0.05, min_gain=0.3)
    ref_b = _reference_partition(counts_b, alpha=0.05, min_gain=0.3)
    assert np.array_equal(got_b, ref_b)


def test_bank_smoothing_multicontext_and_empty() -> None:
    counts = np.zeros((4, 2, 2), dtype=np.float64)
    counts[0] = [[5.0, 5.0], [5.0, 5.0]]  # assigned -1 -> ignored
    counts[1] = [[1.0, 3.0], [2.0, 0.0]]  # expert 0
    counts[2] = [[0.0, 2.0], [4.0, 1.0]]  # expert 1
    counts[3] = [[2.0, 1.0], [0.0, 3.0]]  # expert 0
    ids = np.array([-1, 0, 1, 0], dtype=np.int64)

    mats = bank(counts, ids, smoothing=0.01, identity=0.15)
    assert mats.dtype == np.float64
    assert mats.shape == (2, 2, 2)
    assert np.allclose(mats.sum(axis=-1), 1.0)

    # Expert 0 aggregates c=1 and c=3: [[3, 4], [2, 3]] + 0.01 + 0.15*I
    raw0 = np.array([[3.16, 4.01], [2.01, 3.16]], dtype=np.float64)
    exp0 = raw0 / raw0.sum(axis=-1, keepdims=True)
    # Expert 1 aggregates c=2: [[0, 2], [4, 1]] + 0.01 + 0.15*I
    raw1 = np.array([[0.16, 2.01], [4.01, 1.16]], dtype=np.float64)
    exp1 = raw1 / raw1.sum(axis=-1, keepdims=True)
    assert np.allclose(mats[0], exp0)
    assert np.allclose(mats[1], exp1)

    # E=0 allowed (all -1 or empty C=0).
    all_neg = bank(counts, np.full((4,), -1, dtype=np.int64))
    assert all_neg.shape == (0, 2, 2)
    assert all_neg.dtype == np.float64
    empty_b = bank(np.zeros((0, 3, 3)), np.zeros((0,), dtype=np.int64))
    assert empty_b.shape == (0, 3, 3)
    assert empty_b.dtype == np.float64


def test_statistical_validation() -> None:
    valid_c = np.zeros((2, 2, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        partition(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        partition(np.zeros((2, 2, 3)))
    with pytest.raises(ValueError):
        partition(np.zeros((2, 0, 0)))
    with pytest.raises(ValueError):
        partition(np.array([[[np.nan, 0.0], [0.0, 0.0]]]))
    with pytest.raises(ValueError):
        partition(np.array([[[-1.0, 0.0], [0.0, 0.0]]]))
    with pytest.raises(ValueError):
        partition(valid_c, alpha=0.0)
    with pytest.raises(ValueError):
        partition(valid_c, min_gain=float("nan"))

    with pytest.raises(TypeError):
        bank(valid_c, np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        bank(valid_c, np.array([0]))
    with pytest.raises(ValueError):
        bank(valid_c, np.array([-2, 0]))
    with pytest.raises(ValueError):
        bank(valid_c, np.array([0, 0]), smoothing=-0.1)
    with pytest.raises(ValueError):
        bank(valid_c, np.array([0, 0]), identity=-0.1)
    with pytest.raises(ValueError):
        bank(valid_c, np.array([0, 0]), smoothing=0.0, identity=0.0)


def test_operator_moe_bypass_and_forced_routing() -> None:
    c = torch.tensor([0, 1, 2], dtype=torch.long)
    u = torch.tensor([0, 2, 1], dtype=torch.long)
    forced = torch.tensor([-1, 0, 1], dtype=torch.long)
    expected_bypass = 0.99 * torch.eye(3) + (0.01 / 3.0)

    # fixed requires forced
    fixed_model = OperatorMoE(contexts=3, dim=3, experts=2, mode="fixed")
    with pytest.raises(ValueError):
        fixed_model(c, u)

    # forced overrides routing in EVERY mode
    for mode in ("soft", "top2", "top1", "fixed", "dense"):
        model = OperatorMoE(contexts=3, dim=3, experts=2, mode=mode)
        with torch.no_grad():
            model.ops[0].copy_(torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]))
            model.ops[1].copy_(torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 3.0], [3.0, 0.0, 0.0]]))

        prob, weights = model(c, u, forced=forced)
        assert prob.shape == (3, 3)
        assert weights.shape == (3, 3)
        expected_w = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        assert torch.equal(weights, expected_w)
        assert torch.allclose(prob[0], expected_bypass[0])
        assert torch.allclose(prob[1], torch.softmax(model.ops[0, 2], dim=-1))
        assert torch.allclose(prob[2], torch.softmax(model.ops[1, 1], dim=-1))
        assert torch.allclose(prob.sum(dim=-1), torch.ones(3))

        # Forced bypass/expert backprop does not touch router; unselected experts get zero grad.
        model.zero_grad(set_to_none=True)
        (prob * torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])).sum().backward()
        assert model.router.grad is None
        assert model.ops.grad is not None
        assert torch.equal(model.ops.grad[0, 0], torch.zeros(3))
        assert model.ops.grad[0, 2].abs().sum() > 0
        assert model.ops.grad[1, 1].abs().sum() > 0


def test_operator_moe_modes_normalization_and_gradients() -> None:
    # Check forward signature has no answer/label/eval-role leakage.
    assert list(inspect.signature(OperatorMoE.forward).parameters.keys()) == [
        "self",
        "c",
        "u",
        "forced",
    ]

    router_vals = torch.tensor(
        [
            [2.0, 0.5, -1.0, 1.0],  # top2: col 0 (bypass, 2.0) and col 3 (expert 2, 1.0)
            [-0.5, 1.5, 2.5, 0.0],  # top2: col 2 (expert 1, 2.5) and col 1 (expert 0, 1.5)
            [0.0, 0.0, 0.0, 0.0],  # unused context
        ]
    )
    ops_vals = torch.tensor(
        [
            [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0], [-1.0, 2.0, 0.0]],
            [[-1.0, 2.0, 0.5], [1.5, -0.5, 0.0], [0.0, -1.0, 2.5]],
            [[0.0, -1.0, 3.0], [2.0, 0.0, -1.0], [1.0, 1.0, 0.0]],
        ]
    )
    c = torch.tensor([0, 1], dtype=torch.long)
    u = torch.tensor([0, 2], dtype=torch.long)
    u_alt = torch.tensor([2, 1], dtype=torch.long)
    loss_w = torch.tensor([[1.0, -0.5, 0.25], [0.5, 1.0, -1.5]])

    # 1. dense: equal average of all E experts, zero bypass weight, no router grad.
    m_dense = OperatorMoE(contexts=3, dim=3, experts=3, mode="dense")
    with torch.no_grad():
        m_dense.router.copy_(router_vals)
        m_dense.ops.copy_(ops_vals)
    p_dense, w_dense = m_dense(c, u)
    assert torch.allclose(w_dense[:, 0], torch.zeros(2))
    assert torch.allclose(w_dense[:, 1:], torch.full((2, 3), 1.0 / 3.0))
    assert torch.allclose(p_dense.sum(dim=-1), torch.ones(2))
    exp_dense_0 = torch.stack([torch.softmax(ops_vals[e, 0], dim=-1) for e in range(3)]).mean(0)
    assert torch.allclose(p_dense[0], exp_dense_0)
    (p_dense * loss_w).sum().backward()
    assert m_dense.router.grad is None
    assert m_dense.ops.grad is not None
    for e in range(3):
        assert m_dense.ops.grad[e].abs().sum() > 0

    # 2. soft: full softmax including bypass; routing depends only on c (invariant to u).
    m_soft = OperatorMoE(contexts=3, dim=3, experts=3, mode="soft")
    with torch.no_grad():
        m_soft.router.copy_(router_vals)
        m_soft.ops.copy_(ops_vals)
    p_soft, w_soft = m_soft(c, u)
    _, w_soft_alt = m_soft(c, u_alt)
    assert torch.allclose(w_soft, torch.softmax(router_vals[c], dim=-1))
    assert torch.equal(w_soft, w_soft_alt)
    assert torch.allclose(p_soft.sum(dim=-1), torch.ones(2))
    (p_soft * loss_w).sum().backward()
    assert m_soft.router.grad is not None
    assert m_soft.router.grad[0].abs().sum() > 0
    assert m_soft.router.grad[1].abs().sum() > 0
    assert torch.equal(m_soft.router.grad[2], torch.zeros(4))

    # 3. top2: renormalized within top-2 (including bypass); non-top2 get exact 0 weight & grad.
    m_top2 = OperatorMoE(contexts=3, dim=3, experts=3, mode="top2")
    with torch.no_grad():
        m_top2.router.copy_(router_vals)
        m_top2.ops.copy_(ops_vals)
    p_top2, w_top2 = m_top2(c, u)
    assert torch.allclose(w_top2.sum(dim=-1), torch.ones(2))
    assert torch.allclose(p_top2.sum(dim=-1), torch.ones(2))
    exp_w0 = torch.softmax(torch.tensor([2.0, 1.0]), dim=-1)
    assert torch.allclose(w_top2[0], torch.tensor([exp_w0[0], 0.0, 0.0, exp_w0[1]]))
    exp_w1 = torch.softmax(torch.tensor([1.5, 2.5]), dim=-1)
    assert torch.allclose(w_top2[1], torch.tensor([0.0, exp_w1[0], exp_w1[1], 0.0]))
    (p_top2 * loss_w).sum().backward()
    assert m_top2.router.grad is not None
    assert torch.equal(m_top2.router.grad[0, [1, 2]], torch.zeros(2))
    assert torch.equal(m_top2.router.grad[1, [0, 3]], torch.zeros(2))
    assert m_top2.router.grad[0, [0, 3]].abs().sum() > 0
    assert m_top2.router.grad[1, [1, 2]].abs().sum() > 0

    # 4. top1: exact hard one-hot forward + exact full-softmax STE backward on router.
    m_top1 = OperatorMoE(contexts=3, dim=3, experts=3, mode="top1")
    with torch.no_grad():
        m_top1.router.copy_(router_vals)
        m_top1.ops.copy_(ops_vals)
    p_top1, w_top1 = m_top1(c, u)
    # Row 0 picks col 0 (bypass); Row 1 picks col 2 (expert 1).
    assert torch.equal(w_top1, torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]))
    assert torch.allclose(p_top1[0], m_top1.bypass[0])
    assert torch.allclose(p_top1[1], torch.softmax(ops_vals[1, 2], dim=-1))
    assert torch.allclose(p_top1.sum(dim=-1), torch.ones(2))
    (p_top1 * loss_w).sum().backward()

    # Independently compute exact full-softmax STE gradient on router.
    r_ref = router_vals.clone().requires_grad_(True)
    soft_ref = torch.softmax(r_ref[c], dim=-1)
    with torch.no_grad():
        bypass_p = m_top1.bypass[u].unsqueeze(1)
        exp_p = torch.softmax(ops_vals[:, u, :].transpose(0, 1), dim=-1)
        all_p = torch.cat([bypass_p, exp_p], dim=1)
        d_loss_d_w = (all_p * loss_w.unsqueeze(1)).sum(dim=-1)
    (soft_ref * d_loss_d_w).sum().backward()

    assert m_top1.router.grad is not None
    assert r_ref.grad is not None
    assert torch.allclose(m_top1.router.grad, r_ref.grad, atol=1e-6)
    # Full softmax STE yields non-zero grad on all 4 columns of active rows.
    assert (m_top1.router.grad[0].abs() > 0).all()
    assert (m_top1.router.grad[1].abs() > 0).all()
    # Hard forward means only selected expert (expert 1 on row 1) gets ops.grad.
    assert m_top1.ops.grad is not None
    assert torch.equal(m_top1.ops.grad[0], torch.zeros((3, 3)))
    assert torch.equal(m_top1.ops.grad[2], torch.zeros((3, 3)))
    assert m_top1.ops.grad[1, 2].abs().sum() > 0


def test_operator_moe_validation_and_empty_batch() -> None:
    with pytest.raises(ValueError):
        OperatorMoE(contexts=0, dim=2, experts=2, mode="soft")
    with pytest.raises(ValueError):
        OperatorMoE(contexts=2, dim=0, experts=2, mode="soft")
    with pytest.raises(ValueError):
        OperatorMoE(contexts=2, dim=2, experts=0, mode="soft")
    with pytest.raises(ValueError):
        OperatorMoE(contexts=2, dim=2, experts=2, mode="unknown")

    model = OperatorMoE(contexts=2, dim=3, experts=2, mode="top2")
    empty = torch.empty((0,), dtype=torch.long)
    p_empty, w_empty = model(empty, empty)
    assert p_empty.shape == (0, 3)
    assert w_empty.shape == (0, 3)

    with pytest.raises(TypeError):
        model(torch.tensor([0.0]), torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.tensor([[0]], dtype=torch.long), torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.tensor([0, 1], dtype=torch.long), torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.tensor([2], dtype=torch.long), torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.tensor([0], dtype=torch.long), torch.tensor([3], dtype=torch.long))
    with pytest.raises(ValueError):
        model(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            forced=torch.tensor([2], dtype=torch.long),
        )
    with pytest.raises(ValueError):
        model(
            torch.tensor([0], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            forced=torch.tensor([-2], dtype=torch.long),
        )
