from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from residual_bank import ResidualMoE, residual_groups


def _reference_gaussian_score(
    x_rows: np.ndarray,
    y_rows: np.ndarray,
    noise: float,
    prior: float,
) -> float:
    """Direct per-cluster formula from raw stacked (X, Y) without accumulated statistics."""
    dim = x_rows.shape[1]
    r_rows = y_rows - x_rows
    a = np.eye(dim, dtype=np.float64) + (prior / noise) * (x_rows.T @ x_rows)
    b = x_rows.T @ r_rows
    sign, logdet = np.linalg.slogdet(a)
    assert sign > 0.0
    sol = np.linalg.solve(a, b)
    return float((-0.5 * dim) * logdet + (prior / (2.0 * noise * noise)) * np.sum(b * sol))


def _reference_residual_groups(
    x: np.ndarray,
    y: np.ndarray,
    noise: float,
    prior: float,
    gain: float,
) -> np.ndarray:
    """Independent brute-force reference enumerating all cluster pairs from raw (X, Y)."""
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    c_count = x_f.shape[0]
    out = np.full((c_count,), -1, dtype=np.int64)

    clusters: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for c in range(c_count):
        if np.any(y_f[c] != x_f[c]):
            clusters.append(([c], x_f[c].copy(), y_f[c].copy()))

    while len(clusters) >= 2:
        scores = [_reference_gaussian_score(xc, yc, noise, prior) for _, xc, yc in clusters]
        best_gain = -float("inf")
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                xm = np.concatenate([clusters[i][1], clusters[j][1]], axis=0)
                ym = np.concatenate([clusters[i][2], clusters[j][2]], axis=0)
                g = _reference_gaussian_score(xm, ym, noise, prior) - scores[i] - scores[j]
                if g > best_gain:
                    best_gain = g
                    best_pair = (i, j)
        if best_pair is None or not (best_gain > gain):
            break
        i, j = best_pair
        merged_members = sorted(clusters[i][0] + clusters[j][0])
        xm = np.concatenate([clusters[i][1], clusters[j][1]], axis=0)
        ym = np.concatenate([clusters[i][2], clusters[j][2]], axis=0)
        clusters[i] = (merged_members, xm, ym)
        clusters.pop(j)
        clusters.sort(key=lambda item: item[0][0])

    clusters.sort(key=lambda item: item[0][0])
    for gid, (members, _, _) in enumerate(clusters):
        for ctx in members:
            out[ctx] = gid
    return out


def test_residual_groups_unchanged_and_empty() -> None:
    empty_x = np.zeros((0, 4, 3), dtype=np.float64)
    empty_ids = residual_groups(empty_x, empty_x)
    assert empty_ids.shape == (0,)
    assert empty_ids.dtype == np.int64

    zero_k = np.zeros((3, 0, 2), dtype=np.float64)
    assert np.array_equal(residual_groups(zero_k, zero_k), np.array([-1, -1, -1], dtype=np.int64))

    corners = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    x = np.stack([corners, corners, corners], axis=0)
    y = x.copy()
    assert np.array_equal(residual_groups(x, y), np.array([-1, -1, -1], dtype=np.int64))

    # Only context 1 has changes -> gets group 0; unchanged contexts stay -1.
    y[1, :, 0] = -x[1, :, 0]
    ids = residual_groups(x, y)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, np.array([-1, 0, -1], dtype=np.int64))


def test_residual_groups_merge_and_split_across_contexts() -> None:
    # Different subsets of input corners sharing the same rule (flip bit 0) merge,
    # while a conflicting rule (flip bit 1) forms a separate group.
    subset_a = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    subset_b = np.array([[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    subset_c = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)

    x = np.stack([subset_a, subset_a, subset_b, subset_b, subset_c], axis=0)
    y = x.copy()
    # c=0: unchanged -> -1
    # c=1 and c=3: flip bit 0 -> should merge into group 0
    y[1, :, 0] = -x[1, :, 0]
    y[3, :, 0] = -x[3, :, 0]
    # c=2 and c=4: flip bit 1 -> should merge into group 1
    y[2, :, 1] = -x[2, :, 1]
    y[4, :, 1] = -x[4, :, 1]

    ids = residual_groups(x, y, noise=0.2, prior=0.35, gain=0.5)
    assert ids.dtype == np.int64
    assert np.array_equal(ids, np.array([-1, 0, 1, 0, 1], dtype=np.int64))


def test_residual_groups_matches_independent_formula() -> None:
    all_3bit = np.array(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=np.float64)
    # Build 8 diverse contexts using different 5-row subsets of +/-1 combinations.
    subsets = [
        all_3bit[[0, 1, 2, 3, 4]],
        all_3bit[[1, 2, 3, 5, 6]],
        all_3bit[[0, 2, 4, 6, 7]],
        all_3bit[[0, 1, 4, 5, 7]],
        all_3bit[[2, 3, 4, 5, 6]],
        all_3bit[[0, 1, 2, 6, 7]],
        all_3bit[[1, 3, 4, 6, 7]],
        all_3bit[[0, 2, 3, 5, 7]],
    ]
    x = np.stack(subsets, axis=0)  # [8, 5, 3]
    y = x.copy()
    # c=0: unchanged (-1)
    # c=1, c=4: flip bit 0
    y[1, :, 0] = -x[1, :, 0]
    y[4, :, 0] = -x[4, :, 0]
    # c=2, c=6: swap bits 0 and 1
    y[2, :, 0], y[2, :, 1] = x[2, :, 1], x[2, :, 0]
    y[6, :, 0], y[6, :, 1] = x[6, :, 1], x[6, :, 0]
    # c=3, c=7: negate all 3 bits
    y[3] = -x[3]
    y[7] = -x[7]
    # c=5: flip bit 2 only
    y[5, :, 2] = -x[5, :, 2]

    for noise, prior, gain in ((0.2, 0.35, 0.5), (0.5, 0.25, 0.2), (0.15, 0.5, 3.0)):
        got = residual_groups(x, y, noise=noise, prior=prior, gain=gain)
        ref = _reference_residual_groups(x, y, noise=noise, prior=prior, gain=gain)
        assert got.dtype == np.int64
        assert np.array_equal(got, ref)


def test_residual_groups_shape_and_finiteness_validation() -> None:
    valid = np.ones((2, 3, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        residual_groups(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        residual_groups(valid, np.ones((2, 4, 2)))
    with pytest.raises(ValueError):
        residual_groups(np.ones((2, 3, 0)), np.ones((2, 3, 0)))
    with pytest.raises(ValueError):
        bad = valid.copy()
        bad[0, 0, 0] = np.nan
        residual_groups(bad, valid)
    with pytest.raises(ValueError):
        bad = valid.copy()
        bad[1, 1, 1] = np.inf
        residual_groups(valid, bad)
    with pytest.raises(TypeError):
        residual_groups(np.ones((2, 3, 2), dtype=bool), valid)
    with pytest.raises(ValueError):
        residual_groups(valid, valid, noise=0.0)
    with pytest.raises(ValueError):
        residual_groups(valid, valid, prior=-0.1)
    with pytest.raises(ValueError):
        residual_groups(valid, valid, gain=float("nan"))


def test_residual_moe_soft_and_top2_weights_and_prob_normalization() -> None:
    router_vals = torch.tensor(
        [
            [2.0, -1.0, 0.5, 1.0],  # top2: col 0 (2.0) and col 3 (1.0)
            [-0.5, 1.5, 2.5, 0.0],  # top2: col 2 (2.5) and col 1 (1.5)
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    delta_vals = torch.tensor(
        [
            [[0.5, -0.2, 0.1], [0.0, 0.3, -0.4], [0.2, 0.1, -0.5]],
            [[-0.3, 0.4, 0.0], [0.2, -0.5, 0.1], [0.0, 0.3, 0.2]],
            [[0.1, 0.2, -0.3], [-0.4, 0.0, 0.5], [0.3, -0.2, 0.1]],
            [[-0.2, -0.1, 0.4], [0.5, 0.2, -0.3], [-0.1, 0.4, 0.0]],
        ]
    )
    c = torch.tensor([0, 1], dtype=torch.long)
    x = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    all_codes = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float32)

    for mode in ("soft", "top2"):
        model = ResidualMoE(contexts=3, dim=3, experts=4, mode=mode)
        with torch.no_grad():
            model.router.copy_(router_vals)
            model.delta.copy_(delta_vals)

        logits, logw = model(c, x)
        assert logits.shape == (2, 4, 3)
        assert logw.shape == (2, 4)

        # Verify exact logit formula logits[b, e, :] = 2*x[b] + x[b] @ delta[e].
        for b in range(2):
            for e in range(4):
                expected_logit = 2.0 * x[b] + x[b] @ delta_vals[e]
                assert torch.allclose(logits[b, e], expected_logit)

        # Verify weight normalization.
        weights = torch.exp(logw)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2))
        if mode == "soft":
            assert torch.allclose(logw, F.log_softmax(router_vals[c], dim=-1))
        else:
            exp_lw0 = F.log_softmax(torch.tensor([2.0, 1.0]), dim=-1)
            assert torch.allclose(logw[0, [0, 3]], exp_lw0)
            assert torch.isneginf(logw[0, [1, 2]]).all()
            exp_lw1 = F.log_softmax(torch.tensor([1.5, 2.5]), dim=-1)
            assert torch.allclose(logw[1, [1, 2]], exp_lw1)
            assert torch.isneginf(logw[1, [0, 3]]).all()

        # Verify exact log_prob formula and full-code normalization over all 2^3 = 8 codes.
        for b in range(2):
            c_rep = c[b].expand(all_codes.shape[0])
            x_rep = x[b].unsqueeze(0).expand(all_codes.shape[0], -1)
            lp = model.log_prob(c_rep, x_rep, all_codes)
            assert lp.shape == (8,)
            assert torch.isfinite(lp).all()

            manual_lp = torch.logsumexp(
                logw[b].unsqueeze(0)
                + F.logsigmoid(logits[b].unsqueeze(0) * all_codes[:, None, :]).sum(dim=-1),
                dim=1,
            )
            assert torch.allclose(lp, manual_lp, atol=1e-6)
            assert torch.allclose(torch.exp(lp).sum(), torch.tensor(1.0), atol=1e-6)


def test_residual_moe_gradients_and_single_expert() -> None:
    router_vals = torch.tensor(
        [
            [2.0, -1.0, 1.0],  # top2: experts 0 and 2 (expert 1 excluded)
            [1.5, -2.0, 0.5],  # top2: experts 0 and 2 (expert 1 excluded)
            [0.0, 0.0, 0.0],  # unused context
        ]
    )
    delta_vals = torch.tensor(
        [
            [[0.4, -0.2], [0.1, 0.3]],
            [[-0.5, 0.2], [0.3, -0.1]],
            [[0.1, 0.5], [-0.3, 0.2]],
        ]
    )
    c = torch.tensor([0, 1], dtype=torch.long)
    x = torch.tensor([[1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
    y = torch.tensor([[-1.0, -1.0], [1.0, -1.0]])

    # Soft mode: all experts and active contexts get finite non-zero gradients; unused context gets 0.
    m_soft = ResidualMoE(contexts=3, dim=2, experts=3, mode="soft")
    with torch.no_grad():
        m_soft.router.copy_(router_vals)
        m_soft.delta.copy_(delta_vals)
    loss_soft = -m_soft.log_prob(c, x, y).mean()
    loss_soft.backward()
    assert m_soft.router.grad is not None and torch.isfinite(m_soft.router.grad).all()
    assert m_soft.router.grad[0].abs().sum() > 0
    assert m_soft.router.grad[1].abs().sum() > 0
    assert torch.equal(m_soft.router.grad[2], torch.zeros(3))
    assert m_soft.delta.grad is not None and torch.isfinite(m_soft.delta.grad).all()
    assert (m_soft.delta.grad.abs().sum(dim=(1, 2)) > 0).all()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

    # Top2 mode: non-top2 column (expert 1) has exact 0 grad (no NaN from -inf).
    x_t2 = x.detach().clone().requires_grad_(True)
    m_top2 = ResidualMoE(contexts=3, dim=2, experts=3, mode="top2")
    with torch.no_grad():
        m_top2.router.copy_(router_vals)
        m_top2.delta.copy_(delta_vals)
    loss_top2 = -m_top2.log_prob(c, x_t2, y).mean()
    loss_top2.backward()
    assert m_top2.router.grad is not None and torch.isfinite(m_top2.router.grad).all()
    assert torch.equal(m_top2.router.grad[:, 1], torch.zeros(3))
    assert torch.equal(m_top2.router.grad[2], torch.zeros(3))
    assert m_top2.router.grad[0, [0, 2]].abs().sum() > 0
    assert m_top2.delta.grad is not None and torch.isfinite(m_top2.delta.grad).all()
    assert torch.equal(m_top2.delta.grad[1], torch.zeros((2, 2)))
    assert m_top2.delta.grad[0].abs().sum() > 0
    assert m_top2.delta.grad[2].abs().sum() > 0
    assert x_t2.grad is not None and torch.isfinite(x_t2.grad).all() and x_t2.grad.abs().sum() > 0

    # Single-expert (E=1) works cleanly in both soft and top2 (min(2, 1) == 1).
    all_2bit = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    for mode in ("soft", "top2"):
        m1 = ResidualMoE(contexts=2, dim=2, experts=1, mode=mode)
        with torch.no_grad():
            m1.router.fill_(0.7)
            m1.delta.copy_(torch.tensor([[[0.3, -0.2], [0.1, 0.4]]]))
        x1 = torch.tensor([[1.0, -1.0]], requires_grad=True)
        c1 = torch.tensor([0], dtype=torch.long)
        logits1, logw1 = m1(c1, x1)
        assert logits1.shape == (1, 1, 2)
        assert torch.equal(logw1, torch.zeros((1, 1)))

        lp_all = m1.log_prob(c1.expand(4), x1.detach().expand(4, -1), all_2bit)
        assert torch.allclose(torch.exp(lp_all).sum(), torch.tensor(1.0), atol=1e-6)

        loss1 = -m1.log_prob(c1, x1, torch.tensor([[-1.0, 1.0]])).sum()
        loss1.backward()
        assert m1.delta.grad is not None and torch.isfinite(m1.delta.grad).all()
        assert m1.delta.grad.abs().sum() > 0
        assert m1.router.grad is not None and torch.equal(m1.router.grad, torch.zeros((2, 1)))
        assert x1.grad is not None and torch.isfinite(x1.grad).all() and x1.grad.abs().sum() > 0


def test_residual_moe_validation_and_empty_batch() -> None:
    with pytest.raises(ValueError):
        ResidualMoE(contexts=0, dim=2, experts=2, mode="soft")
    with pytest.raises(ValueError):
        ResidualMoE(contexts=2, dim=0, experts=2, mode="soft")
    with pytest.raises(ValueError):
        ResidualMoE(contexts=2, dim=2, experts=0, mode="soft")
    with pytest.raises(ValueError):
        ResidualMoE(contexts=2, dim=2, experts=2, mode="top1")

    for mode in ("soft", "top2"):
        model = ResidualMoE(contexts=2, dim=3, experts=3, mode=mode)
        empty_c = torch.empty((0,), dtype=torch.long)
        empty_x = torch.empty((0, 3))
        logits, logw = model(empty_c, empty_x)
        assert logits.shape == (0, 3, 3)
        assert logw.shape == (0, 3)
        assert model.log_prob(empty_c, empty_x, empty_x).shape == (0,)

    model = ResidualMoE(contexts=2, dim=2, experts=2, mode="top2")
    with pytest.raises(TypeError):
        model(torch.tensor([0.0]), torch.ones((1, 2)))
    with pytest.raises(ValueError):
        model(torch.tensor([2], dtype=torch.long), torch.ones((1, 2)))
    with pytest.raises(ValueError):
        model(torch.tensor([0], dtype=torch.long), torch.ones((2, 2)))
    with pytest.raises(ValueError):
        model(torch.tensor([0], dtype=torch.long), torch.tensor([[float("nan"), 1.0]]))
    with pytest.raises(ValueError):
        model.log_prob(
            torch.tensor([0], dtype=torch.long),
            torch.ones((1, 2)),
            torch.tensor([[1.0, float("inf")]]),
        )
