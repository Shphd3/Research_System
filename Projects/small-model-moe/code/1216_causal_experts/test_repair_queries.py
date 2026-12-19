"""CPU pytest suite for repair_queries.repair_path and repair_queries.centered_svd."""
from __future__ import annotations

import math

import pytest
import torch

from repair_queries import centered_svd, repair_path

ALL_STRATEGIES = ("effect", "magnitude", "random")


def _hand_compute_repair(
    codes: torch.Tensor,
    donor_codes: torch.Tensor,
    decoder: torch.Tensor,
    router: torch.Tensor,
    counts: list[int] | tuple[int, ...],
    strategy: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-row hand calculation for deterministic strategies ('effect', 'magnitude')."""
    a = (codes.float() - donor_codes.float())
    rc = router.float() - router.float().mean(dim=0, keepdim=True)
    R = decoder.float() @ rc.T  # [M, E]
    norms = torch.sqrt(R.square().sum(dim=-1))  # [M]
    n_items, width = a.shape
    experts = router.shape[0]
    max_k = counts[-1]

    idx_rows = []
    delta_out = torch.zeros((len(counts), n_items, experts), dtype=torch.float32)
    for n in range(n_items):
        if strategy == "effect":
            key_fn = lambda j: (-float(abs(a[n, j].item()) * norms[j].item()), j)
        else:
            key_fn = lambda j: (-float(abs(a[n, j].item())), j)
        order = sorted(range(width), key=key_fn)[:max_k]
        idx_rows.append(order)
        for ci, c in enumerate(counts):
            acc = torch.zeros(experts, dtype=torch.float32)
            for k in range(c):
                j = order[k]
                acc = acc + a[n, j] * R[j]
            delta_out[ci, n] = acc
    return delta_out, torch.tensor(idx_rows, dtype=torch.long)


def test_hand_computed_effect_magnitude_signs_ties_and_full_budget() -> None:
    # Hand-crafted exact test with positive, negative, zero diffs and exact ties.
    # D=3, E=3, M=5, N=2.
    router = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Centered router rows: [2/3, -2/3, 0], [-1/3, 4/3, 0], [-1/3, -2/3, 0].
    # Decoder atoms: j=0 aligned with dim0, j=1 aligned with dim1 (larger ||R||!), j=2 in nullspace (dim2),
    # j=3 identical to j=0 (tie!), j=4 identical to j=1.
    decoder = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 5.0],  # R[2] == [0, 0, 0] -> zero effect despite large |a|!
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Row 0: a = [1.0, -1.0, 3.0, -1.0, 0.0]
    #   magnitude order: j=2 (3.0), then tie of |1.0| on j=0, 1, 3 -> 0, 1, 3, then j=4 (0.0) -> [2, 0, 1, 3, 4]
    #   effect order: ||R[1]|| > ||R[0]|| == ||R[3]|| > ||R[2]|| == 0 -> [1, 0, 3, 2, 4]
    # Row 1: a = [0.0, 0.0, 0.0, 0.0, 0.0] -> all tie at 0 -> [0, 1, 2, 3, 4]
    codes = torch.tensor([[2.0, 0.0, 3.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    donor_codes = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    source = torch.randn(2, 3)
    donor = torch.randn(2, 3)
    counts = [0, 1, 2, 3, 5]

    for strat, expected_row0 in (
        ("magnitude", [2, 0, 1, 3, 4]),
        ("effect", [1, 0, 3, 2, 4]),
    ):
        delta, idx = repair_path(source, donor, codes, donor_codes, decoder, router, counts, strat)
        ref_delta, ref_idx = _hand_compute_repair(codes, donor_codes, decoder, router, counts, strat)
        assert idx.dtype == torch.long and delta.dtype == torch.float32
        assert idx[0].tolist() == expected_row0
        assert idx[1].tolist() == [0, 1, 2, 3, 4]
        assert torch.equal(idx, ref_idx)
        assert torch.allclose(delta, ref_delta, atol=1e-6)
        assert torch.equal(delta[0], torch.zeros((2, 3)))  # zero budget is exact zero
        assert torch.equal(delta[:, 1, :], torch.zeros((len(counts), 3)))  # all-zero a gives zero delta
        assert torch.allclose(delta.sum(dim=-1), torch.zeros((len(counts), 2)), atol=1e-6)  # centered!

        # Swapping codes <-> donor_codes negates a: identical indices, negated delta!
        delta_neg, idx_neg = repair_path(source, donor, donor_codes, codes, decoder, router, counts, strat)
        assert torch.equal(idx_neg, idx)
        assert torch.allclose(delta_neg, -delta, atol=1e-6)

        # Full budget L == M equals exact (codes - donor_codes) @ R regardless of strategy.
        rc = router - router.mean(dim=0, keepdim=True)
        full_ref = (codes - donor_codes) @ (decoder @ rc.T)
        assert torch.allclose(delta[-1], full_ref, atol=1e-6)

    # source and donor values MUST NOT affect selection or delta at all.
    d_orig, i_orig = repair_path(source, donor, codes, donor_codes, decoder, router, [1, 3], "effect")
    d_alt, i_alt = repair_path(source * 100.0 + 7.0, -donor, codes, donor_codes, decoder, router, [1, 3], "effect")
    assert torch.equal(i_orig, i_alt) and torch.equal(d_orig, d_alt)


def test_random_strategy_uniform_nonzero_zero_padding_seed_and_rng_isolation() -> None:
    gen = torch.Generator().manual_seed(17)
    n_items, dim, width, experts = 4, 6, 12, 4
    source = torch.randn((n_items, dim), generator=gen)
    donor = torch.randn((n_items, dim), generator=gen)
    decoder = torch.randn((width, dim), generator=gen)
    router = torch.randn((experts, dim), generator=gen)

    # Construct sparse differences: row 0 has 3 nonzeros {2, 5, 9}; row 1 has 0 nonzeros;
    # row 2 has 5 nonzeros {0, 1, 6, 7, 11}; row 3 has all nonzeros.
    a = torch.zeros((n_items, width))
    a[0, [2, 5, 9]] = torch.tensor([1.5, -2.0, 0.5])
    a[2, [0, 1, 6, 7, 11]] = torch.tensor([-1.0, 0.3, 2.2, -0.4, 1.1])
    a[3] = torch.randn(width, generator=gen).sign() * 0.7
    donor_codes = torch.randn((n_items, width), generator=gen)
    codes = donor_codes + a
    counts = (0, 2, 5, 8, width)

    # Global RNG must be untouched by repair_path(..., strategy='random').
    torch.manual_seed(999)
    expected_global = torch.randn(5)
    torch.manual_seed(999)
    delta1, idx1 = repair_path(source, donor, codes, donor_codes, decoder, router, counts, "random", seed=42)
    after_global = torch.randn(5)
    assert torch.equal(after_global, expected_global)

    # Same seed -> bitwise identical; different seed -> different ordering of nonzeros.
    delta2, idx2 = repair_path(source, donor, codes, donor_codes, decoder, router, counts, "random", seed=42)
    assert torch.equal(idx1, idx2) and torch.equal(delta1, delta2)

    seen_orders_row0 = set()
    for s in range(30):
        d_s, i_s = repair_path(source, donor, codes, donor_codes, decoder, router, counts, "random", seed=s)
        # Row 0: first 3 entries must be a permutation of {2, 5, 9}; remaining 9 must be zeros sorted ascending!
        first3 = i_s[0, :3].tolist()
        rest9 = i_s[0, 3:].tolist()
        assert set(first3) == {2, 5, 9}
        assert rest9 == [0, 1, 3, 4, 6, 7, 8, 10, 11]
        seen_orders_row0.add(tuple(first3))
        # Row 1: all zero -> strictly ascending 0..11!
        assert i_s[1].tolist() == list(range(width))
        # Row 2: first 5 are permutation of {0, 1, 6, 7, 11}; remaining 7 are sorted ascending!
        assert set(i_s[2, :5].tolist()) == {0, 1, 6, 7, 11}
        assert i_s[2, 5:].tolist() == [2, 3, 4, 5, 8, 9, 10]
        # Full budget L == M always matches exact (codes - donor_codes) @ R!
        rc = router - router.mean(dim=0, keepdim=True)
        assert torch.allclose(d_s[-1], (codes - donor_codes) @ (decoder @ rc.T), atol=1e-5)
        # No duplicate indices in any row.
        for n in range(n_items):
            assert len(set(i_s[n].tolist())) == width

    # With 30 seeds, all 6 permutations of {2, 5, 9} should be well-represented (at least 4 distinct).
    assert len(seen_orders_row0) >= 4


def test_edge_cases_zero_count_empty_n_autocast_and_non_mutation() -> None:
    gen = torch.Generator().manual_seed(33)
    source = torch.randn((3, 5), generator=gen, dtype=torch.bfloat16)
    donor = torch.randn((3, 5), generator=gen, dtype=torch.bfloat16)
    codes = torch.randn((3, 7), generator=gen, dtype=torch.bfloat16)
    donor_codes = torch.randn((3, 7), generator=gen, dtype=torch.bfloat16)
    decoder = torch.randn((7, 5), generator=gen, dtype=torch.bfloat16)
    router = torch.randn((4, 5), generator=gen, dtype=torch.bfloat16)

    snaps = [t.clone() for t in (source, donor, codes, donor_codes, decoder, router)]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        for strat in ALL_STRATEGIES:
            d, idx = repair_path(source, donor, codes, donor_codes, decoder, router, [0, 2, 4], strat, seed=7)
            assert d.dtype == torch.float32 and d.shape == (3, 3, 4)
            assert idx.dtype == torch.long and idx.shape == (3, 4)
            assert torch.equal(d[0], torch.zeros((3, 4)))
            assert torch.isfinite(d).all()

    for orig, snap in zip((source, donor, codes, donor_codes, decoder, router), snaps):
        assert torch.equal(orig, snap)

    # counts = [0] only (L == 0).
    for strat in ALL_STRATEGIES:
        d0, i0 = repair_path(source.float(), donor.float(), codes.float(), donor_codes.float(), decoder.float(), router.float(), [0], strat)
        assert d0.shape == (1, 3, 4) and torch.equal(d0, torch.zeros((1, 3, 4)))
        assert i0.shape == (3, 0) and i0.dtype == torch.long

    # Empty N == 0.
    for strat in ALL_STRATEGIES:
        de, ie = repair_path(
            torch.empty(0, 5),
            torch.empty(0, 5),
            torch.empty(0, 7),
            torch.empty(0, 7),
            decoder.float(),
            router.float(),
            [0, 3],
            strat,
        )
        assert de.shape == (2, 0, 4) and de.dtype == torch.float32
        assert ie.shape == (0, 3) and ie.dtype == torch.long


def test_centered_svd_full_rank_rank_deficient_and_shift_invariance() -> None:
    gen = torch.Generator().manual_seed(77)
    # 1. Full rank router [E=5, D=8].
    router = torch.randn((5, 8), generator=gen, dtype=torch.float32)
    r_snap = router.clone()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        basis = centered_svd(router)
    assert torch.equal(router, r_snap)
    assert basis.dtype == torch.float32 and basis.shape == (4, 8)
    assert torch.allclose(basis @ basis.T, torch.eye(4), atol=1e-5)

    # Centered router rows are exactly reconstructed by projection onto basis.
    rc = router - router.mean(dim=0, keepdim=True)
    assert torch.allclose(rc @ basis.T @ basis, rc, atol=1e-5)

    # Adding a constant vector to every row of router preserves the subspace.
    shift = torch.randn((1, 8), generator=gen) * 100.0
    basis_shifted = centered_svd(router + shift)
    assert torch.allclose(basis_shifted.T @ basis_shifted, basis.T @ basis, atol=1e-5)

    # 2. Boundary E == D == 2 and E == D == 4.
    b2 = centered_svd(torch.tensor([[1.0, 2.0], [4.0, -2.0]]))
    assert b2.shape == (1, 2) and b2.dtype == torch.float32
    expected_dir = torch.tensor([[3.0, -4.0]]) / 5.0
    assert math.isclose(abs(float((b2 @ expected_dir.T).item())), 1.0, abs_tol=1e-6)

    # 3. Rank-deficient routers (duplicate rows & all-identical constant rows).
    r_dup = torch.stack([router[0], router[0], router[1], router[1], router[0]], dim=0)  # rank 1 after centering
    b_dup = centered_svd(r_dup)
    assert b_dup.shape == (4, 8) and b_dup.dtype == torch.float32 and torch.isfinite(b_dup).all()
    assert torch.allclose(b_dup @ b_dup.T, torch.eye(4), atol=1e-5)
    rc_dup = r_dup - r_dup.mean(dim=0, keepdim=True)
    assert torch.allclose(rc_dup @ b_dup.T @ b_dup, rc_dup, atol=1e-5)

    r_const = torch.ones((4, 6)) * 3.5  # rank 0 after centering
    b_const = centered_svd(r_const)
    assert b_const.shape == (3, 6) and torch.isfinite(b_const).all()
    assert torch.allclose(b_const @ b_const.T, torch.eye(3), atol=1e-5)


def test_validation_rejects_malformed_inputs() -> None:
    source = torch.randn(3, 5)
    donor = torch.randn(3, 5)
    codes = torch.randn(3, 6)
    donor_codes = torch.randn(3, 6)
    decoder = torch.randn(6, 5)
    router = torch.randn(4, 5)

    # Wrong shapes / dimensions / E<2 / D=0 / M=0.
    with pytest.raises(ValueError):
        repair_path(source, torch.randn(2, 5), codes, donor_codes, decoder, router, [1], "effect")
    with pytest.raises(ValueError):
        repair_path(source, donor, codes, torch.randn(3, 5), decoder, router, [1], "effect")
    with pytest.raises(ValueError):
        repair_path(source, donor, codes, donor_codes, torch.randn(5, 5), router, [1], "effect")
    with pytest.raises(ValueError):
        repair_path(source, donor, codes, donor_codes, decoder, torch.randn(1, 5), [1], "effect")
    with pytest.raises(ValueError):
        repair_path(torch.empty(3, 0), torch.empty(3, 0), codes, donor_codes, torch.empty(6, 0), torch.empty(4, 0), [1], "effect")
    with pytest.raises(ValueError):
        repair_path(source, donor, torch.empty(3, 0), torch.empty(3, 0), torch.empty(0, 5), router, [0], "effect")
    with pytest.raises(ValueError):
        repair_path(source.unsqueeze(0), donor, codes, donor_codes, decoder, router, [1], "effect")

    # Non-float / non-tensor.
    with pytest.raises(ValueError):
        repair_path(source.long(), donor, codes, donor_codes, decoder, router, [1], "effect")
    with pytest.raises(TypeError):
        repair_path(source.tolist(), donor, codes, donor_codes, decoder, router, [1], "effect")  # type: ignore[arg-type]

    # NaN / Inf in any input (including source/donor!).
    for idx_bad in range(6):
        args = [t.clone() for t in (source, donor, codes, donor_codes, decoder, router)]
        args[idx_bad][0, 0] = float("nan")
        with pytest.raises(ValueError):
            repair_path(*args, [1], "effect")
        args[idx_bad][0, 0] = float("inf")
        with pytest.raises(ValueError):
            repair_path(*args, [1], "effect")

    # Invalid counts, strategy, bools, seed.
    for bad_counts in ([], [-1], [2, 2], [3, 1], [7], [True], [1.0], {1, 2}):
        with pytest.raises(ValueError):
            repair_path(source, donor, codes, donor_codes, decoder, router, bad_counts, "effect")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repair_path(source, donor, codes, donor_codes, decoder, router, [1], "unknown")
    with pytest.raises(ValueError):
        repair_path(source, donor, codes, donor_codes, decoder, router, [1], "random", seed=True)

    # centered_svd validation.
    with pytest.raises(ValueError):
        centered_svd(torch.randn(1, 5))  # E < 2
    with pytest.raises(ValueError):
        centered_svd(torch.randn(6, 5))  # E > D
    with pytest.raises(ValueError):
        centered_svd(torch.randn(3, 4, 5))  # 3D
    with pytest.raises(ValueError):
        centered_svd(torch.ones((3, 5), dtype=torch.long))
    r_nan = torch.randn(3, 5)
    r_nan[1, 2] = float("nan")
    with pytest.raises(ValueError):
        centered_svd(r_nan)
