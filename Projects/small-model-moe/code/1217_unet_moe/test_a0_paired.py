import numpy as np
import pytest

from a0_paired import paired_summary


def test_hand_bootstrap_skewed_denominators_sparse_rows_and_ties() -> None:
    # 5 sequences x 6 positions:
    # bucket 'skew': row 0 has 6 positions (diff = -1.0 each), row 1 has 1 position (diff = +2.0),
    # rows 2, 3, 4 have 0 positions (sparse -> some bootstrap draws have denominator 0 and are skipped).
    # Position-weighted delta = (-6 + 2) / 7 = -4/7, NOT equal-row mean (-1 + 2) / 2 = +0.5.
    base = np.full((5, 6), 3.0, dtype=np.float32)
    cand = base.copy()
    cand[0, :] = 2.0  # diff = -1.0 on all 6 positions
    cand[1, 0] = 5.0  # diff = +2.0 on pos 0
    cand[1, 1] = 3.0  # tie (diff = 0.0) on pos 1
    cand[1, 2] = 2.5  # diff = -0.5 on pos 2
    cand[2, 0] = 3.0  # tie on row 2

    mask_skew = np.zeros((5, 6), dtype=bool)
    mask_skew[0, :] = True
    mask_skew[1, 0] = True

    mask_ties = np.zeros((5, 6), dtype=bool)
    mask_ties[1, 0:3] = True  # diffs: +2.0, 0.0, -0.5 -> sum = +1.5 (>0)
    mask_ties[2, 0] = True    # diff: 0.0 -> sum = 0.0 (not strictly lower)
    mask_ties[0, 0] = True    # diff: -1.0 -> sum = -1.0 (<0)

    losses = {"cand": cand, "base": base}
    masks = {"skew": mask_skew, "ties": mask_ties}
    seed = 2026
    draws = 128

    model_rows, comp_rows = paired_summary(losses, masks, [("cand", "base")], draws=draws, seed=seed)

    # All outputs are pure Python scalars
    for row in model_rows:
        assert type(row["model"]) is str
        assert type(row["bucket"]) is str
        assert type(row["n"]) is int
        assert type(row["nll"]) is float
    for row in comp_rows:
        assert type(row["model"]) is str and type(row["ref"]) is str and type(row["bucket"]) is str
        for k in ("n", "seqs", "lower", "higher", "ties", "seqs_lower", "valid_draws"):
            assert type(row[k]) is int
        for k in ("delta", "lo", "hi"):
            assert type(row[k]) is float

    by_model = {(r["model"], r["bucket"]): r for r in model_rows}
    assert by_model[("cand", "skew")]["n"] == 7
    assert np.isclose(by_model[("cand", "skew")]["nll"], (6 * 2.0 + 5.0) / 7.0, atol=1e-14)
    assert np.isclose(by_model[("base", "skew")]["nll"], 3.0, atol=1e-14)

    by_comp = {(r["model"], r["ref"], r["bucket"]): r for r in comp_rows}
    skew_r = by_comp[("cand", "base", "skew")]
    assert skew_r["n"] == 7
    assert skew_r["seqs"] == 2
    assert skew_r["seqs_lower"] == 1
    assert skew_r["lower"] == 6 and skew_r["higher"] == 1 and skew_r["ties"] == 0
    assert np.isclose(skew_r["delta"], -4.0 / 7.0, atol=1e-14)

    # Independent hand-computed bootstrap with exact same RNG contract
    idx = np.random.default_rng(seed).integers(0, 5, size=(draws, 5))
    row_n = np.array([6, 1, 0, 0, 0], dtype=np.int64)
    row_num = np.array([-6.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    boot_vals = []
    for d_i in range(draws):
        den = int(row_n[idx[d_i]].sum())
        if den > 0:
            boot_vals.append(float(row_num[idx[d_i]].sum()) / float(den))
    exp_lo, exp_hi = np.percentile(np.array(boot_vals, dtype=np.float64), [2.5, 97.5], method="linear")

    assert skew_r["valid_draws"] == len(boot_vals)
    assert skew_r["valid_draws"] < draws  # some draws hit only empty rows 2,3,4
    assert np.isclose(skew_r["lo"], float(exp_lo), atol=1e-14)
    assert np.isclose(skew_r["hi"], float(exp_hi), atol=1e-14)

    ties_r = by_comp[("cand", "base", "ties")]
    assert ties_r["n"] == 5
    assert ties_r["seqs"] == 3
    assert ties_r["lower"] == 2 and ties_r["higher"] == 1 and ties_r["ties"] == 2
    assert ties_r["seqs_lower"] == 1  # only row 0 has strictly negative within-row mean


def test_order_invariance_symmetry_duplicates_and_immutability() -> None:
    rng = np.random.default_rng(77)
    n_seq, n_pos = 12, 8
    m_a = rng.uniform(0.5, 4.0, size=(n_seq, n_pos)).astype(np.float32)
    m_b = rng.uniform(0.5, 4.0, size=(n_seq, n_pos)).astype(np.float32)
    m_c = rng.uniform(0.5, 4.0, size=(n_seq, n_pos)).astype(np.float32)
    mask1 = np.ones((n_seq, n_pos), dtype=bool)
    mask2 = rng.random((n_seq, n_pos)) < 0.25
    mask2[0, 0] = True

    snaps = [arr.copy() for arr in (m_a, m_b, m_c, mask1, mask2)]

    mr1, cr1 = paired_summary(
        {"a": m_a, "b": m_b, "c": m_c},
        {"all": mask1, "rare": mask2},
        [("a", "b"), ("c", "b")],
        draws=128,
        seed=555,
    )
    mr2, cr2 = paired_summary(
        {"c": m_c, "b": m_b, "a": m_a},
        {"rare": mask2, "all": mask1},
        [("c", "b"), ("a", "b"), ("a", "b")],
        draws=128,
        seed=555,
    )

    # Identical stats regardless of dict key order, comparison order, or duplicate comparisons
    assert len(cr2) == 6
    map_m1 = {(r["model"], r["bucket"]): r for r in mr1}
    map_m2 = {(r["model"], r["bucket"]): r for r in mr2}
    assert map_m1 == map_m2

    map_c1 = {(r["model"], r["ref"], r["bucket"]): r for r in cr1}
    for row in cr2:
        assert row == map_c1[(row["model"], row["ref"], row["bucket"])]

    # Reversing (a, b) -> (b, a) negates delta and reverses/negates CI
    _, cr_rev = paired_summary(
        {"a": m_a, "b": m_b},
        {"all": mask1, "rare": mask2},
        [("b", "a")],
        draws=128,
        seed=555,
    )
    for row in cr_rev:
        orig = map_c1[("a", "b", row["bucket"])]
        assert np.isclose(row["delta"], -orig["delta"], atol=1e-14)
        assert np.isclose(row["lo"], -orig["hi"], atol=1e-14)
        assert np.isclose(row["hi"], -orig["lo"], atol=1e-14)
        assert row["lower"] == orig["higher"] and row["higher"] == orig["lower"]
        assert row["ties"] == orig["ties"] and row["valid_draws"] == orig["valid_draws"]

    # Inputs untouched
    for arr, snap in zip((m_a, m_b, m_c, mask1, mask2), snaps):
        assert np.array_equal(arr, snap)


def test_float64_cast_before_subtract() -> None:
    # In float32, 16777216.0 - 1.0 rounds back to 16777216.0, whereas float64(16777216.0) - float64(1.0) == 16777215.0
    a = np.full((3, 2), np.float32(16777216.0), dtype=np.float32)
    b = np.full((3, 2), np.float32(1.0), dtype=np.float32)
    mask = np.ones((3, 2), dtype=bool)
    _, comp = paired_summary({"a": a, "b": b}, {"all": mask}, [("a", "b")], draws=16, seed=7)
    assert comp[0]["delta"] == 16777215.0
    assert comp[0]["lo"] == 16777215.0 and comp[0]["hi"] == 16777215.0


def test_zero_valid_bootstrap_draws_raises() -> None:
    n_seq, n_pos = 30, 4
    a = np.ones((n_seq, n_pos), dtype=np.float32)
    b = np.full((n_seq, n_pos), 2.0, dtype=np.float32)
    mask = np.zeros((n_seq, n_pos), dtype=bool)
    mask[0, 0] = True  # only row 0 active

    # Find a deterministic seed whose single draw skips row 0
    bad_seed = None
    for s in range(200):
        sample = np.random.default_rng(s).integers(0, n_seq, size=(1, n_seq))
        if not (sample == 0).any():
            bad_seed = s
            break
    assert bad_seed is not None

    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"one": mask}, [("a", "b")], draws=1, seed=bad_seed)


def test_invalid_inputs() -> None:
    a = np.ones((4, 3), dtype=np.float32)
    b = np.full((4, 3), 2.0, dtype=np.float32)
    m = np.ones((4, 3), dtype=bool)

    with pytest.raises(ValueError):
        paired_summary({}, {"all": m}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [])
    with pytest.raises(ValueError):
        paired_summary({"": a, "b": b}, {"all": m}, [("", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"": m}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a.astype(np.int64), "b": b}, {"all": m}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": np.ones((4, 4), dtype=np.float32)}, {"all": m}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m.astype(np.int64)}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": np.zeros((4, 3), dtype=bool)}, [("a", "b")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": np.ones((4, 2), dtype=bool)}, [("a", "b")])

    a_nan = a.copy()
    a_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        paired_summary({"a": a_nan, "b": b}, {"all": m}, [("a", "b")])
    a_neg = a.copy()
    a_neg[0, 0] = -0.1
    with pytest.raises(ValueError):
        paired_summary({"a": a_neg, "b": b}, {"all": m}, [("a", "b")])

    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "missing")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "a")])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a",)])
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "b")], draws=0)
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "b")], draws=True)
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "b")], seed=-1)
    with pytest.raises(ValueError):
        paired_summary({"a": a, "b": b}, {"all": m}, [("a", "b")], seed=False)
