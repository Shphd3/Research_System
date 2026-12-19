"""CPU pytest suite for rare_comparisons.compare and rare_comparisons.coverage."""
from __future__ import annotations

import copy
import csv
import io
from itertools import product
import math
from typing import Any

import numpy as np
import pytest

from rare_comparisons import (
    DEFAULT_EXPECTED,
    METRICS,
    _OCCUPANCY_INT,
    _WEIGHTS,
    _build_bootstrap_scheme,
    compare,
    coverage,
)


def _make_row(
    world: int,
    *,
    arm: str = "model_a",
    regular: Any = 0.995,
    badge: Any = 0.92,
    flag: Any = 0.94,
    odd: Any = None,
    dev512: Any = 0.85,
    seed: Any = None,
    same_total: Any = None,
    write: Any = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if odd is None:
        odd = round(0.5 * (float(badge) + float(flag)), 12)
    row: dict[str, Any] = {
        "arm": arm,
        "world": world,
        "seed": world + 2000 if seed is None else seed,
        "regular": regular,
        "badge": badge,
        "flag": flag,
        "odd": odd,
        "dev512": dev512,
    }
    if same_total is not None:
        row["same_total"] = same_total
    if write is not None:
        row["write"] = write
    if extra:
        row.update(extra)
    return row


def _make_group(
    worlds: tuple[int, ...] = DEFAULT_EXPECTED,
    *,
    arm: str = "arm_x",
    regulars: list[Any] | Any = 0.995,
    badges: list[Any] | Any = 0.92,
    flags: list[Any] | Any = 0.92,
    dev512s: list[Any] | Any = 0.80,
    same_totals: list[Any] | Any = None,
    writes: list[Any] | Any = None,
) -> list[dict[str, Any]]:
    def _at(val: Any, idx: int) -> Any:
        return val[idx] if isinstance(val, list) else val

    rows = []
    for i, w in enumerate(worlds):
        rows.append(
            _make_row(
                w,
                arm=arm,
                regular=_at(regulars, i),
                badge=_at(badges, i),
                flag=_at(flags, i),
                dev512=_at(dev512s, i),
                same_total=None if same_totals is None else _at(same_totals, i),
                write=None if writes is None else _at(writes, i),
                extra={"ignored_col": f"meta_{w}"},
            )
        )
    return rows


def test_bootstrap_scheme_exact_multinomial_and_small_n_inverted_cdf() -> None:
    assert _OCCUPANCY_INT.shape == (6435, 8)
    assert (_OCCUPANCY_INT >= 0).all()
    assert (_OCCUPANCY_INT.sum(axis=1) == 8).all()
    assert int(_WEIGHTS.sum()) == 8**8

    # Explicitly enumerate all n^n ordered samples for n=2, 3, 4, 5 and match np.percentile(..., inverted_cdf).
    rng = np.random.default_rng(123)
    for n in (2, 3, 4, 5):
        occ_int, occ_f64, weights = _build_bootstrap_scheme(n)
        assert int(weights.sum()) == n**n
        for diffs in (
            np.array([0.0] * (n // 2) + [0.2] * (n - n // 2)),
            rng.uniform(-0.3, 0.3, size=n),
        ):
            all_means = np.array([sum(sample) / n for sample in product(diffs, repeat=n)], dtype=np.float64)
            expected_lo, expected_hi = np.percentile(all_means, [2.5, 97.5], method="inverted_cdf")

            vals = (occ_f64 @ diffs) / float(n)
            order = np.argsort(vals, kind="mergesort")
            cum = np.cumsum(weights[order])
            total = n**n
            lo_rank = (total * 25 + 999) // 1000
            hi_rank = (total * 975 + 999) // 1000
            got_lo = vals[order[int(np.searchsorted(cum, lo_rank, side="left"))]]
            got_hi = vals[order[int(np.searchsorted(cum, hi_rank, side="left"))]]
            assert math.isclose(got_lo, float(expected_lo), abs_tol=1e-15)
            assert math.isclose(got_hi, float(expected_hi), abs_tol=1e-15)


def test_two_point_exact_binomial_ci_boundaries_and_float_precision() -> None:
    # 1. Exact two-point 4 zeros + 4 of +0.2: Binomial(8, 0.5) -> low=0.025, high=0.175.
    left = _make_group(
        arm="model_a",
        regulars=[0.98] * 8,  # Exact -0.01 vs 0.99 (0.98 - 0.99 = -0.010000000000000009 in f64!)
        badges=[0.5, 0.5, 0.5, 0.5, 0.7, 0.7, 0.7, 0.7],
        flags=[0.5, 0.5, 0.5, 0.5, 0.7, 0.7, 0.7, 0.7],
    )
    right = _make_group(
        arm="model_b",
        regulars=[0.99] * 8,
        badges=[0.5] * 8,
        flags=[0.5] * 8,
    )
    res = compare(left, right)
    assert math.isclose(res["odd"], 0.1, abs_tol=1e-15)
    assert math.isclose(res["odd_low"], 0.025, abs_tol=1e-15)
    assert math.isclose(res["odd_high"], 0.175, abs_tol=1e-15)
    assert (res["odd_pos"], res["odd_tie"], res["odd_neg"]) == (4, 4, 0)
    assert math.isclose(res["regular"], -0.01, abs_tol=1e-15)
    # odd_pos == 4 < 6 -> pass_gain=0, but odd_low=0.025 >= -0.01 -> noninferior_odd=1.
    assert res["pass_gain"] == 0 and type(res["pass_gain"]) is int
    assert res["noninferior_odd"] == 1 and type(res["noninferior_odd"]) is int

    # 2. Exact two-point 6 positive (+0.2) + 2 zero -> low=0.075, high=0.2, regular=-0.01 -> pass_gain=1.
    left6 = _make_group(
        arm="same_arm",  # Cross-exposure comparison: same arm allowed!
        regulars=[0.98] * 8,
        badges=[0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
        flags=[0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
    )
    right6 = _make_group(arm="same_arm", regulars=[0.99] * 8, badges=[0.5] * 8, flags=[0.5] * 8)
    res6 = compare(left6, right6)
    assert math.isclose(res6["odd_low"], 0.075, abs_tol=1e-15)
    assert math.isclose(res6["odd_high"], 0.2, abs_tol=1e-15)
    assert (res6["odd_pos"], res6["odd_tie"], res6["odd_neg"]) == (6, 2, 0)
    assert res6["pass_gain"] == 1
    assert res6["noninferior_odd"] == 1

    # Regular drop strictly worse than -0.01 (-0.010001) must fail pass_gain.
    left6_bad_reg = _make_group(
        arm="same_arm",
        regulars=[0.979999] * 8,
        badges=[0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
        flags=[0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
    )
    assert compare(left6_bad_reg, right6)["pass_gain"] == 0

    # 3. Exact odd_low == 0.0 boundary: 7 worlds +0.09, 1 world -0.15 -> Y=3 mean=(5*0.09-3*0.15)/8 == 0.0.
    left_zero_low = _make_group(
        arm="m1",
        badges=[0.35, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59],
        flags=[0.35, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59],
    )
    right_zero_low = _make_group(arm="m2", badges=[0.50] * 8, flags=[0.50] * 8)
    res_zl = compare(left_zero_low, right_zero_low)
    assert res_zl["odd_pos"] == 7 and res_zl["odd_low"] == 0.0
    assert res_zl["pass_gain"] == 0  # strict odd_low > 0 required!
    assert res_zl["noninferior_odd"] == 1

    # Slightly above 0 (-0.1499 -> odd_low = +0.0000375 > 0) -> pass_gain == 1.
    left_pos_low = _make_group(
        arm="m1",
        badges=[0.3501, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59],
        flags=[0.3501, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59, 0.59],
    )
    res_pl = compare(left_pos_low, right_zero_low)
    assert res_pl["odd_low"] > 0.0 and res_pl["pass_gain"] == 1

    # 4. Exact odd_low == -0.01 boundary (tests binary64 drift 0.88-0.80 & 0.74-0.90):
    # 7 worlds +0.08, 1 world -0.16 -> Y=3 mean=(5*0.08 - 3*0.16)/8 == -0.01 exact!
    left_ni = _make_group(
        arm="m1",
        badges=[0.74, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88],
        flags=[0.74, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88],
    )
    right_ni = _make_group(
        arm="m2",
        badges=[0.90, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
        flags=[0.90, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80],
    )
    res_ni = compare(left_ni, right_ni)
    assert math.isclose(res_ni["odd_low"], -0.01, abs_tol=1e-15)
    assert res_ni["noninferior_odd"] == 1
    assert res_ni["pass_gain"] == 0

    # Strictly below -0.01 (-0.160001 -> odd_low = -0.010000375) -> noninferior_odd == 0.
    left_ni_fail = _make_group(
        arm="m1",
        badges=[0.739999, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88],
        flags=[0.739999, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88],
    )
    assert compare(left_ni_fail, right_ni)["noninferior_odd"] == 0


def test_world_matching_shuffling_csv_dictreader_and_non_mutation() -> None:
    left_ordered = _make_group(
        arm="exp_a",
        regulars=[0.99, 0.991, 0.992, 0.993, 0.994, 0.995, 0.996, 0.997],
        badges=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        flags=[0.62, 0.67, 0.72, 0.77, 0.82, 0.87, 0.92, 0.97],
        dev512s=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85],
    )
    right_ordered = _make_group(
        arm="exp_b",
        regulars=[0.99] * 8,
        badges=[0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
        flags=[0.57, 0.62, 0.67, 0.72, 0.77, 0.82, 0.87, 0.92],
        dev512s=[0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    )

    # Shuffle left and right in different orders -> must still pair by world, giving constant +0.05!
    perm_l = [3, 7, 0, 5, 2, 6, 1, 4]
    perm_r = [6, 2, 4, 1, 7, 0, 5, 3]
    left_shuf = [left_ordered[i] for i in perm_l]
    right_shuf = [right_ordered[i] for i in perm_r]

    left_snap = copy.deepcopy(left_shuf)
    right_snap = copy.deepcopy(right_shuf)

    res_ord = compare(left_ordered, right_ordered)
    res_shuf = compare(left_shuf, right_shuf)
    assert res_ord == res_shuf
    assert left_shuf == left_snap and right_shuf == right_snap
    assert math.isclose(res_shuf["odd"], 0.05, abs_tol=1e-15)
    assert math.isclose(res_shuf["odd_low"], 0.05, abs_tol=1e-15)
    assert math.isclose(res_shuf["odd_high"], 0.05, abs_tol=1e-15)
    assert res_shuf["pass_gain"] == 1

    # Round-trip through csv.DictReader (all values are strings) with extra column.
    fields = ["arm", "world", "seed", "regular", "badge", "flag", "odd", "dev512", "ignored_col"]
    buf_l, buf_r = io.StringIO(), io.StringIO()
    for buf, rows in ((buf_l, left_shuf), (buf_r, right_shuf)):
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        buf.seek(0)
    csv_left = list(csv.DictReader(buf_l))
    csv_right = list(csv.DictReader(buf_r))
    res_csv = compare(csv_left, csv_right)
    assert res_csv == res_ord

    # Check exact flat output key set (5 * 6 + 2 = 32 keys).
    expected_keys = {"pass_gain", "noninferior_odd"}
    for m in METRICS:
        expected_keys.update({m, f"{m}_low", f"{m}_high", f"{m}_pos", f"{m}_tie", f"{m}_neg"})
    assert set(res_csv.keys()) == expected_keys


def test_coverage_thresholds_ordering_and_missing_fields() -> None:
    # All 8 worlds at exact thresholds (0.99 / 0.90) except world 84 fails write=0.899999 -> 7/8 pass!
    writes = [0.90, 0.90, 0.90, 0.899999, 0.90, 0.90, 0.90, 0.90]
    rows_7 = _make_group(
        arm="mech_arm",
        regulars=[0.99] * 8,
        badges=[0.90] * 8,
        flags=[0.90] * 8,
        same_totals=[0.90] * 8,
        writes=writes,
    )
    # Shuffle input order; output worlds must still be sorted ascending.
    shuffled = [rows_7[i] for i in [5, 0, 7, 3, 2, 6, 1, 4]]
    snap = copy.deepcopy(shuffled)
    cov7 = coverage(shuffled)
    assert shuffled == snap
    assert cov7 == {"passed_worlds": 7, "passed": 1, "worlds": [81, 82, 83, 85, 86, 87, 88]}
    assert type(cov7["passed"]) is int

    # 6/8 worlds pass (also fail regular=0.989999 on world 88) -> passed == 0.
    rows_6 = copy.deepcopy(rows_7)
    rows_6[7]["regular"] = 0.989999
    cov6 = coverage(rows_6)
    assert cov6 == {"passed_worlds": 6, "passed": 0, "worlds": [81, 82, 83, 85, 86, 87]}

    # Check each of the 5 criteria individually failing at world 81.
    for field, bad_val in (
        ("regular", 0.9899),
        ("badge", 0.8999),
        ("flag", 0.8999),
        ("same_total", 0.8999),
        ("write", 0.8999),
    ):
        rows = _make_group(
            arm="mech_arm",
            regulars=0.99,
            badges=0.90,
            flags=0.90,
            same_totals=0.90,
            writes=0.90,
        )
        rows[0][field] = bad_val
        if field in ("badge", "flag"):
            rows[0]["odd"] = 0.5 * (rows[0]["badge"] + rows[0]["flag"])
        cov = coverage(rows)
        assert cov["passed_worlds"] == 7 and 81 not in cov["worlds"]

    # Missing same_total or write (standard model rows) MUST raise ValueError, never default to 0.
    std_rows = _make_group(arm="std_arm")
    with pytest.raises(ValueError, match="same_total"):
        coverage(std_rows)
    only_st = _make_group(arm="std_arm", same_totals=0.95)
    with pytest.raises(ValueError, match="write"):
        coverage(only_st)
    empty_str_w = _make_group(arm="std_arm", same_totals=0.95, writes="")
    with pytest.raises(ValueError):
        coverage(empty_str_w)

    # Custom expected worlds work in both compare and coverage.
    custom = tuple(range(1, 9))
    c_rows = _make_group(worlds=custom, arm="custom_arm", regulars=0.99, badges=0.91, flags=0.91, same_totals=0.91, writes=0.91)
    assert coverage(c_rows, expected=custom) == {"passed_worlds": 8, "passed": 1, "worlds": list(custom)}
    assert compare(c_rows, c_rows, expected=custom)["odd"] == 0.0


def test_validation_errors_for_malformed_inputs() -> None:
    base = _make_group(arm="valid_arm")

    # 1. Invalid expected tuples.
    for bad_exp in (
        tuple(range(81, 88)),  # only 7
        tuple(range(81, 90)),  # 9
        (81, 81, 83, 84, 85, 86, 87, 88),  # duplicate
        (81.0, 82, 83, 84, 85, 86, 87, 88),  # float
        ("81", 82, 83, 84, 85, 86, 87, 88),  # string
        (True, 82, 83, 84, 85, 86, 87, 88),  # bool
    ):
        with pytest.raises(ValueError):
            compare(base, base, expected=bad_exp)  # type: ignore[arg-type]

    # 2. Wrong row count, empty list, non-list.
    with pytest.raises(ValueError):
        compare([], base)
    with pytest.raises(ValueError):
        compare(base[:7], base)
    with pytest.raises(ValueError):
        compare(base + [base[0]], base)

    # 3. Duplicate world / seed mismatch / wrong world set.
    dup = copy.deepcopy(base)
    dup[7]["world"] = 81
    dup[7]["seed"] = 2081
    with pytest.raises(ValueError):
        compare(dup, base)

    bad_seed = copy.deepcopy(base)
    bad_seed[0]["seed"] = 2082  # mismatch world 81
    with pytest.raises(ValueError):
        compare(bad_seed, base)

    wrong_world = copy.deepcopy(base)
    wrong_world[0]["world"] = 99
    wrong_world[0]["seed"] = 2099
    with pytest.raises(ValueError):
        compare(wrong_world, base)

    # 4. Inexact integers and bools for world/seed.
    for field, bad_val in (
        ("world", 81.5),
        ("world", 81.0),
        ("world", "81.0"),
        ("world", "81.5"),
        ("world", True),
        ("world", ""),
        ("seed", 2081.0),
        ("seed", "2081.0"),
        ("seed", False),
    ):
        bad = copy.deepcopy(base)
        bad[0][field] = bad_val
        with pytest.raises(ValueError):
            compare(bad, base)

    # 5. Heterogeneous arm or empty/non-string arm.
    het = copy.deepcopy(base)
    het[3]["arm"] = "other_arm"
    with pytest.raises(ValueError):
        compare(het, base)
    for bad_arm in ("", "   ", None, 123, True):
        bad = copy.deepcopy(base)
        for row in bad:
            row["arm"] = bad_arm
        with pytest.raises(ValueError):
            compare(bad, base)

    # 6. Missing keys, bools, NaN/Inf, out-of-range, non-numeric strings, bad odd identity.
    for key in ("arm", "world", "seed", "regular", "badge", "flag", "odd", "dev512"):
        bad = copy.deepcopy(base)
        del bad[2][key]
        with pytest.raises(ValueError):
            compare(bad, base)

    for bad_val in (True, False, None, "", "abc", "nan", "inf", float("nan"), float("inf"), -0.01, 1.01):
        bad = copy.deepcopy(base)
        bad[1]["regular"] = bad_val
        with pytest.raises(ValueError):
            compare(bad, base)

    # odd identity tolerance: exact 1e-10 allowed, >1e-10 rejected.
    ok_odd = copy.deepcopy(base)
    ok_odd[0]["odd"] = "0.9200000001"
    assert compare(ok_odd, base)["odd_pos"] == 1

    bad_odd = copy.deepcopy(base)
    bad_odd[0]["odd"] = "0.9200000001001"
    with pytest.raises(ValueError, match="odd"):
        compare(bad_odd, base)
