"""Paired world-level statistical comparisons and mechanism coverage checks."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import decimal
from decimal import Decimal, InvalidOperation
from itertools import combinations
import math
import re
from typing import Any

import numpy as np

DEFAULT_EXPECTED: tuple[int, ...] = tuple(range(81, 89))
METRICS: tuple[str, ...] = ("regular", "badge", "flag", "odd", "dev512")
_COVERAGE_EXTRA: tuple[str, ...] = ("same_total", "write")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")

_DEC_ZERO = Decimal("0")
_DEC_ONE = Decimal("1")
_DEC_TWO = Decimal("2")
_DEC_EIGHT = Decimal("8")
_DEC_ODD_TOL = Decimal("1e-10")
_DEC_NEG_001 = Decimal("-0.01")
_DEC_099 = Decimal("0.99")
_DEC_090 = Decimal("0.90")

_N_WORLDS = 8
_TOTAL_SAMPLES = _N_WORLDS ** _N_WORLDS  # 16,777,216
# Exact 1-based inverted_cdf ranks: ceil(0.025 * 8^8) = 419,431 and ceil(0.975 * 8^8) = 16,357,786.
_LOW_RANK = (_TOTAL_SAMPLES * 25 + 999) // 1000
_HIGH_RANK = (_TOTAL_SAMPLES * 975 + 999) // 1000


def _build_bootstrap_scheme(n: int = _N_WORLDS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact multinomial occupancy vectors and weights for all ``n^n`` ordered resamples."""
    fact_n = math.factorial(n)
    facts = [math.factorial(k) for k in range(n + 1)]
    occ_rows: list[list[int]] = []
    weights: list[int] = []
    for bars in combinations(range(2 * n - 1), n - 1):
        prev = -1
        counts: list[int] = []
        denom = 1
        for bar in bars:
            c = bar - prev - 1
            counts.append(c)
            denom *= facts[c]
            prev = bar
        last = (2 * n - 1) - prev - 1
        counts.append(last)
        denom *= facts[last]
        occ_rows.append(counts)
        weights.append(fact_n // denom)

    occ_int = np.asarray(occ_rows, dtype=np.int64)
    occ_f64 = occ_int.astype(np.float64)
    w_arr = np.asarray(weights, dtype=np.int64)
    return occ_int, occ_f64, w_arr


_OCCUPANCY_INT, _OCCUPANCY_F64, _WEIGHTS = _build_bootstrap_scheme(_N_WORLDS)


def _parse_exact_int(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be an exact integer, got bool {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not _INT_RE.fullmatch(s):
            raise ValueError(f"{field} must be an exact integer string, got {value!r}")
        return int(s)
    raise ValueError(f"{field} must be an exact integer, got {value!r} ({type(value).__name__})")


def _parse_unit_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{field} must be a finite scalar in [0, 1], got {value!r}")
    if isinstance(value, (int, np.integer)):
        d = Decimal(int(value))
    elif isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"{field} must be finite, got {value!r}")
        d = Decimal(str(f))
    elif isinstance(value, str):
        s = value.strip()
        if not s or "_" in s:
            raise ValueError(f"{field} must be a numeric string in [0, 1], got {value!r}")
        try:
            d = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"{field} is not a valid number: {value!r}") from exc
    else:
        raise ValueError(f"{field} must be a finite scalar in [0, 1], got {type(value).__name__}")

    if not d.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if d < _DEC_ZERO or d > _DEC_ONE:
        raise ValueError(f"{field} must lie in [0, 1], got {value!r}")
    return _DEC_ZERO if d == _DEC_ZERO else d


def _validate_expected(expected: Any) -> tuple[int, ...]:
    if isinstance(expected, (str, bytes, Mapping)) or not isinstance(expected, Iterable):
        raise ValueError("expected must be an iterable of 8 unique integers")
    items: list[int] = []
    for v in expected:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"expected elements must be exact integers, got {v!r} ({type(v).__name__})")
        items.append(int(v))
    if len(items) != _N_WORLDS or len(set(items)) != _N_WORLDS:
        raise ValueError(f"expected must contain exactly {_N_WORLDS} unique integers, got {items!r}")
    return tuple(items)


def _parse_group(
    rows: Any,
    expected: tuple[int, ...],
    extra_fields: tuple[str, ...] = (),
    *,
    label: str = "rows",
) -> tuple[str, dict[int, dict[str, Decimal]]]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError(f"{label} must be a list/iterable of {_N_WORLDS} dict rows")
    row_list = list(rows)
    if len(row_list) != _N_WORLDS:
        raise ValueError(f"{label} must contain exactly {_N_WORLDS} rows, got {len(row_list)}")

    expected_set = set(expected)
    by_world: dict[int, dict[str, Decimal]] = {}
    arm_name: str | None = None
    required_metrics = METRICS + extra_fields

    with decimal.localcontext() as ctx:
        ctx.prec = 50
        for idx, row in enumerate(row_list):
            if not isinstance(row, Mapping):
                raise ValueError(f"{label}[{idx}] must be a mapping/dict, got {type(row).__name__}")
            if "arm" not in row:
                raise ValueError(f"{label}[{idx}] missing required key 'arm'")
            arm = row["arm"]
            if not isinstance(arm, str) or not arm.strip():
                raise ValueError(f"{label}[{idx}]['arm'] must be a non-empty string, got {arm!r}")
            if arm_name is None:
                arm_name = arm
            elif arm != arm_name:
                raise ValueError(
                    f"{label} contains heterogeneous arms: {arm_name!r} vs {arm!r}"
                )

            if "world" not in row:
                raise ValueError(f"{label}[{idx}] missing required key 'world'")
            if "seed" not in row:
                raise ValueError(f"{label}[{idx}] missing required key 'seed'")
            world = _parse_exact_int(row["world"], f"{label}[{idx}]['world']")
            seed = _parse_exact_int(row["seed"], f"{label}[{idx}]['seed']")
            if seed != world + 2000:
                raise ValueError(
                    f"{label}[{idx}] seed {seed} does not match world + 2000 ({world + 2000})"
                )
            if world not in expected_set:
                raise ValueError(f"{label}[{idx}] unexpected world {world}; expected {expected}")
            if world in by_world:
                raise ValueError(f"{label} contains duplicate world {world}")

            parsed: dict[str, Decimal] = {}
            for key in required_metrics:
                if key not in row:
                    raise ValueError(f"{label}[{idx}] missing required key {key!r}")
                parsed[key] = _parse_unit_decimal(row[key], f"{label}[{idx}][{key!r}]")

            odd_expected = (parsed["badge"] + parsed["flag"]) / _DEC_TWO
            if abs(parsed["odd"] - odd_expected) > _DEC_ODD_TOL:
                raise ValueError(
                    f"{label}[{idx}] odd={parsed['odd']} deviates from "
                    f"(badge+flag)/2={odd_expected} by more than 1e-10"
                )

            by_world[world] = parsed

    if set(by_world.keys()) != expected_set:
        raise ValueError(f"{label} worlds {sorted(by_world)} do not match expected {sorted(expected_set)}")
    if arm_name is None:
        raise ValueError(f"{label} has no rows")
    return arm_name, by_world


def _exact_bootstrap_ci_8(diffs_dec: list[Decimal]) -> tuple[Decimal, Decimal]:
    """Compute exact 2.5% and 97.5% inverted_cdf quantiles over all 8^8 resampled means."""
    diffs_f64 = np.array([float(d) for d in diffs_dec], dtype=np.float64)
    vals_f64 = (_OCCUPANCY_F64 @ diffs_f64) / float(_N_WORLDS)
    order = np.argsort(vals_f64, kind="mergesort")
    sorted_vals = vals_f64[order]
    sorted_weights = _WEIGHTS[order]
    cum = np.cumsum(sorted_weights)

    results: list[Decimal] = []
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        for target_rank in (_LOW_RANK, _HIGH_RANK):
            pos = int(np.searchsorted(cum, target_rank, side="left"))
            pivot = float(sorted_vals[pos])
            tol = 1e-12
            lo = int(np.searchsorted(sorted_vals, pivot - tol, side="left"))
            hi = int(np.searchsorted(sorted_vals, pivot + tol, side="right"))
            base_weight = int(cum[lo - 1]) if lo > 0 else 0

            bucket: list[tuple[Decimal, int]] = []
            for idx in order[lo:hi]:
                idx_i = int(idx)
                occ_row = _OCCUPANCY_INT[idx_i]
                total = _DEC_ZERO
                for d_val, cnt in zip(diffs_dec, occ_row):
                    c_int = int(cnt)
                    if c_int:
                        total += d_val * c_int
                bucket.append((total / _DEC_EIGHT, int(_WEIGHTS[idx_i])))
            bucket.sort(key=lambda item: item[0])

            acc = base_weight
            chosen = bucket[-1][0]
            for exact_val, weight in bucket:
                acc += weight
                if acc >= target_rank:
                    chosen = exact_val
                    break
            results.append(_DEC_ZERO if chosen == _DEC_ZERO else chosen)

    return results[0], results[1]


def compare(
    left: Iterable[Mapping[str, Any]],
    right: Iterable[Mapping[str, Any]],
    *,
    expected: Iterable[int] = DEFAULT_EXPECTED,
) -> dict[str, float | int]:
    """Compare paired 8-world results (left - right) with exact 8^8 inverted_cdf 95% CIs."""
    exp_worlds = _validate_expected(expected)
    _, left_map = _parse_group(left, exp_worlds, label="left")
    _, right_map = _parse_group(right, exp_worlds, label="right")

    out: dict[str, float | int] = {}
    mean_decs: dict[str, Decimal] = {}
    low_decs: dict[str, Decimal] = {}

    with decimal.localcontext() as ctx:
        ctx.prec = 50
        for metric in METRICS:
            diffs_dec = [left_map[w][metric] - right_map[w][metric] for w in exp_worlds]
            mean_dec = sum(diffs_dec, _DEC_ZERO) / _DEC_EIGHT
            if mean_dec == _DEC_ZERO:
                mean_dec = _DEC_ZERO
            low_dec, high_dec = _exact_bootstrap_ci_8(diffs_dec)

            pos_cnt = sum(1 for d in diffs_dec if d > _DEC_ZERO)
            tie_cnt = sum(1 for d in diffs_dec if d == _DEC_ZERO)
            neg_cnt = sum(1 for d in diffs_dec if d < _DEC_ZERO)

            mean_decs[metric] = mean_dec
            low_decs[metric] = low_dec

            out[metric] = float(mean_dec)
            out[f"{metric}_low"] = float(low_dec)
            out[f"{metric}_high"] = float(high_dec)
            out[f"{metric}_pos"] = int(pos_cnt)
            out[f"{metric}_tie"] = int(tie_cnt)
            out[f"{metric}_neg"] = int(neg_cnt)

    pass_gain = int(
        int(out["odd_pos"]) >= 6
        and low_decs["odd"] > _DEC_ZERO
        and mean_decs["regular"] >= _DEC_NEG_001
    )
    noninferior_odd = int(low_decs["odd"] >= _DEC_NEG_001)
    out["pass_gain"] = pass_gain
    out["noninferior_odd"] = noninferior_odd
    return out


def coverage(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected: Iterable[int] = DEFAULT_EXPECTED,
) -> dict[str, int | list[int]]:
    """Evaluate per-world mechanism coverage (regular>=0.99; badge, flag, same_total, write>=0.90)."""
    exp_worlds = _validate_expected(expected)
    _, by_world = _parse_group(rows, exp_worlds, extra_fields=_COVERAGE_EXTRA, label="rows")

    passed_worlds: list[int] = []
    for world in sorted(exp_worlds):
        rec = by_world[world]
        if (
            rec["regular"] >= _DEC_099
            and rec["badge"] >= _DEC_090
            and rec["flag"] >= _DEC_090
            and rec["same_total"] >= _DEC_090
            and rec["write"] >= _DEC_090
        ):
            passed_worlds.append(world)

    return {
        "passed_worlds": len(passed_worlds),
        "passed": int(len(passed_worlds) >= 7),
        "worlds": passed_worlds,
    }
