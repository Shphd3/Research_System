"""Measure equal-quality crossing times from the verified common EVAL grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conditional_capacity_e16 import DATA, rare_word_flags
from plot_narrow896_losses import CANDIDATE_RUN, EVAL_SHA, load_position_losses, verify


ARMS = ("A0", "Narrow896")
MILESTONES = {500_000_000, 1_000_000_000, 3_000_000_000}


def measured():
    token_file = DATA / "EVAL_tokens.npy"
    verify(token_file, EVAL_SHA)
    tokens = np.load(token_file, mmap_mode="r")[1:].reshape(1024, 2048)
    rare = rare_word_flags()[tokens]
    denominators = np.stack([np.full(1024, 2048), rare.sum(axis=1)], axis=-1)
    nll, receipts = {}, {}
    for file in sorted(CANDIDATE_RUN.glob("eval_*.json")):
        row = json.loads(file.read_text())
        n = row["tokens"]
        paired = row["paired_a0"]
        if paired["status"] != "PAIRED" or n not in MILESTONES:
            continue
        assert row["eval_token_sha256"] == EVAL_SHA
        rows = []
        for position in (paired, row):
            scores = load_position_losses(Path(position["position_file"]), position["position_sha256"])
            rows.append(np.stack([scores.sum(1), (scores * rare).sum(1)], axis=-1))
        receipts[n] = {"Narrow896": row["position_sha256"], "A0": paired["position_sha256"], "summary": str(file)}
        nll[n] = np.stack(rows)
    assert nll.keys() == MILESTONES
    grid = np.array(sorted(nll))
    sums = np.stack([nll[k] for k in grid], axis=0)
    points = sums.sum(axis=2) / denominators.sum(axis=0)
    np.testing.assert_allclose(points[1, 0], [3.779426355205364, np.log(532.0316215792224)], rtol=0, atol=1e-10)
    return grid, points, sums, denominators, receipts


def crossing(grid, curve, quality, coordinate):
    flags = np.all(curve <= quality + 1e-12, axis=1)
    observed = np.flatnonzero(flags)
    if not observed.size:
        return None, [int(grid[-1]), None], None, None
    idx = observed[0]
    if idx == 0:
        return int(grid[0]), [None, int(grid[0])], None, None
    # Only the adjacent observed bracket is interpolated. A between-point crossing can be missed.
    y0, y1 = curve[idx - 1 : idx + 1]
    bad = y0 > quality + 1e-12
    fraction = np.clip(np.divide(y0 - quality, y0 - y1, out=np.zeros(2), where=bad), 0, 1)
    axis = np.asarray(grid, dtype=float) if coordinate == "linear_tokens" else np.log(grid)
    metric_crossings = axis[idx - 1] + (axis[idx] - axis[idx - 1]) * fraction
    if coordinate != "linear_tokens":
        metric_crossings = np.exp(metric_crossings)
    return int(grid[idx]), [int(grid[idx - 1]), int(grid[idx])], float(metric_crossings.max()), metric_crossings.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grid, points, sums, denom, sources = measured()
    samples = np.random.default_rng(292030).multinomial(1024, np.ones(1024) / 1024, size=6000).astype(np.float64)
    boot = np.einsum("bs,tasm->btam", samples, sums, optimize=True) / (samples @ denom)[:, None, None, :]
    rows = [{"tokens": int(n), "model": arm, "overall_nll": points[i, j, 0], "rare_word_nll": points[i, j, 1]}
            for i, n in enumerate(grid) for j, arm in enumerate(ARMS)]
    by_target = []
    for target_name, target_index, target_arm in (("prespecified_A0_1B", 1, 0),
                                                   ("local_A0_3B", 2, 0), ("local_Narrow896_3B", 2, 1)):
        thresholds = points[target_index, target_arm]
        for coordinate in ("linear_tokens", "log_tokens"):
            measurements = [crossing(grid, points[:, a], thresholds, coordinate) for a in range(2)]
            boot_results = [[crossing(grid, point[:, a], point[target_index, target_arm], coordinate)[2]
                             for a in range(2)] for point in boot]
            summary = {"target": target_name, "thresholds": dict(zip(("overall_nll", "rare_word_nll"), thresholds.tolist())),
                       "coordinate": coordinate, "models": {}}
            for a, arm in enumerate(ARMS):
                token, bracket, fitted, by_metric = measurements[a]
                draws = np.array([v[a] for v in boot_results if v[a] is not None])
                summary["models"][arm] = {"first_observed_joint_hit_tokens": token, "adjacent_observed_bracket": bracket,
                    "local_interpolated_tokens": fitted, "local_interpolated_by_metric": by_metric,
                    "bootstrap_valid_interpolations": len(draws), "conditional_interpolation_ci95": None if not len(draws) else np.quantile(draws, [.025, .975]).tolist()}
            complete = np.array([v for v in boot_results if None not in v])
            fits = [m[2] for m in measurements]
            summary["ratio_A0_over_Narrow896"] = None if None in fits else fits[0] / fits[1]
            summary["ratio_A0_over_Narrow896_ci95"] = None if not len(complete) else np.quantile(complete[:, 0] / complete[:, 1], [.025, .975]).tolist()
            summary["joint_interpolation_bootstrap_count"] = len(complete)
            summary["token_difference_A0_minus_Narrow896"] = None if None in fits else fits[0] - fits[1]
            summary["token_difference_A0_minus_Narrow896_ci95"] = None if not len(complete) else np.quantile(complete[:, 0] - complete[:, 1], [.025, .975]).tolist()
            by_target.append(summary)
    results = {"grid": grid.tolist(), "raw_metrics": rows, "sources": sources, "estimates": by_target,
              "definitions": ["Hit means both held-out NLLs are no larger than the reference thresholds on the same EVAL panel.",
                "Adjacent measured bracket is a window between a failed and passed observed point; no monotonicity is assumed for unmeasured times and no globally first crossing is identified.",
                "Interpolated values are descriptive model-dependent inversions of the adjacent bracket; the later of the two separately interpolated metric crossings.",
                "Intervals resample the same whole EVAL sequences across all milestones, arms, and reference thresholds; they exclude training-run and interpolation-model uncertainty."]}
    (args.out / "narrow896_equal_quality.json").write_text(json.dumps(results, indent=2) + "\n")
    with (args.out / "narrow896_equal_quality_grid.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for answer in by_target:
        print(answer["target"], answer["coordinate"], answer["models"], answer["ratio_A0_over_Narrow896"])


if __name__ == "__main__":
    main()
