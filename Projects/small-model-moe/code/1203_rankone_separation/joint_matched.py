"""Replay the joint panel with a calibrated materialized dense preconditioner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import joint as source
import numpy as np

B, D, CAL = source.B, source.D, source.CAL
ARMS = ("matched_dense", "estimated", "adam")


class MatchedDense:
    """Use the same calibration, then apply one fixed full preconditioner."""
    def __init__(self):
        self.calibrator = source.Split("estimated")
        self.w = self.calibrator.w
        self.h = None

    def predict_domain(self, x, j):
        return x @ self.w

    def update(self, x, y, route):
        if self.h is None:
            self.calibrator.update(x, y, route)
            if self.calibrator.active:
                # In row-vector coordinates the optimizer acts on the LEFT of
                # (x.T @ error). The complement retains the warm-up step size.
                lr0 = self.calibrator.lr
                self.h = lr0 * np.eye(D)
                for q, rate in zip(self.calibrator.q, self.calibrator.lr_block):
                    self.h += (rate - lr0) * (q @ q.T)
            return
        g = x.T @ (x @ self.w - y) / B
        self.w -= self.h @ g


def assemble(split):
    if not split.active:
        return split.w
    w = split.w.copy()
    for q, local in zip(split.q, split.local):
        w += q @ (local - q.T @ split.w)
    return w


def make(arm, chosen):
    if arm == "matched_dense":
        return MatchedDense()
    return source.make_model(arm, chosen[arm])


def check_pair(seed, batches, cap, threshold):
    # Assess every supported input-output coordinate and tested update, including
    # the warm handoff. A prediction on off-domain arbitrary vectors is undefined
    # for this conditional equivalence claim.
    stream = source.Stream(seed)
    dense, split = MatchedDense(), source.Split("estimated")
    rows = []
    domain_axes = [stream.left[:, :4].T]
    domain_axes += [np.vstack([domain_axes[0], stream.left[:, s].T]) for s in source.SLICES]
    first = None
    for t, b in enumerate(batches[:cap], start=1):
        dense.update(*b)
        split.update(*b)
        matrix_gap = float(np.abs(dense.w - assemble(split)).max())
        predictions_gap = max(float(np.abs(dense.predict_domain(x, j) -
                                          split.predict_domain(x, j)).max())
                              for j, x in enumerate(domain_axes))
        risk = stream.risk(dense)
        risk_gap = max(abs(a - b) for a, b in zip(risk, stream.risk(split)))
        if first is None and max(risk) <= threshold:
            first = t
        rows.append([seed, t, *risk, matrix_gap, predictions_gap, risk_gap])
    assert first == cap and max(max(r[-3:]) for r in rows) < 1e-10
    q = np.hstack(split.q)
    return rows, float(np.linalg.norm(q.T @ q - np.eye(D), ord=2))


def timed(arm, chosen, batches, steps):
    start = perf_counter_ns()
    model = make(arm, chosen)
    for i in range(steps):
        model.update(*batches[i])
    return (perf_counter_ns() - start) / 1e9


def core_macs(arm, batches, hit):
    # Input is fixed. Two products per sample for forward and dW. Elementwise
    # optimizer operations, dispatch, calibration and H assembly are separate.
    total = 2 * D**2 * B * hit
    if arm == "matched_dense":
        total += D**3 * max(0, hit - CAL)
    if arm == "estimated":
        for _, _, routes in batches[CAL:hit]:
            active_rank_sum = int((4 + 4 * (routes != 0)).sum())
            total += 4 * D * active_rank_sum
    return total


def run(infile, out, cpu):
    os.sched_setaffinity(0, {cpu})
    original = json.loads(infile.read_text())
    assert original["sha256"] == hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    caps = {}
    for row in original["rows"]:
        if row["arm"] in ARMS:
            caps.setdefault(row["seed"], {})[row["arm"]] = row["steps"]
    chosen = original["selected"]
    threshold = original["config"]["guard"]
    records, rows = [], []
    for seed, stops in sorted(caps.items()):
        hits = {"matched_dense": stops["estimated"], **stops}
        stream = source.Stream(seed)
        batches = [stream.batch() for _ in range(max(hits.values()))]
        paths, q_gap = check_pair(seed, batches, hits["matched_dense"], threshold)
        rows.extend(paths)
        seconds = {arm: [] for arm in ARMS}
        order = []
        rng = np.random.default_rng(16000 + seed)
        for repeat in range(8):
            trial_order = list(rng.permutation(ARMS))
            order.append(trial_order)
            for arm in trial_order:
                duration = timed(arm, chosen, batches, hits[arm])
                if repeat:
                    seconds[arm].append(duration)
        records.append({"seed": seed, "hits": hits, "max_supported_axis_gap": max(r[-2] for r in paths),
                        "max_assembled_matrix_gap": max(r[-3] for r in paths),
                        "max_population_risk_gap": max(r[-1] for r in paths), "q_orthogonality_error": q_gap,
                        "matrix_train_MACs": {a: core_macs(a, batches, t) for a, t in hits.items()},
                        "seconds": seconds, "repeat_order_including_discarded_warmup": order})
    with (out / "path.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "step", "overall", "tail", "common", "max_assembled_matrix_error",
                    "max_domain_axis_prediction_error", "max_population_risk_error"])
        w.writerows(rows)
    summary = {}
    for a in ARMS:
        per_seed_times = [np.median(r["seconds"][a]) for r in records]
        per_seed_macs = [r["matrix_train_MACs"][a] for r in records]
        summary[a] = {"steps_median": float(np.median([r["hits"][a] for r in records])),
                      "median_ms_to_threshold": 1000 * float(np.median(per_seed_times)),
                      "median_core_MACs_to_threshold": float(np.median(per_seed_macs))}
    pairs = {}
    for a, b in (("matched_dense", "estimated"), ("adam", "estimated"), ("adam", "matched_dense")):
        ratios = [np.median(r["seconds"][a]) / np.median(r["seconds"][b]) for r in records]
        mac_ratios = [r["matrix_train_MACs"][a] / r["matrix_train_MACs"][b] for r in records]
        pairs[a + "_over_" + b] = {
            "paired_time_ratio_median_min_max": [float(np.median(ratios)), float(min(ratios)), float(max(ratios))],
            "paired_core_MAC_ratio_median_min_max": [float(np.median(mac_ratios)), float(min(mac_ratios)), float(max(mac_ratios))]}
    report = {
        "source_joint_sha256": original["sha256"], "source_joint_json_sha256": hashlib.sha256(infile.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cpu": cpu, "blas": source.threadpool_info(), "threshold": threshold, "learning_rates": chosen,
        "timing": "Seed-paired sequential randomized order per repetition on one pinned CPU/one BLAS thread. Discard first repetition; keep seven. Includes constructor, warm-up training, on-stream calibration, SVD/transfer diagnostics and H assembly, updates/dispatch up to actual seed-specific hit. Excludes synthetic data generation/storage, exact-risk checking and serialization.",
        "core_MACs": "Forward and weight-gradient products; D split adds coordinate projection, residual removal, local prediction and local gradient; dense H @ G charged D^3 per post-transfer batch. Calibration linear algebra and H assembly excluded; H assembly adds D^3 MACs per run. Elementwise/memory/dispatch omitted. Raw timings include all model-side setup and all updates.",
        "summary": summary, "paired": pairs, "records": records,
    }
    (out / "joint_matched.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summary": summary, "paired": pairs}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=source.OUT / "joint.json")
    parser.add_argument("--out", type=Path, default=source.OUT / "matched")
    parser.add_argument("--cpu", type=int, default=152)
    args = parser.parse_args()
    run(args.original, args.out, args.cpu)
