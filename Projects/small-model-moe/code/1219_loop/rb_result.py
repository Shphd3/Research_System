"""Summarize four-slot readback training and paired held-out evaluations.

n_targets counts positions in one panel before averaging seeds. For contrasts,
confidence intervals resample documents after averaging the three seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (1213, 1214, 1215)
TRAIN_ARMS = ("v6", "pool", "aligned")
PANEL_ARMS = (*TRAIN_ARMS, "shift", "off")
PAIRS = (("pool", "v6"), ("aligned", "v6"), ("aligned", "pool"),
         ("shift", "aligned"), ("off", "aligned"))
WINDOWS = {"all": slice(0, 255), "prefix": slice(0, 128), "suffix": slice(128, 255),
           "first16": slice(128, 144), "later": slice(144, 255)}
STEPS = (0, 48, 96)
TRAIN_TARGETS_PER_STEP = 16 * 255
CURVE_ROWS, PANEL_ROWS, POSITIONS = 128, 256, 255


def load_nll(path, rows):
    values = np.load(path)
    if values.shape != (rows, POSITIONS) or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected finite NLL with shape {(rows, POSITIONS)}")
    return values.astype(np.float64)


def load_run(directory, arm, seed):
    info = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config = info["config"]
    expected = {"arm": arm, "seed": seed, "steps": STEPS[-1], "batch": 16, "eval_every": 48,
                "eval_rows": CURVE_ROWS, "row_tokens": 256, "targets_per_row": POSITIONS,
                "first_train_row": 32768, "eval_start": 0, "base_step": 1024}
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{directory}: expected {key}={value}, got {config[key]}")
    with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    schedule = [("eval", 0)]
    for step in range(1, STEPS[-1] + 1):
        schedule.append(("train", step))
        if step in STEPS:
            schedule.append(("eval", step))
    if [(row["event"], row["step"]) for row in events] != schedule:
        raise ValueError(f"{directory}: unexpected training or evaluation steps")

    arrays = {}
    for row in events:
        step = row["step"]
        if row["tokens_seen"] != step * TRAIN_TARGETS_PER_STEP or not np.isfinite(row["loss"]):
            raise ValueError(f"{directory}: invalid cumulative targets or loss at step {step}")
        if row["event"] == "train":
            if row["effective_tokens"] != TRAIN_TARGETS_PER_STEP:
                raise ValueError(f"{directory}: invalid training denominator at step {step}")
        else:
            nll = load_nll(directory / f"eval_{step:06d}.npy", CURVE_ROWS)
            if row["eval_targets"] != nll.size:
                raise ValueError(f"{directory}: invalid evaluation denominator at step {step}")
            if not np.isclose(nll.mean(), row["loss"], rtol=0, atol=1e-12):
                raise ValueError(f"{directory}: logged evaluation loss differs from the NLL array at step {step}")
            arrays[step] = nll
    return config, info["initial"]["model_sha256"], arrays


def load_curves(root):
    runs = {(arm, seed): load_run(root / "train" / f"{arm}_{seed}", arm, seed)
            for arm in TRAIN_ARMS for seed in SEEDS}
    hashes = runs["v6", SEEDS[0]][0]["data_sha256"]
    for seed in SEEDS:
        configs = []
        initial = set()
        for arm in TRAIN_ARMS:
            config, digest, _ = runs[arm, seed]
            if config["data_sha256"] != hashes:
                raise ValueError(f"{arm}/{seed}: training or evaluation data hash differs")
            configs.append({key: value for key, value in config.items() if key != "arm"})
            initial.add(digest)
        if len(initial) != 1 or any(config != configs[0] for config in configs[1:]):
            raise ValueError(f"Seed {seed}: initial weights or matched run configuration differs across arms")
    return {(arm, step): np.stack([runs[arm, seed][2][step] for seed in SEEDS])
            for step in STEPS for arm in TRAIN_ARMS}


def load_panel(root):
    with np.load(root / "panel" / "selection.npz") as selection:
        for key in ("rows", "doc_ids"):
            values = selection[key]
            if values.shape != (PANEL_ROWS,) or np.unique(values).size != PANEL_ROWS:
                raise ValueError(f"Panel {key} must contain {PANEL_ROWS} unique entries")
    return {arm: np.stack([load_nll(root / "eval" / f"{arm}_{seed}.npy", PANEL_ROWS) for seed in SEEDS])
            for arm in PANEL_ARMS}


def denominators(window, n_rows):
    width = window.stop - window.start
    return {"n_rows": n_rows, "targets_per_row": width, "n_targets": n_rows * width}


def loss_rows(values, labels):
    for name, window in WINDOWS.items():
        denominator = denominators(window, values.shape[1])
        means = values[..., window].mean(axis=(1, 2))
        for seed, count, mean in zip((*SEEDS, "all"), (1, 1, 1, len(SEEDS)), (*means, means.mean()), strict=True):
            yield {**labels, "window": name, "seed": seed, "n_seeds": count, **denominator, "nll": float(mean)}


def paired_rows(panel, draws):
    for arm, reference in PAIRS:
        delta = panel[arm] - panel[reference]
        for name, window in WINDOWS.items():
            per_seed_doc = delta[..., window].mean(axis=-1)
            per_document = per_seed_doc.mean(axis=0)
            estimates = per_document[draws].mean(axis=1)
            low, high = np.quantile(estimates, (0.025, 0.975))
            labels = {"contrast": f"{arm}-{reference}", "arm": arm, "reference": reference,
                      "step": STEPS[-1], "tokens_seen": STEPS[-1] * TRAIN_TARGETS_PER_STEP,
                      "window": name, **denominators(window, delta.shape[1])}
            for seed, mean in zip(SEEDS, per_seed_doc.mean(axis=1), strict=True):
                yield {**labels, "seed": seed, "n_seeds": 1, "mean_delta_nll": float(mean),
                       "ci95_low": None, "ci95_high": None}
            yield {**labels, "seed": "all", "n_seeds": len(SEEDS), "mean_delta_nll": float(per_document.mean()),
                   "ci95_low": float(low), "ci95_high": float(high)}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    curves = load_curves(args.root)
    panel = load_panel(args.root)
    draws = np.random.default_rng(1219).integers(0, PANEL_ROWS, (10_000, PANEL_ROWS))
    curve = [row for (arm, step), values in curves.items()
             for row in loss_rows(values, {"arm": arm, "step": step, "tokens_seen": step * TRAIN_TARGETS_PER_STEP})]
    panel_rows = [row for arm, values in panel.items()
                  for row in loss_rows(values, {"arm": arm, "step": STEPS[-1],
                                                "tokens_seen": STEPS[-1] * TRAIN_TARGETS_PER_STEP})]
    contrasts = list(paired_rows(panel, draws))
    args.out.mkdir()
    for name, rows in (("curve", curve), ("panel", panel_rows), ("contrast", contrasts)):
        write_csv(args.out / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
