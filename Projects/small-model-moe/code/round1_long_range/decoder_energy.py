"""Summarize held-out SAE decoder energy using the panel's family bootstrap."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np


def grouped_ratio(numerator, denominator, families, rng, replicates):
    sums = defaultdict(lambda: np.zeros(2, dtype=np.float64))
    for u, v, family in zip(numerator, denominator, families):
        sums[family] += (u, v)
    data = np.array(list(sums.values()))
    count = len(data)
    if count == 0 or data[:, 1].sum() <= 0:
        return {"value": "", "lower95": "", "upper95": "", "families": count}
    value = data[:, 0].sum() / data[:, 1].sum()
    if count < 2:
        return {"value": value, "lower95": "", "upper95": "", "families": count}
    draws = data[rng.integers(count, size=(replicates, count))].sum(axis=1)
    low, high = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
    return {"value": value, "lower95": low, "upper95": high, "families": count}


def summarize(run, panel, bootstrap):
    labels = {d["id"]: d["family"] for d in panel}
    split = np.array([d["split"] == "holdout" for d in panel for _ in d["steps"]])
    step_family = np.array([d["family"] for d in panel for _ in d["steps"]])
    model, dataset = run.name, panel[0]["dataset"]
    rng = np.random.default_rng(1130)

    def result(layer, rank, name, numerator, denominator, families):
        return {"dataset": dataset, "model": model, "layer": layer, "rank": rank,
                "metric": name, "observations": len(numerator),
                **grouped_ratio(numerator, denominator, families, rng, bootstrap)}

    for path in sorted(run.glob("L[0-9][0-9].npz")):
        layer = int(path.stem[1:])
        with np.load(path) as state:
            if "sae_error_energy" not in state:
                continue
            denominator = state["sae_energy"][split]
            yield result(layer, "", "reconstruction_error_over_raw", state["sae_error_energy"][split],
                         denominator, step_family[split])
    for path in sorted(run.glob("*_decode_components.npz")):
        layer = int(re.search(r"_L(\d+)_decode", path.name)[1])
        with np.load(path, allow_pickle=False) as state:
            holdout = state["holdout"]
            docs = state["documents"]
            full_power = state["full_power"]
            common_power = state["common_power"]
        families = np.array([labels[doc] for doc in docs])
        full = full_power[holdout, 1]
        yield result(layer, "", "decoder_cross_energy_over_decode", full_power[holdout, 3], full, families[holdout])
        for rank in (1, 4, 16, 64):
            rows = common_power[common_power[:, 1] == rank]
            index = rows[:, 0].astype(np.int64)
            selected = holdout[index]
            index = index[selected]
            common, diagonal = rows[selected, 2:].T
            total = full_power[index, 1]
            common_cross = common - diagonal
            remaining_cross = full_power[index, 3] - common_cross
            for name, numerator in (
                ("common_energy_over_decode", common),
                ("remaining_energy_over_decode", total - common),
                ("common_cross_energy_over_decode", common_cross),
                ("remaining_cross_energy_over_decode", remaining_cross),
            ):
                yield result(layer, rank, name, numerator, total, families[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    panel = [json.loads(line) for line in args.panel.read_text().splitlines() if line]
    rows = list(summarize(args.run, panel, args.bootstrap))
    if not rows:
        raise ValueError(f"No dictionary energy evidence found under {args.run}")
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
