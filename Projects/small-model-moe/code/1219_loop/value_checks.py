"""Check split-half head stability and the round-4 joint intervention."""

import argparse
from pathlib import Path

import numpy as np

from value_stats import (
    DOCS, HEADS, QUERIES, SEEDS, bootstrap_counts, document_metrics, head_center,
    load_inputs, pearson, pointwise, seed_series, write_csv,
)


ROUND = 4


def stability_rows(geometry, diagnostics, outcomes):
    first, second = slice(0, DOCS // 2), slice(DOCS // 2, DOCS)
    ka = (outcomes["A_kl"] - outcomes["B_kl"])[..., :HEADS]
    kc = (outcomes["C_kl"] - outcomes["B_kl"])[..., :HEADS]
    variables = {"X": geometry["X"], "Xt": geometry["Xt"],
                 "G": outcomes["G"][..., :HEADS], "L": outcomes["L"][..., :HEADS],
                 "KA": ka, "KC": kc}

    def rows(kind, direction, predictor, outcome, x, y, source, destination):
        for mode in ("within", "change"):
            left = head_center(x[:, source].mean(axis=1), mode)
            right = head_center(y[:, destination].mean(axis=1), mode)
            for seed, a, b in zip((*SEEDS, "pooled"), (*left, left), (*right, right), strict=True):
                yield {"kind": kind, "direction": direction, "mode": mode, "seed": seed,
                       "predictor": predictor, "outcome": outcome, "n_source_docs": DOCS // 2,
                       "n_destination_docs": DOCS // 2, "n_points": a.size, "pearson": pearson(a, b)}

    for name, values in variables.items():
        yield from rows("stability", "first_vs_second", name, name, values, values, first, second)
    for target, arm in (("KA", "A"), ("KC", "C")):
        predictors = {name: geometry[name] for name in ("X", "Xt")}
        for metric in ("read_mse", "v_mse"):
            predictors[f"{metric}_advantage"] = diagnostics[f"{metric}_{arm}"] - diagnostics[f"{metric}_B"]
        for direction, source, destination in (("first_to_second", first, second),
                                               ("second_to_first", second, first)):
            for name, values in predictors.items():
                yield from rows("cross_half", direction, name, target, values, variables[target], source, destination)


def boundary_rows(data, counts):
    # The final head index is the actual joint intervention.
    loss = data["nll"][:, :, ROUND - 1, HEADS]
    kl = data["kl"][:, :, ROUND - 1, HEADS]
    g, l = loss[:, :, 0] - loss[:, :, 1], loss[:, :, 2] - loss[:, :, 1]
    ka, kc = kl[:, :, 0] - kl[:, :, 1], kl[:, :, 2] - kl[:, :, 1]
    metrics = {"G": g, "L": l, "KA": ka, "KC": kc, "G_minus_KA": g - ka, "L_minus_KC": l - kc}
    for task, selected, n_tasks in (("continuation", slice(0, 1), 1), ("summary", slice(1, 2), 1),
                                    ("all", slice(None), 2)):
        for metric, values in metrics.items():
            positions = values[:, :, selected].mean(axis=2)
            first = positions[..., 0]
            later = positions[..., 1:].mean(axis=-1)
            windows = (("first", first, n_tasks, 0), ("later", later, 0, n_tasks * (QUERIES - 1)),
                       ("all", positions.mean(axis=-1), n_tasks, n_tasks * (QUERIES - 1)),
                       ("later_minus_first", later - first, n_tasks, n_tasks * (QUERIES - 1)))
            grouped = np.stack([values for _, values, _, _ in windows], axis=-1)
            low, high = pointwise(grouped.mean(axis=0), counts)
            means = seed_series(grouped.mean(axis=1))
            for s, seed in enumerate((*SEEDS, "pooled")):
                for i, (window, _, first_count, later_count) in enumerate(windows):
                    yield {"seed": seed, "round": ROUND, "head": "all", "task": task,
                           "window": window, "metric": metric, "n_docs": positions.shape[1],
                           "n_tasks": n_tasks, "first_targets_per_doc": first_count,
                           "later_targets_per_doc": later_count, "mean": float(means[s][i]),
                           "ci95_low": float(low[i]) if seed == "pooled" else None,
                           "ci95_high": float(high[i]) if seed == "pooled" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stability_path, boundary_path = (args.out / name for name in ("stability.csv", "boundary.csv"))
    for path in (stability_path, boundary_path):
        if path.exists():
            raise FileExistsError(path)
    data = load_inputs(args.root)
    geometry, diagnostics, outcomes = document_metrics(data)
    write_csv(stability_path, stability_rows(geometry, diagnostics, outcomes))
    write_csv(boundary_path, boundary_rows(data, bootstrap_counts()))


if __name__ == "__main__":
    main()
