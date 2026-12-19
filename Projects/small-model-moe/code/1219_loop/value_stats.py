"""Summarize equal-byte V interventions from three matched author panels.

Rounds and individual heads are one-based in CSV. Head all uses the joint
intervention for outcomes and the within-document head mean for diagnostics.
Bootstrap intervals condition on the three supplied seeds and resample documents.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


SEEDS = (1213, 1214, 1215)
ARMS = ("A", "B", "C")
DOCS, ROUNDS, HEADS, QUERIES = 512, 6, 8, 16
CODE_BYTES = 16_896
ENERGY_NAMES = ("E", "E0", "E1B", "E1C", "E2B", "E2C")
INTERVAL_METRICS = ("G", "L", "A_minus_full", "B_minus_full", "C_minus_full")
SHAPES = {
    "nll": (DOCS, ROUNDS, HEADS + 1, 3, 2, QUERIES),
    "kl": (DOCS, ROUNDS, HEADS + 1, 3, 2, QUERIES),
    "full": (DOCS, 2, QUERIES),
    "energy": (DOCS, ROUNDS, HEADS, 2, 6),
    "read_mse": (DOCS, ROUNDS, HEADS, 3),
    "v_mse": (DOCS, ROUNDS, HEADS, 3),
    "mu": (ROUNDS, HEADS, 64), "U": (ROUNDS, HEADS, 64, 64),
    "spectrum": (ROUNDS, HEADS, 64),
    "replay_max_abs_logit_error": (DOCS,), "replay_mean_abs_logit_error": (DOCS,),
}


def load_inputs(root):
    records = []
    for seed in SEEDS:
        path = root / f"value_{seed}.npz"
        with np.load(path) as source:
            if source["seed"].item() != seed or source["code_bytes"].item() != CODE_BYTES:
                raise ValueError(f"{path}: unexpected seed or code size")
            np.testing.assert_array_equal(source["arms"], ARMS, err_msg=str(path))
            np.testing.assert_array_equal(source["energy_metrics"], ENERGY_NAMES, err_msg=str(path))
            np.testing.assert_array_equal(source["energy_sets"], ("raw_v", "centered_pc34_to64"), err_msg=str(path))
            docs, tokens = source["doc_ids"], source["tokens"]
            if docs.shape != (DOCS,) or np.unique(docs).size != DOCS or tokens.shape != (DOCS, 2, 273):
                raise ValueError(f"{path}: unexpected document IDs or token panel shape")
            if records:
                np.testing.assert_array_equal(docs, first_docs, err_msg=f"Document order in {path}")
                np.testing.assert_array_equal(tokens, first_tokens, err_msg=f"Token panel in {path}")
            else:
                first_docs, first_tokens = docs, tokens
            values = {}
            for key, shape in SHAPES.items():
                array = source[key]
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"{path}: invalid {key}, expected finite values with shape {shape}")
                if key in ("nll", "kl", "full", "energy", "read_mse", "v_mse"):
                    values[key] = array
            records.append(values)
    return {key: np.stack([record[key] for record in records]).astype(np.float64) for key in records[0]}


def add_head_mean(values):
    return np.concatenate((values, values.mean(axis=-1, keepdims=True)), axis=-1)


def document_metrics(data):
    raw, tail = (data["energy"][..., index, :] for index in range(2))
    total = raw[..., 0]
    if not np.all(total > 0):
        raise ValueError("Raw V energy must be positive for normalization")
    geometry = {name: raw[..., i] for i, name in enumerate(ENERGY_NAMES)}
    geometry.update({f"{name}_over_E": raw[..., i] / total for i, name in enumerate(ENERGY_NAMES)})
    geometry["X"] = (raw[..., 2] - raw[..., 3]) / total
    geometry["Xt"] = (tail[..., 2] - tail[..., 3]) / total
    diagnostics = {f"{metric}_{arm}": data[metric][..., i]
                   for metric in ("v_mse", "read_mse") for i, arm in enumerate(ARMS)}
    losses = data["nll"].mean(axis=(-2, -1))
    kl = data["kl"].mean(axis=(-2, -1))
    full = data["full"].mean(axis=(-2, -1))[..., None, None]
    outcomes = {"full_nll": np.broadcast_to(full, losses.shape[:-1]),
                "G": losses[..., 0] - losses[..., 1], "L": losses[..., 2] - losses[..., 1]}
    for i, arm in enumerate(ARMS):
        outcomes[f"{arm}_nll"] = losses[..., i]
        outcomes[f"{arm}_minus_full"] = losses[..., i] - full
        outcomes[f"{arm}_kl"] = kl[..., i]
    return geometry, diagnostics, outcomes


def bootstrap_counts():
    draws = np.random.default_rng(1219).integers(0, DOCS, (10_000, DOCS))
    return np.stack([np.bincount(draw, minlength=DOCS) for draw in draws])


def bootstrap_means(values, counts):
    flat = values.reshape(values.shape[0], -1)
    draws = (counts @ flat) / counts.sum(axis=1, keepdims=True)
    return draws.reshape((len(counts), *values.shape[1:]))


def pointwise(values, counts):
    return np.quantile(bootstrap_means(values, counts), (0.025, 0.975), axis=0)


def simultaneous(values, counts):
    """Use a fixed bootstrap SD for each member of one max-statistic family."""
    flat = values.reshape(values.shape[0], -1)
    observed = flat.mean(axis=0)
    active = np.ptp(flat, axis=0) > 0
    widths = np.zeros_like(observed)
    if np.any(active):
        centered = bootstrap_means(flat[:, active] - observed[active], counts)
        sd = centered.std(axis=0, ddof=1)
        if np.any(sd == 0):
            raise ValueError("Nonconstant head contrast has zero bootstrap standard deviation")
        maximum = np.abs(centered / sd).max(axis=1)
        widths[active] = np.quantile(maximum, 0.95) * sd
    return np.stack((observed - widths, observed + widths)).reshape((2, *values.shape[1:]))


def seed_series(values):
    return (*values, values.mean(axis=0))


def heads_rows(geometry, diagnostics, outcomes, counts):
    metrics = {name: add_head_mean(values) for name, values in {**geometry, **diagnostics}.items()}
    metrics.update(outcomes)
    means = {name: seed_series(values.mean(axis=1)) for name, values in metrics.items()}
    joint = {name: pointwise(outcomes[name].mean(axis=0)[..., HEADS], counts) for name in INTERVAL_METRICS}
    single = {name: simultaneous(outcomes[name].mean(axis=0)[..., :HEADS], counts) for name in ("G", "L")}
    for s, seed in enumerate((*SEEDS, "pooled")):
        for loop in range(ROUNDS):
            for head in range(HEADS + 1):
                row = {"seed": seed, "round": loop + 1, "head": "all" if head == HEADS else head + 1,
                       "n_docs": DOCS, "targets_per_doc": 2 * QUERIES,
                       **{name: float(values[s][loop, head]) for name, values in means.items()}}
                row["ci_kind"] = ("pointwise" if head == HEADS else "simultaneous_48") if seed == "pooled" else ""
                for name in INTERVAL_METRICS:
                    low, high = None, None
                    if seed == "pooled" and head == HEADS:
                        low, high = map(float, joint[name][:, loop])
                    elif seed == "pooled" and name in single:
                        low, high = map(float, single[name][:, loop, head])
                    row[f"{name}_ci95_low"], row[f"{name}_ci95_high"] = low, high
                yield row


def h1_rows(geometry, counts):
    for name, values in geometry.items():
        change = (values[:, :, 5] - values[:, :, 1]).mean(axis=-1)
        low, high = map(float, pointwise(change.mean(axis=0), counts))
        for seed, mean in zip((*SEEDS, "pooled"), seed_series(change.mean(axis=1)), strict=True):
            yield {"seed": seed, "contrast": "round6-round2", "metric": name, "n_docs": DOCS,
                   "mean": float(mean), "ci95_low": low if seed == "pooled" else None,
                   "ci95_high": high if seed == "pooled" else None}


def tasks_rows(data):
    for task_index, task in enumerate(("continuation", "summary")):
        for window, positions in (("first", slice(0, 1)), ("later", slice(1, QUERIES)),
                                  ("all", slice(0, QUERIES))):
            losses = data["nll"][:, :, :, HEADS, :, task_index, positions].mean(axis=(1, -1))
            kl = data["kl"][:, :, :, HEADS, :, task_index, positions].mean(axis=(1, -1))
            full = data["full"][:, :, task_index, positions].mean(axis=(1, -1))
            for seed, loss, divergence, baseline in zip((*SEEDS, "pooled"), seed_series(losses),
                                                       seed_series(kl), seed_series(full), strict=True):
                for loop in range(ROUNDS):
                    yield {"seed": seed, "round": loop + 1, "task": task, "window": window,
                           "n_docs": DOCS, "targets_per_doc": positions.stop - positions.start,
                           "full_nll": float(baseline), "G": float(loss[loop, 0] - loss[loop, 1]),
                           "L": float(loss[loop, 2] - loss[loop, 1]),
                           **{f"{arm}_nll": float(loss[loop, i]) for i, arm in enumerate(ARMS)},
                           **{f"{arm}_kl": float(divergence[loop, i]) for i, arm in enumerate(ARMS)}}


def head_center(panel, mode):
    if mode == "change":
        panel = panel[:, 5] - panel[:, 1]
    return panel - panel.mean(axis=-1, keepdims=True)


def pearson(left, right):
    x, y = left.ravel(), right.ravel()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def correlation_rows(geometry, diagnostics, outcomes):
    first, last = slice(0, DOCS // 2), slice(DOCS // 2, DOCS)
    for target, arm in (("G", "A"), ("L", "C")):
        predictors = {name: geometry[name] for name in ("X", "Xt")}
        for metric in ("read_mse", "v_mse"):
            predictors[f"{metric}_advantage"] = diagnostics[f"{metric}_{arm}"] - diagnostics[f"{metric}_B"]
        outcome = outcomes[target][..., :HEADS]
        for direction, source, destination in (("first_to_last", first, last), ("last_to_first", last, first)):
            for mode in ("within", "change"):
                y = head_center(outcome[:, destination].mean(axis=1), mode)
                for name, values in predictors.items():
                    x = head_center(values[:, source].mean(axis=1), mode)
                    for seed, a, b in zip((*SEEDS, "pooled"), (*x, x), (*y, y), strict=True):
                        yield {"seed": seed, "mode": mode, "direction": direction,
                               "predictor": name, "outcome": target, "n_predictor_docs": DOCS // 2,
                               "n_outcome_docs": DOCS // 2, "n_points": a.size, "pearson": pearson(a, b)}


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load_inputs(args.root)
    geometry, diagnostics, outcomes = document_metrics(data)
    counts = bootstrap_counts()
    tables = {"heads": heads_rows(geometry, diagnostics, outcomes, counts), "h1": h1_rows(geometry, counts),
              "tasks": tasks_rows(data), "corr": correlation_rows(geometry, diagnostics, outcomes)}
    args.out.mkdir()
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
