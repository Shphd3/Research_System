"""Score frozen K1 A0 gate interventions with adjacent row-pair resampling."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from score import (
    PANELS, STAGES, decode, load_data, previous_distances, readable,
    resampled_means, top4_intersection, write_csv,
)


N_ROWS = 192
N_CAL_ROWS = 32
N_POSITIONS = 512
N_HEADS = 8
N_SOURCES = 7
ROUTE_LOOPS = (6, 7, 8, 9)
ARMS = ("static", "token", "swap", "latest", "uniform")
CONDITIONS = ("base", "replay", *ARMS)
CONTRASTS = tuple((name, "base") for name in ARMS) + (("token", "static"),)
PANEL_SLICES = {"A": slice(0, 96), "B": slice(96, 192), "AB": slice(None)}


def check_inputs(probe, val, path):
    rows = probe["row_ids"]
    if not np.array_equal(probe["input_ids"], val[rows]):
        raise ValueError(f"{path}: saved input IDs disagree with val.npy")


def load_gate(path, val):
    with np.load(path) as source:
        probe = dict(source)
    prediction_shape = (N_ROWS, N_POSITIONS - 1)
    shapes = {
        "row_ids": (N_ROWS,),
        "cal_row_ids": (N_CAL_ROWS,),
        "input_ids": (N_ROWS, N_POSITIONS),
        "base_probs": (N_ROWS, N_POSITIONS, N_HEADS, N_SOURCES),
        "static_probs": (N_HEADS, N_SOURCES),
    }
    for condition in CONDITIONS:
        shapes[f"{condition}_nll"] = prediction_shape
        shapes[f"{condition}_top1"] = prediction_shape
        shapes[f"{condition}_route_ids"] = (N_ROWS, len(ROUTE_LOOPS), N_POSITIONS - 1, 4)
        shapes[f"{condition}_tv"] = (N_ROWS, N_POSITIONS, N_HEADS)
    for name, expected in shapes.items():
        if probe[name].shape != expected:
            raise ValueError(f"{path}: {name} shape {probe[name].shape}, expected {expected}")
    check_inputs(probe, val, path)
    counts = np.bincount(val[probe["cal_row_ids"]].ravel(), minlength=probe["token_counts"].size)
    if not np.array_equal(probe["token_counts"], counts):
        raise ValueError(f"{path}: token_counts disagree with the calibration input IDs")
    return probe


def check_panel_documents(root, val, all_documents, probes):
    first, second = (probes[stage] for stage in STAGES)
    for key in ("row_ids", "cal_row_ids"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f"Gate stages have different ordered {key}")
    docs = all_documents[first["row_ids"]]
    document_groups = {"calibration": all_documents[first["cal_row_ids"]],
                       "gate A": docs[PANEL_SLICES["A"]], "gate B": docs[PANEL_SLICES["B"]]}
    for panel, suffix in PANELS.items():
        path = root / f"k1_03000_{suffix}.npz"
        with np.load(path) as probe:
            check_inputs(probe, val, path)
            document_groups[f"P1 {panel}"] = all_documents[probe["row_ids"]]
    unique_docs = {name: np.unique(values) for name, values in document_groups.items()}
    for (left, left_ids), (right, right_ids) in combinations(unique_docs.items(), 2):
        if np.intersect1d(left_ids, right_ids, assume_unique=True).size:
            raise ValueError(f"{left} and {right} share validation document IDs")
    return docs


def target_groups(ids, documents, buckets, token_counts):
    target_buckets = buckets[ids[:, 1:]]
    current_counts = token_counts[ids[:, :-1]]
    distances = previous_distances(ids, documents, np.arange(1, ids.shape[1]))
    rare = target_buckets == 4
    return {
        "all": np.ones_like(rare),
        "common": target_buckets == 0,
        "rare": rare,
        "rare_first": rare & (distances == -1),
        "rare_repeat": rare & (distances > 0),
        "rare_distant": rare & (distances >= 64),
        "cal32": current_counts >= 32,
        "seen": current_counts > 0,
        "unseen": current_counts == 0,
    }


def pair_totals(mask, contrasts):
    targets = mask.sum(axis=1).reshape(-1, 2).sum(axis=1)
    sums = np.column_stack([
        np.sum(delta, axis=1, where=mask).reshape(-1, 2).sum(axis=1)
        for delta in contrasts
    ])
    active = targets > 0
    return targets[active], sums[active]


def effect_rows(probe, groups, rng):
    losses = {name: probe[f"{name}_nll"].astype(np.float64) for name in ("base", *ARMS)}
    contrasts = {f"{left}-{right}": losses[left] - losses[right] for left, right in CONTRASTS}
    for group, mask in groups.items():
        pair_targets, pair_sums = pair_totals(mask, contrasts.values())
        n_pairs = len(pair_targets)
        n_targets = int(pair_targets.sum())
        common = {"group": group, "n_targets": n_targets, "n_pairs": n_pairs,
                  "base_nll": float(losses["base"][mask].mean()) if n_targets else None}
        if not n_pairs:
            for name in contrasts:
                yield {**common, "contrast": name, "mean_delta_nll": None,
                       "ci95_low": None, "ci95_high": None}
            continue
        counts = rng.multinomial(n_pairs, np.full(n_pairs, 1 / n_pairs), size=3000)
        draws = resampled_means(counts, pair_targets, pair_sums)
        lows, highs = np.quantile(draws, (0.025, 0.975), axis=0)
        means = pair_sums.sum(axis=0) / n_targets
        for name, mean, low, high in zip(contrasts, means, lows, highs, strict=True):
            yield {**common, "contrast": name, "mean_delta_nll": mean,
                   "ci95_low": low, "ci95_high": high}


def route_rows(probe):
    targets = probe["input_ids"][:, 1:]
    base_hit = probe["base_top1"] == targets
    for condition in CONDITIONS:
        hit = probe[f"{condition}_top1"] == targets
        overlap = top4_intersection(probe["base_route_ids"], probe[f"{condition}_route_ids"])
        changed = (overlap != 4).mean(axis=(0, 2))
        tv = probe[f"{condition}_tv"]
        yield {
            "condition": condition, "n_targets": targets.size,
            "base_hit_to_miss": np.count_nonzero(base_hit & ~hit),
            "base_miss_to_hit": np.count_nonzero(~base_hit & hit),
            **{f"l{loop}_top4_set_changed_rate": rate
               for loop, rate in zip(ROUTE_LOOPS, changed, strict=True)},
            "n_gate_head_positions": tv.size, "mean_l6_gate_tv": tv.mean(dtype=np.float64),
        }


def source_rows(probe, static_probs):
    means = probe["base_probs"].mean(axis=(0, 1), dtype=np.float64)
    for head, source in np.ndindex(means.shape):
        yield {"head": head, "source": source, "mean_base_weight": means[head, source],
               "calibration_static_weight": static_probs[head, source]}


def example_prefix(ids, documents, query, pieces):
    target_doc = documents[query + 1]
    prefix = []
    for pos in range(query, max(-1, query - 20), -1):
        if documents[pos] != target_doc:
            break
        piece = decode(pieces, ids[pos])
        if not readable(piece, 0):
            break
        prefix.append(piece)
    return "".join(reversed(prefix)) if len(prefix) >= 8 else None


def static_examples(probe, documents, pieces):
    ids = probe["input_ids"]
    targets = ids[:, 1:]
    base_hit = probe["base_top1"] == targets
    static_hit = probe["static_top1"] == targets
    delta = probe["static_nll"].astype(np.float64) - probe["base_nll"]
    results = {}
    for direction, mask in (("base_hit_to_miss", base_hit & ~static_hit),
                            ("base_miss_to_hit", ~base_hit & static_hit)):
        chosen = []
        candidates = np.argwhere(mask)
        order = np.argsort(-np.abs(delta[mask]), kind="stable")
        for row, query in candidates[order]:
            target = decode(pieces, targets[row, query])
            guesses = {name: decode(pieces, probe[f"{name}_top1"][row, query])
                       for name in ("base", "static", "token")}
            if not (readable(target, 2) and readable(guesses["base"], 1)
                    and readable(guesses["static"], 1)):
                continue
            prefix = example_prefix(ids[row], documents[row], int(query), pieces)
            if prefix is None:
                continue
            chosen.append({
                "row_id": int(probe["row_ids"][row]), "query_position": int(query),
                "prefix": prefix, "target": target, "delta_nll": float(delta[row, query]),
                "base_l6_head_mean_source_probs": probe["base_probs"][row, query].mean(axis=0).tolist(),
                "predictions": {
                    name: {
                        "top1": text,
                        "true_token_probability": float(np.exp(-float(probe[f"{name}_nll"][row, query]))),
                        "route_ids": probe[f"{name}_route_ids"][row, :, query].tolist(),
                    } for name, text in guesses.items()
                },
            })
            if len(chosen) == 6:
                break
        results[direction] = chosen
    return {"stage": "03000", "panel": "AB", "contrast": "static-base",
            "route_loops": ROUTE_LOOPS, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    val, all_documents, buckets, pieces = load_data(args.data)
    probes = {stage: load_gate(args.root / f"gate_{stage}.npz", val) for stage in STAGES}
    documents = check_panel_documents(args.root, val, all_documents, probes)
    rng = np.random.default_rng(1218)
    tables = {name: [] for name in ("effects", "routes", "sources")}
    for stage, probe in probes.items():
        token_counts = probe["token_counts"]
        static_probs = probe["static_probs"]
        for panel, selection in PANEL_SLICES.items():
            panel_probe = {key: values[selection] for key, values in probe.items()
                           if key not in ("cal_row_ids", "token_counts", "static_probs")}
            groups = target_groups(panel_probe["input_ids"], documents[selection], buckets, token_counts)
            prefix = {"stage": stage, "panel": panel}
            tables["effects"].extend({**prefix, **row} for row in effect_rows(panel_probe, groups, rng))
            tables["routes"].extend({**prefix, **row} for row in route_rows(panel_probe))
            tables["sources"].extend({**prefix, **row} for row in source_rows(panel_probe, static_probs))
    examples = static_examples(probes["03000"], documents, pieces)

    args.out.mkdir()
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)
    with (args.out / "examples.json").open("x", encoding="utf-8") as stream:
        json.dump(examples, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
