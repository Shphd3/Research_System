"""Score fixed-query K1 KV probes with paired packaged-row resampling."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


STAGES = ("01000", "03000")
PANELS = {"A": "512", "B": "608"}
SLOT_GROUPS = ("early", "late")
TREATMENTS = ("K", "Kpost", "V", "KV", "Vlock", "Vnear", "Vfar")
CONDITIONS = ("base", "replay") + tuple(
    f"{group}_{treatment}" for group in SLOT_GROUPS for treatment in TREATMENTS
)
QUERY_POSITIONS = np.arange(3, 508, 4)
TARGET_POSITIONS = QUERY_POSITIONS + 1
PAYLOADS = ("val.npy", "val_doc_ids.npy", "tok_bucket.npy", "token_remap.npy")
EXAMPLE_CONDITIONS = ("early_V", "late_V", "late_K", "early_K")
ASCII_LETTER = re.compile(r"[A-Za-z]")


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected.lower():
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")


def load_data(directory):
    metadata = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    tokenizer_path = directory / metadata["tokenizer_path"]
    verify_sha256(tokenizer_path, metadata["tokenizer_sha256"])
    for name in PAYLOADS:
        verify_sha256(directory / name, metadata["payload_sha256"][name])
    val, doc_ids, buckets, remap = (np.load(directory / name) for name in PAYLOADS)
    vocabulary = json.loads(tokenizer_path.read_text(encoding="utf-8"))["model"]["vocab"]
    pieces = {int(remap[raw_id]): token.replace("▁", " ")
              for token, raw_id in vocabulary.items() if remap[raw_id] != 0}
    return val, doc_ids, buckets, pieces


def load_probe(path, val):
    with np.load(path) as source:
        probe = dict(source)
    rows = probe["row_ids"]
    if not np.array_equal(probe["input_ids"], val[rows]):
        raise ValueError(f"{path}: input IDs disagree with val.npy at saved row IDs")
    if probe["input_ids"].shape != (len(rows), 512):
        raise ValueError(f"{path}: expected 512 input positions per row")
    if probe["base_nll"].shape != (len(rows), len(QUERY_POSITIONS)):
        raise ValueError(f"{path}: expected 127 query predictions per row")
    return probe


def previous_distances(ids, doc_ids, target_positions):
    """Return -1 for first sight within the target document's visible row prefix."""
    distances = np.full(ids.shape, -1, dtype=np.int64)
    for row, (tokens, documents) in enumerate(zip(ids, doc_ids, strict=True)):
        last_seen = {}
        for position, pair in enumerate(zip(documents, tokens, strict=True)):
            if pair in last_seen:
                distances[row, position] = position - last_seen[pair]
            last_seen[pair] = position
    return distances[:, target_positions]


def target_groups(ids, docs, buckets):
    target_buckets = buckets[ids[:, TARGET_POSITIONS]]
    distances = previous_distances(ids, docs, TARGET_POSITIONS)
    rare = target_buckets == 4
    return {
        "all": np.ones_like(rare),
        "common": target_buckets == 0,
        "rare": rare,
        "rare_first": rare & (distances == -1),
        "rare_repeat": rare & (distances > 0),
        "rare_distant": rare & (distances >= 64),
    }


def nll_contrasts(probe):
    losses = {condition: probe[f"{condition}_nll"].astype(np.float64)
              for condition in CONDITIONS if condition != "replay"}
    base = losses["base"]
    contrasts = {f"{name}-base": loss - base for name, loss in losses.items() if name != "base"}
    for treatment in TREATMENTS:
        early, late = f"early_{treatment}", f"late_{treatment}"
        contrasts[f"{late}-{early}"] = losses[late] - losses[early]
    for group in SLOT_GROUPS:
        for left, right in (("Kpost", "K"), ("Vnear", "Vfar"), ("V", "Vlock")):
            left_name, right_name = f"{group}_{left}", f"{group}_{right}"
            contrasts[f"{left_name}-{right_name}"] = losses[left_name] - losses[right_name]
        contrasts[f"{group}_KV-{group}_K-{group}_V+base"] = (
            losses[f"{group}_KV"] - losses[f"{group}_K"] - losses[f"{group}_V"] + base
        )
    return base, contrasts


def resampled_means(counts, row_targets, row_sums):
    return (counts @ row_sums) / (counts @ row_targets)[:, None]


def effect_rows(probe, groups, rng):
    base, contrasts = nll_contrasts(probe)
    for group, mask in groups.items():
        per_row = mask.sum(axis=1)
        active = per_row > 0
        n_rows = int(active.sum())
        n_targets = int(per_row.sum())
        common = {"group": group, "n_targets": n_targets, "n_rows": n_rows,
                  "base_nll": float(base[mask].mean()) if n_targets else None}
        if n_targets == 0:
            for name in contrasts:
                yield {**common, "contrast": name, "mean_delta_nll": None,
                       "ci95_low": None, "ci95_high": None}
            continue
        row_sums = np.column_stack([
            np.sum(delta, axis=1, where=mask)[active] for delta in contrasts.values()
        ])
        counts = rng.multinomial(n_rows, np.full(n_rows, 1 / n_rows), size=3000)
        draws = resampled_means(counts, per_row[active], row_sums)
        low, high = np.quantile(draws, (0.025, 0.975), axis=0)
        means = row_sums.sum(axis=0) / n_targets
        for name, mean, lower, upper in zip(contrasts, means, low, high, strict=True):
            yield {**common, "contrast": name, "mean_delta_nll": mean,
                   "ci95_low": lower, "ci95_high": upper}


def top4_intersection(left, right):
    return (left[..., :, None] == right[..., None, :]).any(axis=-1).sum(axis=-1)


def route_rows(probe, targets):
    base_hit = probe["base_top1"] == targets
    for condition in CONDITIONS:
        overlap = top4_intersection(probe["base_route_ids"], probe[f"{condition}_route_ids"])
        hit = probe[f"{condition}_top1"] == targets
        yield {
            "condition": condition,
            "n_targets": targets.size,
            "top4_set_changed_rate": (overlap != 4).mean(),
            "mean_top4_intersection_fraction": overlap.mean() / 4,
            "mean_residual_relative_l2": probe[f"{condition}_residual_relative_l2"].mean(dtype=np.float64),
            "base_hit_to_miss": np.count_nonzero(base_hit & ~hit),
            "base_miss_to_hit": np.count_nonzero(~base_hit & hit),
        }


def geometry_rows(probe):
    counts = probe["base_adjacent_pair_count"]
    n_pairs = int(counts.sum())
    k_cos = (counts @ probe["base_adjacent_k_cos"].astype(np.float64)) / n_pairs
    v_cos = (counts @ probe["base_adjacent_v_cos"].astype(np.float64)) / n_pairs
    sse = probe["base_adjacent_v_sse"].sum(axis=0, dtype=np.float64)
    energy = probe["base_adjacent_v_energy"].sum(axis=0, dtype=np.float64)
    masses = probe["base_slot_mass"].mean(axis=(0, 1), dtype=np.float64)
    for slot in range(6):
        yield {"slot": slot + 1, "n_adjacent_pairs": n_pairs, "adjacent_k_cos": k_cos[slot],
               "adjacent_v_cos": v_cos[slot], "v_sse_over_energy": sse[slot] / energy[slot],
               "mean_read_mass": masses[slot]}


def loop_rows(probe):
    cosines = probe["base_loop_residual_cos"].mean(axis=(0, 2), dtype=np.float64)
    routes = probe["base_loop_route_ids"]
    intersections = top4_intersection(routes[:, :-1], routes[:, 1:]).mean(axis=(0, 2)) / 4
    for loop, cosine in enumerate(cosines):
        yield {"loop": loop, "mean_residual_cos": cosine,
               "previous_top4_overlap_fraction": intersections[loop - 1] if loop else None}


def decode(pieces, token_id):
    return pieces.get(int(token_id), "[UNK]")


def readable(piece, min_letters):
    return (piece != "[UNK]" and piece.isascii() and piece.isprintable()
            and len(ASCII_LETTER.findall(piece)) >= min_letters)


def readable_prefix(ids, documents, query, pieces):
    target_doc = documents[query + 1]
    prefix = []
    for position in range(query, max(-1, query - 20), -1):
        if documents[position] != target_doc:
            break
        piece = decode(pieces, ids[position])
        if not readable(piece, 1):
            break
        prefix.append(piece)
    return "".join(reversed(prefix)) if len(prefix) >= 10 else None


def prediction_example(probe, condition, row, column, pieces):
    top1 = int(probe[f"{condition}_top1"][row, column])
    return {"top1_id": top1, "top1": decode(pieces, top1),
            "true_token_probability": float(np.exp(-float(probe[f"{condition}_nll"][row, column]))),
            "route_ids": probe[f"{condition}_route_ids"][row, column].tolist(),
            "route_weights": probe[f"{condition}_route_weights"][row, column].tolist()}


def prediction_examples(probe, documents, groups, pieces):
    ids = probe["input_ids"]
    targets = ids[:, TARGET_POSITIONS]
    base_hit = probe["base_top1"] == targets
    results = {}
    for condition in EXAMPLE_CONDITIONS:
        hit = probe[f"{condition}_top1"] == targets
        delta = probe[f"{condition}_nll"].astype(np.float64) - probe["base_nll"]
        locked = condition.split("_", 1)[0] + "_Vlock"
        result = {"base_hit_to_miss": [], "base_miss_to_hit": []}
        for direction, mask in (("base_hit_to_miss", base_hit & ~hit),
                                ("base_miss_to_hit", ~base_hit & hit)):
            candidates = np.argwhere(mask)
            order = np.argsort(-np.abs(delta[mask]), kind="stable")
            for row, column in candidates[order]:
                query = int(QUERY_POSITIONS[column])
                target = int(targets[row, column])
                target_piece = decode(pieces, target)
                if not readable(target_piece, 2):
                    continue
                prefix = readable_prefix(ids[row], documents[row], query, pieces)
                if prefix is None:
                    continue
                predictions = {name: prediction_example(probe, name, row, column, pieces)
                               for name in ("base", condition, locked)}
                if any(entry["top1"] == "[UNK]" for entry in predictions.values()):
                    continue
                result[direction].append({
                    "row_id": int(probe["row_ids"][row]), "query_position": query,
                    "target_position": query + 1, "prefix": prefix, "target_id": target,
                    "target": target_piece, "delta_nll": float(delta[row, column]),
                    "groups": [name for name, selected in groups.items() if selected[row, column]],
                    "predictions": predictions,
                    "base_l9_slot_mass": probe["base_slot_mass"][row, column].tolist(),
                    "base_loop_residual_cos": probe["base_loop_residual_cos"][row, :, column].tolist(),
                    "base_loop_route_ids": probe["base_loop_route_ids"][row, :, column].tolist(),
                    "base_loop_route_weights": probe["base_loop_route_weights"][row, :, column].tolist(),
                })
                if len(result[direction]) == 8:
                    break
        results[condition] = result
    return results


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    val, all_documents, buckets, pieces = load_data(args.data)
    probes = {stage: {panel: load_probe(args.root / f"k1_{stage}_{suffix}.npz", val)
                      for panel, suffix in PANELS.items()} for stage in STAGES}
    first, second = STAGES
    for panel in PANELS:
        if not np.array_equal(probes[first][panel]["row_ids"], probes[second][panel]["row_ids"]):
            raise ValueError(f"Panel {panel} has different ordered row IDs across stages")
    documents = {panel: all_documents[probes[first][panel]["row_ids"]] for panel in PANELS}
    if np.intersect1d(documents["A"], documents["B"]).size:
        raise ValueError("Panels A and B share validation document IDs")
    documents["AB"] = np.concatenate((documents["A"], documents["B"]), axis=0)

    rng = np.random.default_rng(1218)
    tables = {name: [] for name in ("effects", "routes", "geometry", "loops")}
    examples = None
    for stage, panels in probes.items():
        panels["AB"] = {key: np.concatenate((values, panels["B"][key]), axis=0)
                        for key, values in panels["A"].items()}
        for panel, probe in panels.items():
            ids = probe["input_ids"]
            docs = documents[panel]
            groups = target_groups(ids, docs, buckets)
            prefix = {"stage": stage, "panel": panel}
            tables["effects"].extend({**prefix, **row} for row in effect_rows(probe, groups, rng))
            tables["routes"].extend({**prefix, **row} for row in route_rows(probe, ids[:, TARGET_POSITIONS]))
            tables["geometry"].extend({**prefix, **row} for row in geometry_rows(probe))
            tables["loops"].extend({**prefix, **row} for row in loop_rows(probe))
            if stage == "03000" and panel == "AB":
                examples = {**prefix, "conditions": prediction_examples(probe, docs, groups, pieces)}

    args.out.mkdir()
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)
    with (args.out / "examples.json").open("x", encoding="utf-8") as stream:
        json.dump(examples, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
