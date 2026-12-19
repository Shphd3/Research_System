"""Recompute training and frozen diagnostics from the recorded execution panels.

Document-table CSVs report seed-specific means and a three-seed mean with a
paired percentile interval. Bank summaries average donors within recipient
before averaging recipients. Frequency means use the observed target counts.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np


SEEDS = (1213, 1214, 1215)
ARMS = ("loop", "stack", "v6", "latest", "full")
FAMILIES = ("hrj", "loop", "stack")
N_DOCS, N_QUERIES = 256, 16
BATCH, TARGETS_PER_ROW, STEPS = 32, 511, 1024
EVAL_STEPS = list(range(0, STEPS + 1, 256))
ARCHIVE_METHODS = ("full", "protect_down", "protect_up", "protect_flat", "protect_mid",
                   *(f"one{i}" for i in range(1, 7)))
OFFSETS = (0, 1, 4)
POLICIES = ("protect_down", "protect_up")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select_axis(labels, name):
    return labels.tolist().index(name)


def load_npz(path):
    with np.load(path) as archive:
        return dict(archive)


def load_seeds(paths, keys):
    results = [load_npz(path) for path in paths]
    for key in keys:
        for archive, seed in zip(results[1:], SEEDS[1:], strict=True):
            np.testing.assert_array_equal(archive[key], results[0][key], err_msg=f"{key}, seed {seed}")
    require(results[0]["doc_ids"].shape == (N_DOCS,)
            and np.unique(results[0]["doc_ids"]).size == N_DOCS, "Expected 256 unique document IDs")
    return results


def stack_field(seeds, field):
    values = np.stack([row[field] for row in seeds]).astype(np.float64)
    require(np.isfinite(values).all(), f"Non-finite {field}")
    return values


def bootstrap_counts(documents, draws=10_000, seed=1219):
    indices = np.random.default_rng(seed).integers(0, documents, (draws, documents))
    return np.stack([np.bincount(draw, minlength=documents) for draw in indices])


def document_rows(entries, counts):
    """Each entry has labels and one value per seed and document."""
    rows = []
    for start in range(0, len(entries), 64):
        block = entries[start:start + 64]
        values = np.stack([values for _, values in block])
        require(values.shape[1:] == (len(SEEDS), counts.shape[1]), "Expected one value per seed and document")
        per_document = values.mean(axis=1)
        draws = (counts @ per_document.T) / counts.sum(axis=1, keepdims=True)
        low, high = np.quantile(draws, (0.025, 0.975), axis=0)
        for i, (labels, _) in enumerate(block):
            common = {**labels, "n_docs": counts.shape[1]}
            for seed, seed_mean in zip(SEEDS, values[i].mean(axis=1), strict=True):
                rows.append({**common, "seed": seed, "mean": float(seed_mean), "ci95_low": None, "ci95_high": None})
            rows.append({**common, "seed": "all", "mean": float(per_document[i].mean()),
                         "ci95_low": float(low[i]), "ci95_high": float(high[i])})
    return rows


def train_table(root):
    rows, configs, initials = [], {}, {}
    per_step = BATCH * TARGETS_PER_ROW
    for arm in ARMS:
        for seed in SEEDS:
            directory = root / "train" / f"{arm}_{seed}"
            info = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            cfg = info["config"]
            expected = {"arm": arm, "seed": seed, "steps": STEPS, "batch": BATCH,
                        "targets_per_row": TARGETS_PER_ROW, "eval_every": 256, "eval_rows": 256}
            require(all(cfg[key] == value for key, value in expected.items()), f"Unexpected config in {directory}")
            configs[arm, seed] = cfg
            initials[arm, seed] = info["initial"]["model_sha256"]
            with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
                events = [json.loads(line) for line in stream]
            train = [event for event in events if event["event"] == "train"]
            valid = [event for event in events if event["event"] == "eval"]
            require(len(train) + len(valid) == len(events), f"Unexpected event in {directory}")
            require([event["step"] for event in train] == list(range(1, STEPS + 1)), f"Training steps in {directory}")
            require([event["step"] for event in valid] == EVAL_STEPS, f"Evaluation steps in {directory}")
            for event in train:
                require(event["effective_tokens"] == per_step and event["tokens_seen"] == event["step"] * per_step,
                        f"Training token count in {directory} at {event['step']}")
                require(math.isfinite(event["loss"]), f"Non-finite training loss in {directory}")
            for event in valid:
                require(event["eval_targets"] == 130816 and event["tokens_seen"] == event["step"] * per_step,
                        f"Evaluation token count in {directory} at {event['step']}")
                require(math.isfinite(event["loss"]), f"Non-finite evaluation loss in {directory}")
                rows.append({"arm": arm, "seed": seed, "step": event["step"], "tokens_seen": event["tokens_seen"],
                             "eval_targets": event["eval_targets"], "nll": event["loss"]})
    for seed in SEEDS:
        v6_arms = ("v6", "latest", "full")
        require(len({initials[arm, seed] for arm in v6_arms}) == 1, f"V6 initial hashes differ at seed {seed}")
        v6_configs = [{key: value for key, value in configs[arm, seed].items() if key != "arm"} for arm in v6_arms]
        require(all(cfg == v6_configs[0] for cfg in v6_configs[1:]), f"V6 configurations differ at seed {seed}")
    require(all(cfg["data_sha256"] == configs["v6", SEEDS[0]]["data_sha256"] for cfg in configs.values()),
            "Training or validation data hashes differ across runs")
    return rows


def audit_archive(root, replays):
    rows = []
    for seed, replay in zip(SEEDS, replays, strict=True):
        saved = load_npz(root / "hrj" / f"tune_loop_{seed}.npz")
        np.testing.assert_array_equal(saved["ids"], replay["doc_ids"], err_msg=f"Author IDs at seed {seed}")
        np.testing.assert_array_equal(saved["tokens"], replay["tokens"], err_msg=f"Author tokens at seed {seed}")
        old = [select_axis(saved["methods"], name) for name in ARCHIVE_METHODS]
        new = [select_axis(replay["methods"], name) for name in ARCHIVE_METHODS]
        archived_nll = saved["s"][..., 1]
        reproduced_nll = replay["s"][..., select_axis(replay["metric_names"], "nll")]
        archived = archived_nll[:, :, old, :].astype(np.float64)
        reproduced = reproduced_nll[:, :, new, :].astype(np.float64)
        require(archived.shape == reproduced.shape == (N_DOCS, 2, len(ARCHIVE_METHODS), N_QUERIES),
                f"Author archive score shape at seed {seed}")
        diff = reproduced - archived
        require(np.isfinite(diff).all(), f"Non-finite author archive difference at seed {seed}")
        rows.append({"seed": seed, "n_methods": len(ARCHIVE_METHODS),
                     "max_abs_method_mean_nll_difference": float(np.abs(diff.mean(axis=(0, 1, 3))).max()),
                     "max_abs_target_nll_difference": float(np.abs(diff).max())})
    return rows


def task_slices(tasks):
    yield "all", slice(None)
    if len(tasks) > 1:
        for index, task in enumerate(tasks):
            yield str(task), slice(index, index + 1)


def target_slices():
    yield "first", "", slice(0, 1)
    yield "later", "", slice(1, None)
    yield "all", "", slice(None)
    for i in range(N_QUERIES):
        yield "position", i + 1, slice(i, i + 1)


def replay_tables(replays):
    methods, geometries, contrasts = [], [], []
    for family, archives in replays.items():
        metadata = archives[0]
        values = stack_field(archives, "s")
        tasks = metadata["tasks"]
        require(values.shape == (len(SEEDS), N_DOCS, len(tasks), len(metadata["methods"]), N_QUERIES, 3),
                f"Unexpected replay score shape for {family}")
        nll, kl, acc = (values[..., select_axis(metadata["metric_names"], name)]
                        for name in ("nll", "kl", "accuracy"))
        full = select_axis(metadata["methods"], "full")
        for method_index, method in enumerate(metadata["methods"].tolist()):
            for metric, array in (("delta_nll", nll[:, :, :, method_index] - nll[:, :, :, full]),
                                  ("kl", kl[:, :, :, method_index]), ("accuracy", acc[:, :, :, method_index])):
                for task, ts in task_slices(tasks):
                    methods.append((dict(family=family, method=method, task=task, metric=metric),
                                    array[:, :, ts].mean(axis=(2, 3))))
        geometry = stack_field(archives, "geometry")
        require(geometry.shape == (len(SEEDS), N_DOCS, len(tasks), 6, 2, 3), f"Unexpected geometry shape for {family}")
        for loop in range(6):
            for ti, tensor in enumerate(metadata["geometry_tensors"].tolist()):
                for mi, metric in enumerate(metadata["geometry_metrics"].tolist()):
                    for task, ts in task_slices(tasks):
                        geometries.append((dict(family=family, loop=loop + 1, tensor=tensor, task=task, metric=metric),
                                           geometry[:, :, ts, loop, ti, mi].mean(axis=2)))
        for mode, suffix in (("merge", ""), ("v", "_v"), ("mass", "_mass")):
            down, up = (select_axis(metadata["methods"], policy + suffix) for policy in POLICIES)
            for metric, array in (("delta_nll", nll), ("delta_kl", kl)):
                delta = array[:, :, :, down] - array[:, :, :, up]
                for task, ts in task_slices(tasks):
                    for group, position, qs in target_slices():
                        contrasts.append((dict(family=family, mode=mode, task=task, group=group,
                                               position=position, metric=metric),
                                          delta[:, :, ts, qs].mean(axis=(2, 3))))
    return methods, geometries, contrasts


def probe_tables(archives, buckets):
    metadata = archives[0]
    names = metadata["methods"].tolist()
    scores = stack_field(archives, "s")
    require(scores.shape == (len(SEEDS), N_DOCS, len(names), N_QUERIES, 3), "Unexpected V6 probe score shape")
    nll = scores[..., select_axis(metadata["metric_names"], "nll")]
    losses = {name: nll[:, :, i] for i, name in enumerate(names)}
    deltas = {f"{name}-base": array - losses["base"] for name, array in losses.items() if name != "base"}
    deltas["l9_11-l9_10-l9_01+l9_00"] = losses["l9_11"] - losses["l9_10"] - losses["l9_01"] + losses["l9_00"]
    deltas["drop_v6_route_lock-drop_v6"] = losses["drop_v6_route_lock"] - losses["drop_v6"]
    effects = [(dict(contrast=name, metric="delta_nll"), value.mean(axis=-1)) for name, value in deltas.items()]

    gates = stack_field(archives, "l6_gate_mean")
    require(gates.shape == (len(SEEDS), N_DOCS, 5), "Unexpected V6 gate shape")
    readouts = [(dict(condition="base", loop=6, source_loop=source, metric="gate_mean"), gates[:, :, i])
                for i, source in enumerate(metadata["source_loops"].tolist())]
    for metric in ("route_overlap", "moe_relative_l2"):
        array = stack_field(archives, metric)
        require(array.shape == (len(SEEDS), N_DOCS, 2, 4, N_QUERIES), f"Unexpected {metric} shape")
        for ci, condition in enumerate(metadata["route_methods"].tolist()):
            for li, loop in enumerate(metadata["route_loops"].tolist()):
                readouts.append((dict(condition=condition, loop=loop, source_loop="", metric=metric),
                                 array[:, :, ci, li].mean(axis=-1)))

    targets = metadata["target_ids"]
    require(targets.shape == (N_DOCS, N_QUERIES), "Unexpected V6 target shape")
    target_buckets = buckets[targets]
    require(np.isin(target_buckets, np.arange(5)).all(), "Targets must use the five training-frequency buckets")
    # ID 0 remains in its assigned bucket and also has its own diagnostic row.
    groups = [(str(bucket), target_buckets == bucket) for bucket in range(5)] + [("unk", targets == 0)]
    frequency = []
    for condition in ("drop_v6", "drop_v0"):
        values = deltas[f"{condition}-base"]
        for group, mask in groups:
            count = int(mask.sum())
            unknown = int((mask & (targets == 0)).sum())
            for seed, array in zip((*SEEDS, "all"), (*values, values.mean(axis=0)), strict=True):
                frequency.append(dict(condition=condition, group=group, seed=seed, n_targets=count,
                                      n_unk_targets=unknown, mean_delta_nll=float(array[mask].mean()) if count else None))
    return effects, readouts, frequency


def recipient_metrics(records):
    """Reduce seven non-self donors to one equally weighted recipient record."""
    cue = records[0]["recipient_cue"]
    category = records[0]["recipient_category"]
    require(len(records) == 8 and len({row["donor_cue"] for row in records}) == 8,
            f"Expected eight distinct donors for {cue}")
    native = {float(row["native_m"]) for row in records}
    mass = {float(row["native_l9_attention_mass"]) for row in records}
    require(len(native) == len(mass) == 1 and all(row["recipient_category"] == category for row in records),
            f"Inconsistent native observations for {cue}")
    same, cross = [], []
    self_rows = 0
    for row in records:
        if row["donor_cue"] == cue:
            require(row["donor_category"] == category, f"Self donor category differs for {cue}")
            self_rows += 1
        else:
            (same if row["donor_category"] == category else cross).append(float(row["m_loss"]))
    require((self_rows, len(same), len(cross)) == (1, 3, 4), f"Unexpected donor counts for {cue}")
    native_m, attention = native.pop(), mass.pop()
    require(np.isfinite([native_m, attention, *same, *cross]).all(), f"Non-finite bank score for {cue}")
    return {"category": category, "native_m": native_m, "mass": attention,
            "same_m_loss": float(np.mean(same)), "cross_m_loss": float(np.mean(cross)),
            "same_abs_m_loss": float(np.mean(np.abs(same))), "cross_abs_m_loss": float(np.mean(np.abs(cross)))}


def bank_table(root):
    seed_panels = {}
    panels = [(word, template) for word in ("bank", "place") for template in (1, 2, 3, 4, "all")]
    for seed in SEEDS:
        records = defaultdict(list)
        with (root / "bank" / f"v6_{seed}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                records[row["word"], int(row["template"]), row["recipient_cue"]].append(row)
        require(len(records) == 64, f"Expected 64 bank/place recipients at seed {seed}")
        recipients = {key: recipient_metrics(value) for key, value in records.items()}
        seed_panels[seed] = recipients
    first = seed_panels[SEEDS[0]]
    for seed, recipients in seed_panels.items():
        require(recipients.keys() == first.keys() and all(recipients[key]["category"] == value["category"]
                for key, value in first.items()), f"Bank recipient panel differs at seed {seed}")
    rows = []
    for word, template in panels:
        keys = [key for key in first if key[0] == word and (template == "all" or key[1] == template)]
        categories = {name: [key for key in keys if first[key]["category"] == name] for name in ("finance", "river")}
        wanted = 16 if template == "all" else 4
        require(len(keys) == wanted * 2 and all(len(group) == wanted for group in categories.values()),
                f"Unexpected bank recipient count for {word}, template {template}")
        for label, seeds in [(seed, (seed,)) for seed in SEEDS] + [("all", SEEDS)]:
            def mean(field, selected):
                return float(np.mean([seed_panels[seed][key][field] for seed in seeds for key in selected]))
            same, cross = mean("same_m_loss", keys), mean("cross_m_loss", keys)
            rows.append(dict(word=word, template=template, seed=label, n_recipients=len(keys), n_seeds=len(seeds),
                             cross_minus_same_m_loss=cross - same, same_m_loss=same, cross_m_loss=cross,
                             same_abs_m_loss=mean("same_abs_m_loss", keys), cross_abs_m_loss=mean("cross_abs_m_loss", keys),
                             native_positive_fraction=float(np.mean([seed_panels[seed][key]["native_m"] > 0
                                                                     for seed in seeds for key in keys])),
                             finance_native_m=mean("native_m", categories["finance"]),
                             river_native_m=mean("native_m", categories["river"]), native_mass=mean("mass", keys)))
    return rows


def boundary_tables(archives, original):
    meta = archives[0]
    require(not np.intersect1d(meta["doc_ids"], original[0]["doc_ids"]).size,
            "Boundary holdout overlaps original author documents")
    np.testing.assert_array_equal(meta["boundary_offsets"], OFFSETS)
    np.testing.assert_array_equal(meta["tasks"], original[0]["tasks"])
    down, up = (select_axis(meta["policies"], policy) for policy in POLICIES)
    nll = select_axis(meta["metric_names"], "nll")
    deltas = {}
    for offset in OFFSETS:
        positions = meta[f"target_positions{offset}"]
        np.testing.assert_array_equal(positions, np.arange(257 + offset, 273))
        np.testing.assert_array_equal(meta[f"query_positions{offset}"], positions - 1)
        values = stack_field(archives, f"s{offset}")
        require(values.shape == (len(SEEDS), N_DOCS, 2, 2, N_QUERIES - offset, 3), f"Unexpected s{offset} shape")
        deltas[offset] = values[:, :, :, down, :, nll] - values[:, :, :, up, :, nll]
    effects, curves = [], []
    for task, ts in task_slices(meta["tasks"]):
        original_delta = deltas[0][:, :, ts]
        for group, qs in (("first", slice(0, 1)), ("later", slice(1, None)), ("all", slice(None))):
            effects.append((dict(task=task, offset=0, group=group, position="", metric="delta_nll"),
                            original_delta[..., qs].mean(axis=(2, 3))))
        for position in (1, 2, 5):
            effects.append((dict(task=task, offset=0, group="position", position=position, metric="delta_nll"),
                            original_delta[..., position - 1].mean(axis=2)))
        for offset, array in deltas.items():
            selected = array[:, :, ts]
            for j in range(selected.shape[-1]):
                curves.append((dict(task=task, offset=offset, position=offset + j + 1, metric="delta_nll"),
                               selected[..., j].mean(axis=2)))
            if offset:
                shifted = selected[..., 0]
                effects.append((dict(task=task, offset=offset, group="shifted_first", position=offset + 1,
                                     metric="delta_nll"), shifted.mean(axis=2)))
                effects.append((dict(task=task, offset=offset, group="shifted_first", position=offset + 1,
                                     metric="delta_nll_change_vs_original_same_target"),
                                (shifted - original_delta[..., offset]).mean(axis=2)))
    return effects, curves


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def brief(tables):
    return {
        "bootstrap": {"unit": "paired document", "draws": 10000, "seed": 1219, "seeds": SEEDS},
        "train_final_nll": {arm: float(np.mean([row["nll"] for row in tables["train_eval"]
                                               if row["arm"] == arm and row["step"] == STEPS])) for arm in ARMS},
        "archive_checks": tables["archive_checks"],
        "replay": [row for row in tables["replay_contrasts"] if row["seed"] == "all" and row["task"] == "all"
                   and row["group"] != "position" and row["metric"] == "delta_nll"],
        "probe": [row for row in tables["probe_effects"] if row["seed"] == "all" and row["contrast"] in (
            "drop_v0-base", "drop_v6-base", "l9_11-l9_10-l9_01+l9_00", "drop_v6_route_lock-drop_v6")],
        "bank": [row for row in tables["bank"] if row["seed"] == row["template"] == "all"],
        "boundary": [row for row in tables["boundary_effects"] if row["seed"] == row["task"] == "all"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    roots = args.root
    training = train_table(roots)
    common = ("doc_ids", "target_ids", "tasks", "metric_names")
    replays = {family: load_seeds([roots / "replay" / f"{family}_{seed}.npz" for seed in SEEDS],
                                  (*common, "tokens", "query_positions", "methods", "plans",
                                   "geometry_tensors", "geometry_metrics")) for family in FAMILIES}
    for key in ("doc_ids", "tokens", "target_ids", "tasks"):
        np.testing.assert_array_equal(replays["loop"][0][key], replays["stack"][0][key], err_msg=f"Local replay {key}")
    archive = audit_archive(roots, replays["hrj"])
    methods, geometry, contrasts = replay_tables(replays)
    probes = load_seeds([roots / "probe" / f"v6_{seed}.d.npz" for seed in SEEDS],
                        (*common, "query_positions", "methods", "source_loops", "route_methods", "route_loops",
                         "row_ids", "offsets", "end_rows", "end_offsets"))
    np.testing.assert_array_equal(probes[0]["doc_ids"], replays["loop"][0]["doc_ids"], err_msg="V6 and dense documents")
    np.testing.assert_array_equal(probes[0]["target_ids"], replays["loop"][0]["target_ids"][:, 0], err_msg="V6 and dense targets")
    probe_effects, probe_readouts, frequency = probe_tables(probes, np.load(args.data / "tok_bucket.npy"))
    boundaries = load_seeds([roots / "boundary" / f"hrj_{seed}.npz" for seed in SEEDS],
                            (*common, "tokens", "policies", "boundary_offsets", "plans",
                             *(f"{axis}_positions{offset}" for axis in ("query", "target") for offset in OFFSETS)))
    boundary_effects, boundary_curve = boundary_tables(boundaries, replays["hrj"])
    counts = bootstrap_counts(N_DOCS)
    raw_tables = {"replay_methods": methods, "replay_geometry": geometry, "replay_contrasts": contrasts,
                  "probe_effects": probe_effects, "probe_readouts": probe_readouts,
                  "boundary_effects": boundary_effects, "boundary_curve": boundary_curve}
    tables = {"train_eval": training, "archive_checks": archive, "probe_frequency": frequency,
              "bank": bank_table(roots), **{name: document_rows(rows, counts) for name, rows in raw_tables.items()}}
    args.out.mkdir()
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)
    with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(brief(tables), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
