"""Compare centered activation covariance and the shared block's weight spectra."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from plot_kv_loop_review import overlap, table
from replay_pairwise_checkpoints import CONTEXT, FORKS


TENSORS = {"query": "Q", "key": "K", "val": "V"}
WEIGHTS = {"w_q": "WQ", "w_k": "WK", "w_v": "WV", "w_o": "WO", "w_1": "W1", "w_2": "W2"}
SUBSPACE = 32


def query_key_overlap(item):
    states, depth = item["activations"], item["loops"]
    passes = range(1, depth + 1)
    return [[overlap(states["query", q]["pc"], states["key", k]["pc"], SUBSPACE)
             for k in passes] for q in passes]


def spectrum(energy):
    assert np.isfinite(energy).all() and energy[0] > 0
    assert energy[-1] >= -1e-5 * energy[0]
    energy = np.maximum(energy, 0)
    p = energy / energy.sum()
    positive = p[p > 0]
    return dict(p=p, total_energy=float(energy.sum()), effective_rank=float(np.exp(-(positive * np.log(positive)).sum())),
                top1=float(p[0]), top32=float(p[:SUBSPACE].sum()),
                dim90=int(np.searchsorted(np.cumsum(p), 0.9) + 1))


def load(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["tokens"] == 32 * CONTEXT
    acts = {}
    for name, record in raw["activations"].items():
        kind, sep, iteration = name.partition("_r")
        if not sep:
            continue
        result = spectrum(record["eigenvalues"].numpy().astype(np.float64))
        mean_energy = float(np.square(record["mean"].numpy().astype(np.float64)).sum())
        result.update(pc=record["directions"].numpy().astype(np.float64),
                      mean_share=mean_energy / (result["total_energy"] + mean_energy))
        acts[kind, int(iteration)] = result
    weights = {}
    for name, record in raw["weights"].items():
        result = spectrum(np.square(record["singular_values"].numpy().astype(np.float64)))
        for side in ("input", "output"):
            key = f"{side}_directions"
            if key in record:
                result[side] = record[key].numpy().astype(np.float64)
        weights[name] = result
    return dict(step=raw["step"], loops=raw["loops"], activations=acts, weights=weights)


def replay_point(output, step, native, depth=None):
    folder = output / "replay" / f"{step}_r{native}_eval{depth or native}"
    if (folder / "receipt.json").is_file():
        return load(folder / "svd" / f"step{step:08d}.pt")
    return None


def main_timeline(run, output):
    paths = list((run / "main/svd").glob("step*.pt"))
    paths.extend((run / "paired_r4_finish/svd").glob("step*.pt"))
    measurements = {int(path.stem[4:]): load(path) for path in sorted(paths)}
    for r, start, end, _, _ in FORKS:
        probe = replay_point(output, start, r, r + 1)
        if probe:
            measurements[start] = probe
        ending = replay_point(output, end, r + 1)
        if ending and (end not in measurements or measurements[end]["loops"] == ending["loops"]):
            measurements[end] = ending
    recovery = replay_point(output, 48800, 4)
    if recovery:
        measurements[48800] = recovery
    return measurements


def collect_pairs(output):
    results = {}
    for r, start, end, _, _ in FORKS:
        base = replay_point(output, start, r)
        instant = replay_point(output, start, r, r + 1)
        fixed = replay_point(output, end, r)
        added = replay_point(output, end, r + 1)
        if any(value is None for value in (base, instant, fixed, added)):
            continue
        for key, stats in base["activations"].items():
            other = instant["activations"][key]
            assert overlap(stats["pc"], other["pc"], SUBSPACE) > 0.9999
        for key, stats in base["weights"].items():
            other = instant["weights"][key]
            np.testing.assert_allclose(stats["p"], other["p"], rtol=1e-5, atol=1e-8)
            for side in ("input", "output"):
                assert overlap(stats[side], other[side], SUBSPACE) > 0.9999
        results[r] = dict(fork=base, immediate=instant, fixed=fixed, added=added)
    return results


def packed_fields(values):
    return {key: values[key] for key in ("total_energy", "effective_rank", "top1", "top32", "dim90")}


def evidence_summary(results):
    out = {}
    for r, group in results.items():
        shared_keys = group["fixed"]["activations"].keys()
        views = {}
        for label, item in group.items():
            within = []
            for kind, sign in TENSORS.items():
                for a, b in combinations(range(1, item["loops"] + 1), 2):
                    first = item["activations"][kind, a]["pc"]
                    second = item["activations"][kind, b]["pc"]
                    within.append(dict(tensor=sign, pass_a=a, pass_b=b, top32=overlap(first, second, SUBSPACE),
                                       top8=overlap(first, second, 8)))
            views[label] = dict(
                step=item["step"], depth=item["loops"],
                activations={f"{TENSORS[kind]}{it}": {**packed_fields(v), "mean_share": v["mean_share"]}
                             for (kind, it), v in item["activations"].items()},
                cross_pass=within,
                query_key_output_top32=query_key_overlap(item),
                weights={WEIGHTS[name]: packed_fields(v) for name, v in item["weights"].items()},
                qkv_common_input={f"{WEIGHTS[a]}/{WEIGHTS[b]}": overlap(item["weights"][a]["input"],
                                                                      item["weights"][b]["input"], SUBSPACE)
                                  for a, b in combinations(("w_q", "w_k", "w_v"), 2)},
                qk_common_output=overlap(item["weights"]["w_q"]["output"], item["weights"]["w_k"]["output"], SUBSPACE),
            )
        overlap_arms = {}
        for name in group["fork"]["weights"]:
            fixed, added, base = [group[label]["weights"][name] for label in ("fixed", "added", "fork")]
            overlap_arms[WEIGHTS[name]] = {
                side: dict(between_arms=overlap(fixed[side], added[side], SUBSPACE),
                           fixed_vs_fork=overlap(fixed[side], base[side], SUBSPACE),
                           added_vs_fork=overlap(added[side], base[side], SUBSPACE),
                           between_arms_top8=overlap(fixed[side], added[side], 8))
                for side in ("input", "output")
            }
        out[r] = dict(
            states=views, weight_subspaces=overlap_arms,
            same_pass_between_arms=[
                dict(tensor=TENSORS[kind], iteration=it,
                     top32=overlap(group["fixed"]["activations"][kind, it]["pc"],
                                   group["added"]["activations"][kind, it]["pc"], SUBSPACE))
                for kind, it in shared_keys],
        )
    return out


def paired_trajectory(run, timeline):
    weight_rows, activation_rows = [], []
    for r, start, end, arm, _ in FORKS:
        if start not in timeline:
            continue
        baseline = timeline[start]["weights"]
        matched = {start: timeline[start]}
        for path in sorted((run / arm / "svd").glob("step*.pt")):
            step = int(path.stem[4:])
            if start < step <= end and step in timeline:
                matched[step] = load(path)
        for step, fixed in matched.items():
            added = timeline[step]
            if step != start and (fixed["loops"] != r or added["loops"] < r + 1):
                continue
            for name, old in fixed["weights"].items():
                new, origin = added["weights"][name], baseline[name]
                weight_rows.append(dict(
                    fixed_depth=r, fork_step=start, step=step, matrix=WEIGHTS[name],
                    fixed_rank=old["effective_rank"], added_rank=new["effective_rank"],
                    rank_delta=new["effective_rank"] - old["effective_rank"],
                    input_overlap=overlap(old["input"], new["input"], SUBSPACE),
                    fixed_from_fork=overlap(old["input"], origin["input"], SUBSPACE),
                    added_from_fork=overlap(new["input"], origin["input"], SUBSPACE),
                    output_overlap=overlap(old["output"], new["output"], SUBSPACE)
                    if "output" in old and "output" in new else None,
                ))
            for (kind, index), old in fixed["activations"].items():
                if index > r or (kind, index) not in added["activations"]:
                    continue
                new = added["activations"][kind, index]
                activation_rows.append(dict(
                    fixed_depth=r, fork_step=start, step=step, tensor=TENSORS[kind], pass_id=index,
                    fixed_rank=old["effective_rank"], added_rank=new["effective_rank"],
                    rank_delta=new["effective_rank"] - old["effective_rank"],
                    fixed_top1=old["top1"], added_top1=new["top1"],
                    top1_delta=new["top1"] - old["top1"],
                    overlap=overlap(old["pc"], new["pc"], SUBSPACE),
                ))
    return weight_rows, activation_rows


def tables(output, timeline, results):
    rows = []
    for step, measure in sorted(timeline.items()):
        for (kind, pass_id), stats in measure["activations"].items():
            rows.append(dict(step=step, loops=measure["loops"], tensor=TENSORS[kind], pass_id=pass_id,
                             **packed_fields(stats), mean_share=stats["mean_share"]))
    table(output / "main_qkv_spectral_trajectory.csv", rows)
    qk_rows = []
    for step, item in sorted(timeline.items()):
        if ("query", 1) in item["activations"]:
            matrix = query_key_overlap(item)
            for q, row in enumerate(matrix, start=1):
                for k, value in enumerate(row, start=1):
                    qk_rows.append(dict(step=step, loops=item["loops"], query_pass=q, key_pass=k, overlap=value))
    table(output / "query_key_activation_overlap.csv", qk_rows)
    summary = evidence_summary(results)
    (output / "pairwise_geometry_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    weight_rows = []
    for r, phase in summary.items():
        for name in WEIGHTS.values():
            rank = [phase["states"][arm]["weights"][name]["effective_rank"] for arm in ("fork", "fixed", "added")]
            for side, measures in phase["weight_subspaces"][name].items():
                weight_rows.append(dict(fixed_depth=r, matrix=name, subspace=side, effective_rank_fork=rank[0],
                                        effective_rank_fixed=rank[1], effective_rank_added=rank[2], **measures))
    table(output / "parameter_anisotropy_pairs.csv", weight_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tables(args.output, main_timeline(args.run, args.output), collect_pairs(args.output))
