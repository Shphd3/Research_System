"""Rebuild the E16 tree with the historical position-balanced spectral cut."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch

from encode_e16 import DATA, LENGTH, N_SHARDS, ROOT, ROWS_PER_SHARD, SHARDS
from hd4_teacher import ATOM_GROUPS, BASE, SAE, TREE
from measure import accumulate, bands, concentration, concentration_rows, load_counts
from teacher import dump, sha
from tree import SEED, cooc, target_paths

WIDTH = 30_000
GRAPH_SOURCE = TREE.parent / "cut_position_balanced/compare_ht.py"
TREE_PATH = ROOT / "e16_tree.pt"
RECEIPT = ROOT / "e16_tree_manifest.json"


def load_split(split, deadline):
    files = [SHARDS / f"{split}_{k:02}.npz" for k in range(N_SHARDS)]
    while not all(p.is_file() for p in files):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing shards: {[p.name for p in files if not p.is_file()]}")
        time.sleep(2)
    rows = LENGTH * ROWS_PER_SHARD
    index = np.empty((rows * N_SHARDS, 32), dtype=np.int16)
    value = np.empty(index.shape, dtype=np.float32)
    for k, p in enumerate(files):
        with np.load(p, allow_pickle=False) as chunk:
            if (chunk["precision"] != "qwen_bf16_sae_fp32"
                    or int(chunk["row_start"]) != k * ROWS_PER_SHARD
                    or int(chunk["row_stop"]) != (k+1) * ROWS_PER_SHARD):
                raise ValueError(f"Shard {p.name} precision or position identity mismatch")
            i, v = chunk["indices"], chunk["values"]
            if (i.shape != (rows, 32) or v.shape != i.shape or i.min() < 0
                    or i.max() >= WIDTH or not np.isfinite(v).all() or (v < 0).any()):
                raise ValueError(f"Shard {p.name} invalid sparse codes")
            index[k*rows:(k+1)*rows] = i
            value[k*rows:(k+1)*rows] = v
    return {"indices": torch.from_numpy(index), "values": torch.from_numpy(value)}


def load_torch(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def rank_weights(frequency):
    # Exact A5 convention: median is Torch's lower middle order statistic.
    log_inverse = (1 / frequency.double().clamp_min(1e-300)).log()
    positive = frequency > 0
    median = log_inverse[positive].median()
    result = (log_inverse / median).clamp(max=3)
    result[~positive] = 3
    return result.float(), float(median)


def historical_cut_module():
    spec = importlib.util.spec_from_file_location("historical_position_balance", GRAPH_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_metrics(counts):
    levels = []
    offset = 0
    for depth in range(1, 5):
        count = counts[offset:offset + (1 << depth)].double()
        fraction = count / count.sum()
        siblings = count.reshape(-1, 2)
        total = siblings.sum(1)
        right_fraction = [float(r / n) if n > 0 else None
                          for (_, r), n in zip(siblings, total)]
        levels.append(dict(level=depth, counts=count.long().tolist(),
                           max_node_fraction=float(fraction.max()),
                           max_over_uniform=float(fraction.max() * len(fraction)),
                           conditional_right_fraction=right_fraction))
        offset += len(count)
    return {"positions": sum(levels[0]["counts"]),
            "root_right_fraction": levels[0]["conditional_right_fraction"][0], "levels": levels}


@torch.no_grad()
def route_stats(data, tree, device, frequency=None):
    leaf, weight = tree["leaf"].to(device), tree["weight"].to(device)
    loads = torch.zeros(30, dtype=torch.long, device=device)
    joint = torch.zeros((WIDTH, 30), dtype=torch.long, device=device) if frequency is not None else None
    for ids, values in zip(data["indices"].split(16384), data["values"].split(16384)):
        i, v = ids.to(device), values.to(device)
        path = target_paths(i, v, {"leaf": leaf, "weight": weight})
        loads += load_counts(path)
        if joint is not None:
            joint += accumulate(i, v, path)
    stats = split_metrics(loads.cpu())
    if joint is not None:
        stats["concentration"] = concentration_rows(concentration(joint, loads), bands(frequency.to(device)))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-seconds", type=int, default=1800)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    end = time.monotonic() + args.wait_seconds
    dev = load_split("DEV", end)
    print("E16 DEV shards validated", len(dev["indices"]), flush=True)
    raw, _ = cooc(dev["indices"].numpy(), dev["values"].numpy(), WIDTH)
    occurrence = raw.diagonal().copy()
    raw.setdiag(0)
    raw.eliminate_zeros()
    diag = sparse.diags(np.maximum(occurrence, 1).astype(np.float32)**-.5, format="csr")
    graph = (diag @ raw @ diag).tocsr()
    del raw
    print("E16 normalized coactivation graph ready", graph.nnz, flush=True)
    active = np.flatnonzero(occurrence >= 20)
    rare = np.flatnonzero(occurrence < 20)
    probability = torch.from_numpy(occurrence) / len(dev["indices"])
    weights, median = rank_weights(probability)
    ref = historical_cut_module()
    try:
        leaf, nodes = ref.build("E16", graph, active, rare, weights.numpy(),
                                dev["indices"].to(device), dev["values"].to(device))
    except ValueError as exc:
        dump(RECEIPT, dict(passed=False, reason=str(exc), seed=SEED,
                           historical_algorithm=str(GRAPH_SOURCE), dev_positions=len(dev["indices"])))
        raise
    del graph
    tree = {"leaf": torch.from_numpy(leaf), "weight": weights}
    dev_stats = route_stats(dev, tree, device)
    del dev
    heldout = load_split("EVAL", end)
    heldout_stats = route_stats(heldout, tree, device, probability)
    legacy_tree = {"leaf": load_torch(TREE)["leaf"], "weight": load_torch(ATOM_GROUPS)["w"]}
    inherited_on_e16 = route_stats(heldout, legacy_tree, device)
    del heldout
    legacy_probability = load_torch(DATA / "frozen.pt")["p"]
    legacy_original = route_stats(load_torch(DATA / "EVAL_codes.pt"), legacy_tree, device, legacy_probability)
    dev_parent_fractions = [p for level in dev_stats["levels"] for p in level["conditional_right_fraction"]]
    gates = {
        "dev_every_parent_within_45_to_55_percent": all(p is not None and .45 <= p <= .55 for p in dev_parent_fractions),
        "heldout_root_within_40_to_60_percent": .40 <= heldout_stats["root_right_fraction"] <= .60,
        "heldout_each_level_max_at_most_1_5x_uniform": all(
            level["max_over_uniform"] <= 1.5 for level in heldout_stats["levels"]),
    }
    passed = all(gates.values())
    temp = TREE_PATH.with_suffix(".tmp")
    torch.save(tree, temp)
    temp.replace(TREE_PATH)
    dump(RECEIPT, dict(passed=passed, path=str(TREE_PATH), sha256=sha(TREE_PATH),
                       teacher=dict(base=str(BASE), sae=str(SAE), model_config_sha256=sha(BASE / "config.json"),
                                    model_weights_sha256=sha(BASE / "model.safetensors"), sae_sha256=sha(SAE),
                                    layer=27, features=WIDTH, topk=32, qwen_dtype="bf16", sae_dtype="fp32"),
                       spectral_seed=SEED, depth=4, minimum_core_atom_count=20, core_atoms=len(active), rare_atoms=len(rare),
                       weights_formula="min(log(1/p)/median_positive(log(1/p)),3), p=0 -> 3",
                       median_log_inverse_probability=median, algorithm=str(GRAPH_SOURCE), algorithm_sha256=sha(GRAPH_SOURCE),
                       fit_splits=nodes, dev=dev_stats, heldout=heldout_stats, gates=gates,
                       historical_comparison=dict(ha5_t_original_teacher_old_tree=legacy_original,
                                                  e16_teacher_inherited_old_tree=inherited_on_e16),
                       dev_tokens_sha256=sha(DATA / "DEV_tokens.npy"), eval_tokens_sha256=sha(DATA / "EVAL_tokens.npy"),
                       data_split_manifest_sha256=sha(DATA / "split.json")))
    print(json.dumps(dict(passed=passed, gates=gates, dev_root=dev_stats["root_right_fraction"],
                          heldout_root=heldout_stats["root_right_fraction"],
                          heldout_max_over_uniform=[x["max_over_uniform"] for x in heldout_stats["levels"]],
                          path=str(RECEIPT))), flush=True)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
