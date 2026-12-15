"""Independently reconcile final E04 predictions against the paired E03 shared-Q/O seed."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path("/data/250010109/MoE_Router/experiments")
DISTANCES = (0, 128, 256)
VIEWS = ("orig", "key_edit", "matched_ctrl_orig", "matched_ctrl_edit")


def read_parts(folder, pattern, n, world, columns):
    result = np.empty((n, len(columns)), dtype=np.float64)
    seen = np.zeros(n, dtype=bool)
    for rank in range(world):
        with (folder / pattern.format(rank=rank)).open() as source:
            for row in csv.DictReader(source):
                i = int(row["row"])
                if not 0 <= i < n or seen[i]:
                    raise ValueError(f"Duplicate or invalid row {i} in {source.name}")
                result[i] = [float(row[k]) for k in columns]
                seen[i] = True
    if not seen.all() or not np.isfinite(result).all():
        raise ValueError(f"Incomplete or nonfinite output in {pattern}")
    return result.T


def paired(new, old, groups):
    labels = np.unique(groups)
    values = np.array([(new[groups == g].mean(), old[groups == g].mean()) for g in labels])
    delta = values[:, 0] - values[:, 1]
    draws = np.random.default_rng(120204).choice(delta, (1000, len(delta)), replace=True)
    return dict(n=int(len(new)), e04_mean=float(values[:, 0].mean()), reference_mean=float(values[:, 1].mean()),
                difference=float(delta.mean()), ci95=np.quantile(draws.mean(1), [.025,.975]).tolist())


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    completed = json.loads((folder / "complete.json").read_text())
    if cfg["arm"] != "shared" or cfg["final_evaluation"] != "full" or completed["step"] != cfg["steps"]:
        raise ValueError("Expected completed shared-Q/O full training")
    if hashlib.sha256((folder / "checkpoint.pt").read_bytes()).hexdigest() != completed["checkpoint_sha256"]:
        raise ValueError("Final checkpoint hash differs from training receipt")
    previous = ROOT / "1202_entity_routing" / "results" / "qwen" / f"experts_{cfg['seed']}"
    result = dict(seed=cfg["seed"], entity={}, wiki={},
                  interval="one training seed, 1000 paired resamples of four task families or nine Wikipedia domains")
    for distance in DISTANCES:
        correct = {}
        for variant in VIEWS:
            view = f"d{distance}_{variant}"
            pred, gold, freq = read_parts(folder, f"test_{view}_rank{{rank}}.csv", 4096, cfg["world_size"],
                                          ["prediction", "gold", "frequency"])
            with np.load(previous / (view + ".npz")) as ref:
                np.testing.assert_array_equal(gold, ref["answer_ids"])
                np.testing.assert_array_equal(freq, ref["frequency"])
                correct[variant] = np.stack([pred == gold, ref["shared__pred4"] == gold])
                families = ref["family_id"]
        rare = freq == 1
        assert rare.sum() == 1024
        result["entity"][distance] = {}
        for name, flag in (("rare_orig", correct["orig"]), ("rare_key_dual", correct["orig"] & correct["key_edit"]),
                           ("rare_irrelevant_dual", correct["matched_ctrl_orig"] & correct["matched_ctrl_edit"])):
            measured = paired(flag[0, rare], flag[1, rare], families[rare])
            native = completed["metrics"]
            expected = native[f"d{distance}_orig"]["rare_accuracy"] if name == "rare_orig" else native[f"d{distance}_{name}"]
            np.testing.assert_allclose(measured["e04_mean"], expected, atol=1e-12)
            result["entity"][distance][name] = measured
    nll, = read_parts(folder, "wiki_test_rank{rank}.csv", 72, cfg["world_size"], ["nll"])
    np.testing.assert_allclose(nll.mean(), completed["metrics"]["wikipedia"]["nll"], atol=1e-5)
    with np.load(previous / "wikipedia.npz") as ref:
        for arm in ("frozen_native", "course", "shared"):
            result["wiki"][arm] = paired(nll, ref[arm].mean(1), ref["wiki_domain"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    folder = parser.parse_args().run_dir
    result = summarize(folder)
    target = folder / "paired_reference.json"
    temp = target.with_suffix(".partial.json")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, target)
