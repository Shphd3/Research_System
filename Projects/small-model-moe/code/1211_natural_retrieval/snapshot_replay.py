"""Replay the fixed step-64 orthogonal continuation for mechanism diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from data import FeatureCache, Generator
from diagnostics import (concatenate, measure_a, measure_kappa, numerical_gradient_audit,
                         sample_panel, save_json)
from train import BATCH, Run, Spec, calibration_data, compact_projection, evaluate, load_shared

SEED = 20261209
STEP = 64
CONDITIONS = ("S", "M-L")
TOLERANCE = 2e-6
DIAGNOSTIC_SEED = 87110301


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, destination, threads):
    torch.set_num_threads(threads)
    source = root / "train" / "continue" / "orthogonal" / "tail0.05" / "AdamW" / f"seed{SEED}"
    warmup = root / "train" / "warmup" / "orthogonal" / "accepted.pt"
    cache = FeatureCache(root / "data", representation="orthogonal", device="cpu")
    cache.compact_q, cache.compact_k = compact_projection(cache.queries), compact_projection(cache.records)
    shared = load_shared(warmup, "cpu")
    formal = {m: json.loads((source / f"{m}_fixed.json").read_text()) for m in CONDITIONS}
    runs = {mode: Run(shared, Spec(**value["spec"])) for mode, value in formal.items()}
    if any(run.spec.seed != SEED or run.spec.optimizer != "AdamW" or run.spec.tail_fraction != .05
           or run.spec.lr != .001 for run in runs.values()) or BATCH != 256:
        raise AssertionError("Formal fixed configurations differ from the declared replay")
    generator = Generator(cache, split="train", seed=SEED)
    for _ in range(STEP):
        batch = generator.batch(BATCH, tail_fraction=.05, materialize=False)
        for run in runs.values():
            run.update(cache, batch)

    fit_gen = Generator(cache, split="train", seed=DIAGNOSTIC_SEED)
    fit = concatenate([fit_gen.group_batch(128, 0, surname=s) for s in range(4)])
    _, tails = sample_panel(Generator(cache, split="dev", seed=DIAGNOSTIC_SEED+1), 256, 64)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "cpu_replay_of_formal_orthogonal_fixed_AdamW",
        "warmup": str(warmup), "warmup_sha256": digest(warmup),
        "seed": SEED, "step": STEP, "batch": BATCH, "tail_fraction": .05,
        "lr": .001, "numeric_risk_tolerance_abs": TOLERANCE,
        "models": {}
    }
    for mode, run in runs.items():
        run.flush()
        logged = next(h for h in formal[mode]["history"] if h["step"] == STEP and "dev" in h)
        dev = calibration_data(Generator(cache, split="dev", seed=8191), logged["dev"]["groups"]["0"]["n"])
        replayed = evaluate(run.branches, mode, cache, dev, .05, 15631)
        risk_differences = {
            field: abs(replayed[field]["risk"]-logged["dev"][field]["risk"])
            for field in ("public", "tail_balanced", "tail_natural")
        }
        risk_differences["tail_max_risk"] = abs(replayed["tail_max_risk"]-logged["dev"]["tail_max_risk"])
        per_group = {str(i): abs(v["risk"]-logged["dev"]["groups"][str(i)]["risk"])
                     for i, v in replayed["groups"].items()}
        max_difference = max([*risk_differences.values(), *per_group.values()])
        if max_difference > TOLERANCE:
            raise RuntimeError(f"{mode} replay absolute risk mismatch {max_difference}")
        if run.tail_samples != logged["tail_samples"] or run.samples != logged["global_samples"]:
            raise RuntimeError(f"{mode} replay batch history mismatch")
        out = destination / mode
        out.mkdir(exist_ok=True)
        run.save(out / "step64_replay.pt", {"replay": True, **run.record()})
        active = run.branches[-1]
        geometry = ("shared QKV with public inputs" if mode == "S"
                    else "public inputs passed through the tail QKV to define a within-head geometry probe")
        manifest["models"][mode] = {
            "formal_history": str(source / f"{mode}_fixed.json"),
            "first_observed_formal_hit": formal[mode]["hit"],
            "step64_dev": {
                "public_risk": replayed["public"]["risk"],
                "public_top1": replayed["public"]["top1"],
                "tail_max_risk": replayed["tail_max_risk"],
                "tail_natural_risk": replayed["tail_natural"]["risk"],
            },
            "risk_differences": risk_differences, "max_group_risk_difference": max(per_group.values()),
            "tail_samples": run.tail_samples, "global_samples": run.samples,
            "checkpoint": str(out / "step64_replay.pt"),
            "A_subspace_fit": geometry,
            "kappa_address_overlap": 0 if mode == "M-L" else None,
            "gradient_audit_error": numerical_gradient_audit(active, tails[0]),
        }
        measure_a(active, fit, tails, cache, "dev", out, DIAGNOSTIC_SEED)
        if mode == "S":
            common, long_rows = sample_panel(Generator(cache, split="train", seed=DIAGNOSTIC_SEED+2), 256, 48)
            measure_kappa(active, common, long_rows, out, DIAGNOSTIC_SEED+2)
        print(mode, "verified max per-group risk difference", max(per_group.values()), flush=True)
    save_json(destination / "replay_manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    run(args.root, args.out, args.threads)
