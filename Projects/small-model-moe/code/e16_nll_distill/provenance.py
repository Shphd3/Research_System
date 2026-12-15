"""Check training/numerical bounds and fingerprint inputs, code and measured outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy
import sklearn
import torch

from core import CONFIGS, MODEL_MANIFEST, PARENT, PREVIOUS, digest
from inputs import DATA, HF, HD4, MANIFEST, TREE, UNIGRAM
from evaluate import BINS, BINS_SHA

CODE = Path(__file__).resolve().parent


def verify_outputs(out):
    with np.load(out / "folds.npz") as a:
        if [(a["folds"] == i).sum() for i in (0, 1, 2)] != [36855, 34048, 24530]:
            raise ValueError("Parent fitting splits differ")
        if a["temperature_validation"].sum() != 5581 or a["bridge"].sum() != 18949:
            raise ValueError("Temperature/bridge documents differ")
    minimum, maximum = 1., 1.
    for k, r in CONFIGS:
        key = f"k{k}_r{r}"
        for stage in ("main", "fit_a", "fit_b", "route_selected"):
            fit = torch.load(out / f"{key}_{stage}.pt", map_location="cpu", weights_only=True)
            for row in fit["trace"]:
                if row["epoch"] == 0:
                    continue
                load = row["expected_load_ratio"] + row["sampled_load_ratio"]
                minimum, maximum = min(minimum, *load), max(maximum, *load)
                if min(load) < .8 or max(load) > 1.2:
                    raise ValueError(f"Training load outside the specified range: {key} {stage}")
            shapes = [fit["state"][f"experts.{i}.left"].shape for i in range(8)]
            if shapes != [(1024, r)] * 8 or fit["state"]["shared.left"].shape != (1024, 64):
                raise ValueError("Unexpected rank factor shape")
        for suffix in ("", "_route_selected"):
            with np.load(out / f"{key}{suffix}_arms.npz") as arr:
                for name in ("sae", "oracle", "fixed", "random", "hidden"):
                    if arr[name].shape != (131072,) or not np.isfinite(arr[name]).all():
                        raise ValueError(f"Nonfinite/incomplete EVAL arm {key} {name}")
                left = np.bincount(arr["sae_ids"].ravel(), minlength=8)
                right = np.bincount(arr["random_ids"].ravel(), minlength=8)
                np.testing.assert_array_equal(left, right)
                if not ((arr["calibrated_DEV_load"] >= .8) & (arr["calibrated_DEV_load"] <= 1.2)).all():
                    raise ValueError("Calibrated DEV hard load outside the target")
                np.testing.assert_array_equal(np.bincount(arr["sae_calibrated_ids"].ravel(), minlength=8),
                                              np.bincount(arr["random_calibrated_ids"].ravel(), minlength=8))
                if k == 2:
                    uniform = np.bincount(arr["random_uniform_ids"].ravel(), minlength=8)
                    np.testing.assert_array_equal(left, uniform)
    with np.load(out / "common_eval.npz") as a:
        recheck = dict(mean_abs_difference=float(np.abs(a["mse_replay_delta"]).mean()),
                       max_abs_difference=float(np.abs(a["mse_replay_delta"]).max()))
    audit = dict(training_load_minimum=minimum, training_load_maximum=maximum, global_MSE_replay=recheck)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def run(out):
    audit = verify_outputs(out)
    parent = json.loads((PARENT / "sha256_manifest.json").read_text())["artifacts"]
    t = MODEL_MANIFEST["teacher"]
    model = Path(t["base"])
    expected = {BINS: BINS_SHA, model / "model.safetensors": t["model_weights_sha256"],
                model / "config.json": t["model_config_sha256"], Path(t["sae"]): t["sae_sha256"]}
    parent_files = ("DEV_panel.npz", "EVAL_panel.npz", "summary.csv", "native.npz",
                    "k1_r128_raw.pt", "k2_r64_raw.pt", "k1_r128_raw_eval.npz", "k2_r64_raw_eval.npz",
                    "k4_r32_raw_eval.npz", "k1_r64_relative_eval.npz")
    expected.update({PARENT / key: parent[key] for key in parent_files})
    files = [*expected, MANIFEST, PARENT / "sha256_manifest.json", UNIGRAM, UNIGRAM.with_suffix(".json"),
             PREVIOUS / "DEV_layout.npz", PREVIOUS / "EVAL_function.npz", DATA / "split.json"]
    files.extend(TREE / "shards" / f"{split}_{i:02}.npz" for split in ("DEV", "EVAL") for i in range(32))
    assets = {str(f): digest(f) for f in files}
    for path, right in expected.items():
        if assets[str(path)] != right:
            raise ValueError(f"Frozen asset differs: {path}")

    src = sorted(CODE.glob("*.py")) + [CODE / "README.md"]
    src.extend(CODE.parent / "e16_topk_distill" / p for p in ("replay.py", "evaluate.py", "summarize.py", "composition.py"))
    src.extend(CODE.parent / "e16_functional_distill" / p for p in ("inputs.py", "function.py", "metrics.py", "molecule.py"))
    src.extend(CODE.parent / p for p in ("conditional_capacity_e16.py", "conditional_capacity_hifer_gradients.py"))
    src.extend((HF / "transformers/models/qwen3/modeling_qwen3.py", HD4 / "lm_step.py", HD4 / "e16_sae_core.py"))
    repo = CODE.parents[3]
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    result = dict(
        base_git_head=head, source_version="working-tree file hashes", source={str(p): digest(p) for p in src},
        frozen_assets=assets, python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
        numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, device=torch.cuda.get_device_name(),
        audit=audit, initial_l2_diagnostics={p.name: digest(p) for p in sorted((out / "initial_l2").glob("*"))}, artifacts={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file() and
          p.suffix in (".npz", ".pt", ".png", ".pdf", ".json", ".csv", ".md", ".log") and p.name != "sha256_manifest.json"},
    )
    (out / "sha256_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"SHA256: {len(assets)} frozen files, {len(src)} source files, {len(result['artifacts'])} artifacts",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
