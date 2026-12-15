"""Fingerprint the source, frozen assets, and finished outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from evaluate import BINS, BINS_SHA
from inputs import DATA, HF, HD4, MANIFEST, TREE, UNIGRAM
from replay import MODEL_MANIFEST, PREVIOUS, digest

SOURCE = Path(__file__).resolve().parent


def run(out):
    known = MODEL_MANIFEST["teacher"]
    model = Path(known["base"])
    expected = {model / "model.safetensors": known["model_weights_sha256"],
                model / "config.json": known["model_config_sha256"], Path(known["sae"]): known["sae_sha256"],
                BINS: BINS_SHA}
    source = sorted(SOURCE.glob("*.py")) + [SOURCE / "README.md"]
    origin = SOURCE.parent / "e16_functional_distill"
    source.extend(origin / p for p in ("inputs.py", "function.py", "metrics.py", "molecule.py"))
    source.extend(SOURCE.parent / p for p in ("conditional_capacity_e16.py", "conditional_capacity_hifer_gradients.py"))
    source.extend((HF / "transformers/models/qwen3/modeling_qwen3.py", HD4 / "lm_step.py", HD4 / "e16_sae_core.py"))
    sources = {str(p): digest(p) for p in source}
    files = list(expected) + [MANIFEST, UNIGRAM, UNIGRAM.with_suffix(".json"), model / "tokenizer.json",
                              DATA / "split.json", PREVIOUS / "E8_r64_functional_fit.pt",
                              PREVIOUS / "sha256_manifest.json"]
    for split in ("DEV", "EVAL"):
        token = DATA / f"{split}_tokens.npy"
        expected[token] = MODEL_MANIFEST[f"{split.lower()}_tokens_sha256"]
        files.extend([token, PREVIOUS / f"{split}_layout.npz", PREVIOUS / f"{split}_function.npz"])
        files.extend(TREE / "shards" / f"{split}_{i:02}.npz" for i in range(32))
    assets = {str(p): digest(p) for p in files}
    for path, right in expected.items():
        if assets[str(path)] != right:
            raise ValueError(f"Frozen asset differs: {path}")
    repo = SOURCE.parents[3]
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    artifacts = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file() and
                 p.suffix in (".npz", ".pt", ".png", ".pdf", ".json", ".csv", ".md", ".log")
                 and p.name != "sha256_manifest.json"}
    info = dict(base_git_head=sha, source_version="file SHA256 in working tree",
                python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                source=sources, frozen_assets=assets, artifacts=artifacts)
    (out / "sha256_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"SHA256: {len(assets)} frozen files, {len(sources)} source files, {len(artifacts)} artifacts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
