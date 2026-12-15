"""Fingerprint the fixed source, frozen assets and offline deliverables."""
import argparse
import json
from pathlib import Path
import sys

import numpy
import scipy
import sklearn
import torch

from inputs import ASSET_IDS, CORPUS, DATA, DOCUMENTS, EXP, HD4, HF, MANIFEST, PANEL, PRIOR, TREE, UNIGRAM, digest

CODE = Path(__file__).resolve().parent


def manifest(out):
    meta = json.loads(MANIFEST.read_text())
    teacher = meta["teacher"]
    teacher_root = Path(teacher["base"])
    assets = [MANIFEST, DATA / "split.json", DATA / "DEV_tokens.npy", DATA / "EVAL_tokens.npy",
              DOCUMENTS, CORPUS / "mapping.json", CORPUS / "results_manifest.json", UNIGRAM,
              UNIGRAM.with_suffix(".json"), PANEL, PANEL.parent / "analysis_contract.json",
              teacher_root / "model.safetensors", teacher_root / "config.json", teacher_root / "tokenizer.json",
              Path(teacher["sae"]), PRIOR / "arxiv_test_token_features.npz", PRIOR / "dclm_site_context.npz",
              PRIOR / "native_e16_final/native_e16_gradient_events.npz",
              EXP / "1129_narrow896_shared_fine/analysis_readout_hifer/artifact_manifest.json"]
    assets.extend(TREE / "shards" / f"{split}_{shard:02}.npz"
                  for split in ("DEV", "EVAL") for shard in range(32))
    sources = sorted(CODE.glob("*.py"))
    sources.extend(CODE.parent / name for name in (
        "conditional_capacity_e16.py", "conditional_capacity_hifer_domains.py",
        "conditional_capacity_hifer_gradients.py", "hifer_pair_dclm_domains.py", "plot_narrow896_losses.py"))
    sources.extend((HD4 / "lm_step.py", HD4 / "e16_sae_core.py",
                    HF / "transformers/models/qwen3/modeling_qwen3.py"))
    files = sorted(out.glob("*.csv"))
    files.extend(p for p in sorted(out.glob("*.json")) if p.name != "sha256_manifest.json")
    files.extend(sorted(out.glob("*.pt")))
    files.extend(sorted(out.glob("*.png")))
    files.extend(p for p in (out / "report.md", out / "asset_access.log") if p.exists())
    payload = dict(registered_input_assets=ASSET_IDS,
                   execution=dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                                  numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                  device=torch.cuda.get_device_name() if torch.cuda.is_available() else None),
                   source={str(p): digest(p) for p in sources},
                   assets={str(p): digest(p) for p in assets},
                   artifacts={p.name: digest(p) for p in files})
    keys = {"model_weights_sha256": teacher_root / "model.safetensors",
            "model_config_sha256": teacher_root / "config.json", "sae_sha256": Path(teacher["sae"])}
    for key, path in keys.items():
        if teacher[key] != payload["assets"][str(path)]:
            raise ValueError(f"Teacher SHA256 differs: {path}")
    for split in ("DEV", "EVAL"):
        if meta[f"{split.lower()}_tokens_sha256"] != payload["assets"][str(DATA / f"{split}_tokens.npy")]:
            raise ValueError(f"Token SHA256 differs: {split}")
    (out / "sha256_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"SHA256: {len(assets)} frozen files, {len(sources)} source files, {len(files)} outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest(args.out)
