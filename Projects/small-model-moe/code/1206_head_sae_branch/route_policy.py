"""Validate a feature-only common discount and install it without model weights."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from attention import LAYERS, HEADS, FEATURES


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_policy(path):
    path = Path(path).resolve()
    p = json.loads(path.read_text())
    if p["kind"] != "per_head_top2_frequency" or p["load_balance_weight"] != 0:
        raise ValueError("Invalid common-score policy.")
    parent = Path(p["parent_checkpoint"]).resolve()
    m = json.loads((parent / "manifest.json").read_text())
    if not m["complete"] or m["optimizer_step"] != p["parent_step"]:
        raise ValueError("Parent checkpoint no longer matches the common policy.")
    if p["parent_state_sha256"] != next(f["sha256"] for f in m["files"] if f["path"] == "state.pt"):
        raise ValueError("Parent state digest differs from the audited policy.")
    weights = path.parent / p["weights_file"]
    if file_digest(weights) != p["weights_sha256"]:
        raise ValueError("Frequency weights differ from the frozen policy.")
    with np.load(weights, allow_pickle=False) as packed:
        w = torch.from_numpy(packed["weights"])
    if (w.shape != (len(LAYERS), HEADS, FEATURES) or w.dtype != torch.float32
            or not torch.isfinite(w).all() or not ((w > 0) & (w <= 1)).all()):
        raise ValueError("Expected bounded FP32 frequency weights for each layer and head.")
    return p, w, file_digest(path)


def install_policy(model, weights):
    for i, layer in enumerate(LAYERS):
        router = model.blocks[layer].attn.sae
        router.score_feature_weights = weights[i].to(device=router.encoder.device)
