#!/usr/bin/env python3
"""Measure the parameter energy of the requested Round 1 spectral cuts."""

import argparse
import csv
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch


SELECTED_LAYERS = {
    "model_qwen3_0p6b_base_official_a5": range(9, 19),
    "model_qwen35_2b_base": (7, 11, 15, 19),
}
PROJECTIONS = ("q", "k", "v", "o")
CUT_PERCENTAGES = (5, 10, 20)


def projection_rows(asset, device):
    root = Path(asset["path"]).parent
    cfg = json.loads((root / "config.json").read_text())
    hybrid = cfg["model_type"] == "qwen3_5"
    text_cfg = cfg["text_config"] if hybrid else cfg
    prefix = "model.language_model" if hybrid else "model"
    with safe_open(asset["path"], framework="pt", device="cpu") as archive:
        for layer in SELECTED_LAYERS[asset["asset_id"]]:
            if hybrid and text_cfg["layer_types"][layer] != "full_attention":
                raise ValueError(f"Layer {layer} does not have full attention")
            for projection in PROJECTIONS:
                key = f"{prefix}.layers.{layer}.self_attn.{projection}_proj.weight"
                weight = archive.get_tensor(key)
                if hybrid and projection == "q":
                    # Each head stores the query rows followed by its output gate rows.
                    head_count = text_cfg["num_attention_heads"]
                    head_dim = text_cfg["head_dim"]
                    width = text_cfg["hidden_size"]
                    weight = weight.reshape(head_count, 2, head_dim, width)[:, 0]
                    weight = weight.reshape(head_count * head_dim, width)
                matrix = weight.to(device=device, dtype=torch.float64)
                driver = "gesvd" if device == "cuda" else None
                singular_values = torch.linalg.svdvals(matrix, driver=driver)
                energy = singular_values.square()
                total = energy.sum().item()
                frobenius_sq = matrix.square().sum().item()
                relative_error = abs(total - frobenius_sq) / frobenius_sq
                if not math.isfinite(relative_error) or relative_error > 1e-9:
                    raise ArithmeticError(f"SVD energy check failed for {key}: {relative_error}")
                for percentage in CUT_PERCENTAGES:
                    rank = math.ceil(percentage * energy.numel() / 100)
                    top_share = energy[:rank].sum().item() / total
                    yield {
                        "asset_id": asset["asset_id"],
                        "weights_sha256": asset["sha256"],
                        "layer_zero_based": layer,
                        "projection": f"W_{projection.upper()}",
                        "out_features": matrix.shape[0],
                        "in_features": matrix.shape[1],
                        "top_percent": percentage,
                        "retained_rank": rank,
                        "top_energy_share": top_share,
                        "remaining_energy_share": 1 - top_share,
                        "frobenius_energy_relative_error": relative_error,
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    manifest = json.loads(args.weights_manifest.read_text())
    selected = {
        row["asset_id"]: row for row in manifest["files"]
        if row["asset_id"] in SELECTED_LAYERS and row["path"].endswith(".safetensors")
    }
    if selected.keys() != SELECTED_LAYERS.keys():
        parser.error("The manifest needs both audited model weight files")
    with torch.inference_mode():
        rows = [
            row for name in SELECTED_LAYERS
            for row in projection_rows(selected[name], args.device)
        ]
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} parameter-spectrum rows saved to {args.output}")


if __name__ == "__main__":
    main()
