#!/usr/bin/env python3
"""Run native-forward and per-example-gradient qualification on the actual checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch

from runtime import FrozenLM, QueryReplay, gradient_rows, make_batch


def qualify(model, layer, rows, pad_id):
    batch = make_batch(rows, pad_id)
    with torch.no_grad():
        before = model.losses(batch)
        capture = QueryReplay("capture")
        capture.batch = batch
        with model.attention(layer, capture):
            native = model.losses(batch)
        replay = QueryReplay("full")
        replay.batch = batch
        with model.attention(layer, replay):
            comparison = model.losses(batch)
    gradients, _, error = gradient_rows(model, layer, batch, verify=True)
    with torch.no_grad(), model.displacement(layer, torch.zeros_like(gradients[0])):
        restored = model.losses(batch)
    limits = {"native": 1e-5, "replay": 0.05, "grad": 0.02, "zero": 1e-5}
    checks = {
        "native_passthrough_max_nll_error": float((native - before).abs().max()),
        "explicit_replay_max_nll_error": float((comparison - native).abs().max()),
        "grad_vs_autograd_relative_error_q_k_v": error,
        "zero_delta_max_nll_error": float((restored - before).abs().max()),
        "q_and_k_shapes": [list(x.shape) for x in capture.data],
        "target_nll": before.tolist(),
        "joint_parameter_dimension": gradients.shape[1],
        "gradient_norms": gradients.norm(dim=1).tolist(),
        "limits": limits,
    }
    checks["pass"] = (
        bool(torch.isfinite(gradients).all() and gradients.norm() > 0)
        and checks["native_passthrough_max_nll_error"] <= limits["native"]
        and checks["explicit_replay_max_nll_error"] <= limits["replay"]
        and max(error) <= limits["grad"]
        and checks["zero_delta_max_nll_error"] <= limits["zero"]
    )
    return checks


def synthetic_rows():
    return [
        dict(ids=[785, 2701, 374, 264, 3031, 13, 32, 25], query=7,
             evidence=[4], distractor=[1], target_id=3031, distractor_id=2701),
        dict(ids=[785, 952, 315, 264, 2800, 25], query=5,
             evidence=[3, 4], distractor=[1], target_id=2800, distractor_id=952),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    model = FrozenLM(config, config["checkpoints"][args.model])
    checks = {
        str(layer): qualify(model, layer, synthetic_rows(), 151643)
        for layer in model.spec["layers"]
    }
    report = {
        "model": args.model, "asset": model.spec["asset"], "layers": checks,
        "pid": os.getpid(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    (args.out / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not all(check["pass"] for check in checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
