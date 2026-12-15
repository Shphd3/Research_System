"""Replay the registered D3 router interventions on a frozen trained A1."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from frozen import KDATA, k1_load, prefix_pairs, put, sha256
from diagnose import d3


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, state = k1_load(args.checkpoint)
    if state["arm"] != "A1":
        raise ValueError("D3 needs the trained context-input route arm")
    val = np.load(KDATA / "val.npy", mmap_mode="r")
    doc = np.load(KDATA / "val_doc_ids.npy", mmap_mode="r")
    cases, manifest = prefix_pairs(val[:, :128], doc[:, :128], 64, suffix=24)
    config = SimpleNamespace(batch=8, device="cuda")
    # FP32 keeps the unchanged residual identical at the doorway to the router.
    d3(model, cases, manifest["anchor_position"], config, nullcontext, args.output)
    put(args.output / "receipt.json", {"checkpoint": str(args.checkpoint),
         "checkpoint_sha256": sha256(args.checkpoint), "state": state, "panel": manifest,
         "data": str(KDATA), "device": torch.cuda.get_device_name(), "precision": "fp32",
         "d3_implementation_sha256": sha256(Path(__file__).resolve().parents[1] / "1211_history_readout_routing/diagnose.py"),
         "script_sha256": sha256(__file__), "completed": True})


if __name__ == "__main__":
    main()
