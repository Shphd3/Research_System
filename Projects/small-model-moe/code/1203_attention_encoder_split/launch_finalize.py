"""Validate the E06 terminal per-model checkpoints and compute physical-file fingerprints."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import torch

from launch_workers import ROOT, PLAN, RECEIPTS, atomic, sha, utc


def certify(entry):
    arm, seed = entry["arm"], entry["seed"]
    r = ROOT/"runs"/f"{arm}_s{seed}"
    weights = r/"final.pt"
    result = json.loads((r/"result.json").read_text())
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)
    assert state["step"] == result["updates"] == 512 and state["tokens"] == result["tokens"] == 1048576
    assert state["args"] == result["args"] and state["data"] == result["data"]
    assert state["args"]["arm"] == arm and state["args"]["seed"] == seed
    assert state["torch_rng"] is not None and state["cuda_rng"] is not None
    assert len(state["model"]) and len(state["optimizer"]["state"])
    rows = [json.loads(l) for l in (r/"metrics.jsonl").read_text().splitlines()]
    train = [x for x in rows if x["event"] == "train"]
    ev = [x for x in rows if x["event"] == "eval"]
    assert len(train) == 512 and len(ev) == 9
    assert [x["step"] for x in train] == list(range(1,513))
    assert [x["step"] for x in ev] == list(range(0,513,64))
    assert all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) for v in train)
    assert all(v["metrics"]["all"]["count"] == 131072 and v["metrics"]["tail"]["count"] == 14139 for v in ev)
    assert all(math.isfinite(v["metrics"]["all"]["nll"]) and math.isfinite(v["metrics"]["tail"]["nll"]) for v in ev)
    assert list((r/"tensorboard").glob("events*"))
    return dict(arm=arm,seed=seed,device=result["device_name"],steps=512,tokens=1048576,
                checkpoint_path=str(weights),bytes=weights.stat().st_size,weights_sha256=sha(weights),
                model_state_keys=len(state["model"]),optimizer_states=len(state["optimizer"]["state"]),
                first_loss=train[0]["loss"],last_loss=train[-1]["loss"],metrics_sha256=sha(r/"metrics.jsonl"),
                result_sha256=sha(r/"result.json"),train_prefix_sha256=result["data"]["train_prefix_le_u32_sha256"],
                eval_sha256=result["data"]["val_selected_le_u32_sha256"],train_order_sha256=result["data"]["train_order_sha256"],
                finite_training_updates=len(train),exact_eval_milestones=len(ev))


def main():
    jobs = json.loads(PLAN.read_text())["runs"]
    with ThreadPoolExecutor(2) as pool:
        checked = list(pool.map(certify,jobs))
    assert len(checked) == 39
    assert len({r["train_prefix_sha256"] for r in checked}) == len({r["eval_sha256"] for r in checked}) == 1
    for s in (17,29,43):
        assert len({r["train_order_sha256"] for r in checked if r["seed"] == s}) == 1
    assert len({r["train_order_sha256"] for r in checked}) == 3
    atomic(RECEIPTS/"checkpoint_manifest.json", {"utc":utc(),"state":"PASS","count":len(checked),
           "aggregate_targets":sum(r["tokens"] for r in checked),
           "aggregate_checkpoint_bytes":sum(r["bytes"] for r in checked),"checkpoints":checked})


if __name__ == "__main__":
    main()
