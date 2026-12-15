"""Observe the scheduled retry through the first full EVAL and a later update."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk")
SCO = Path("/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py")
TERMINAL = {"FAILED", "SUSPENDED", "STOPPED", "SUCCEEDED", "TERMINATED", "CANCELED", "CANCELLED"}


def read(path):
    if path.is_file():
        return json.loads(path.read_text())


def snapshot(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def observe(job, out, attempt):
    root = ROOT / "receipts"
    log = root / f"startup_watch_{attempt}.jsonl"
    receipt = root / f"startup_watch_{attempt}.json"
    state = None
    last_query = -120.
    while True:
        now = time.monotonic()
        if now - last_query >= 75:
            last_query = now
            try:
                raw = subprocess.check_output(
                    [sys.executable, str(SCO), "--workspace", "share", "jobs", "describe", job, "-o", "json"],
                    text=True, timeout=22)
                value = json.loads(raw)
                state = {k: value.get(k) for k in ("state", "create_time", "start_time", "display_name")}
                state["checked_at"] = datetime.now(timezone.utc).isoformat()
            except (subprocess.SubprocessError, ValueError):
                state = None
        train = read(out / "run_status.json")
        evaluation = read(out / "first_eval_receipt.json")
        rdma = [read(p) for p in (root / f"coord_{attempt}").glob("*/rdma-receipt.json")]
        current = dict(job_id=job, checked_at=datetime.now(timezone.utc).isoformat(), platform=state,
                       step=(train or {}).get("step"), training_tokens_seen=(train or {}).get("training_tokens_seen"),
                       train_nll=(train or {}).get("train_nll"), grad_norm=(train or {}).get("grad_norm"),
                       tokens_per_second=(train or {}).get("tokens_per_second"),
                       peak_reserved_gib=(train or {}).get("peak_reserved_gib"), eval_pass=False,
                       cross_node_rdma=any(item["passed"] for item in rdma), status="WATCHING")
        if evaluation and evaluation["status"] == "PASS" and current["step"] and current["step"] > evaluation["step"]:
            val = evaluation["validation"]
            if (current["cross_node_rdma"] and Path(evaluation["checkpoint"]).is_file()
                    and val["valid_tokens"] == 2097152 and math.isfinite(val["lm_loss"])
                    and current["train_nll"] is not None and math.isfinite(current["train_nll"])):
                current.update(eval_pass=True, status="PASS", evaluation=evaluation)
        if state and state["state"] in TERMINAL and not current["eval_pass"]:
            current["status"] = state["state"]
        snapshot(receipt, current)
        with log.open("a") as stream:
            stream.write(json.dumps(current) + "\n")
        print(json.dumps(current), flush=True)
        if current["status"] != "WATCHING":
            return
        time.sleep(25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    observe(args.job, args.out, args.attempt)
