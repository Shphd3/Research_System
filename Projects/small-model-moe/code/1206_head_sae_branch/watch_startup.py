"""Record the first complete formal evaluation and a subsequent real update."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time

COMPAT = ("/data/250010109/MoE_Router/experiments/20260808_online_spectral_router_30b_v1"
          "/scripts/sco_acp_compat.sh")
TERMINAL = {"FAILED", "SUSPENDED", "STOPPED", "SUCCEEDED", "TERMINATED", "CANCELLED", "CANCELED"}


def load(path):
    if path.is_file():
        return json.loads(path.read_text())
    return None


def rows(path):
    if not path.is_file():
        return []
    with path.open("rb") as data:
        data.seek(0, 2)
        data.seek(max(0, data.tell() - (1 << 17)))
        lines = data.read().decode(errors="replace").splitlines()
    answer = []
    for line in lines:
        try:
            answer.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return answer


def describe(job):
    proc = subprocess.run(["bash", COMPAT, "acp", "jobs", "describe", job,
                           "--workspace-name=share-space", "--format=json"],
                          text=True, capture_output=True, timeout=28,
                          env=dict(os.environ, ACP_COMPAT_PORT=os.getenv("ACP_COMPAT_PORT","18098")))
    if proc.returncode:
        return {"status_query_error": proc.stderr[-300:]}
    obj = json.loads(proc.stdout)
    if not obj.get("state"):
        obj = next((v for v in obj.values() if isinstance(v, dict) and "state" in v), obj)
    return {k: obj.get(k) for k in ("state", "start_time", "create_time", "display_name")}


def observe(root, job, attempt, queue_minutes, run, parent_step):
    logs = root / "receipts"
    watch = logs / f"startup_watch_{attempt}.json"
    trace = logs / f"startup_watch_{attempt}.jsonl"
    coordinate = logs / f"coord_{attempt}"
    t0 = time.monotonic()
    saw_compute = False
    last_query = -1e9
    platform = {}
    while True:
        now = time.monotonic()
        if now - last_query >= 60:
            last_query = now
            try:
                platform = describe(job)
            except (ValueError, subprocess.TimeoutExpired) as e:
                platform = {"status_query_error": str(e)}
        stages = ("detail",) if parent_step is not None else ("fade", "detail")
        last = {stage: rows(root / run / stage / "history.jsonl")[-1:] for stage in stages}
        evals = rows(root / run / "detail/frozen_eval.jsonl")
        rdma = {stage: [load(p) for p in coordinate.glob(f"*/{stage}/rdma-receipt.json")]
                for stage in stages}
        saw_compute |= any(bool(readings) for readings in last.values())
        payload = dict(job_id=job, platform=platform, status="WATCHING",
                       checked_utc=datetime.now(timezone.utc).isoformat(),
                       waiting_minutes=(now - t0) / 60,
                       metrics={stage: values[0] if values else None for stage, values in last.items()},
                       frozen_eval=evals[0] if evals else None, rdma=rdma)
        if evals and last["detail"]:
            e = evals[0]
            d = last["detail"][0]
            step = e["optimizer_step"]
            ck = root / run / "detail/checkpoints" / f"step_{step:08d}"
            manifest = load(ck / "manifest.json")
            if (d["optimizer_step"] > step and d["optimizer_step"] >= (4026 if parent_step is None else parent_step + 10) and
                    e["valid_tokens"] == 2_097_152 and math.isfinite(e["overall_nll"]) and
                    e["lowest_bin_activations"] == 567_585 and math.isfinite(e["lowest_bin_nll"]) and
                    math.isfinite(d["train_lm_loss"]) and manifest and manifest["complete"] and
                    all(any(r["passed"] for r in rdma[s]) for s in stages)):
                payload.update(status="PASS", checkpoint=str(ck))
        state = platform.get("state")
        if state in TERMINAL and payload["status"] != "PASS":
            payload["status"] = state
        if (not saw_compute and state not in TERMINAL and state != "RUNNING" and
                now - t0 >= queue_minutes * 60 and payload["status"] == "WATCHING"):
            payload["status"] = "QUEUED_AFTER_LIMIT"
        tmp = watch.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
        tmp.replace(watch)
        with trace.open("a") as stream:
            stream.write(json.dumps(payload, allow_nan=False) + "\n")
        print(json.dumps({"job": job, "platform": platform, "status": payload["status"],
            "steps": {s: v[0]["optimizer_step"] if v else None for s, v in last.items()},
            "eval": evals[0]["optimizer_step"] if evals else None}), flush=True)
        if payload["status"] != "WATCHING":
            return
        time.sleep(25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--attempt", default="01")
    parser.add_argument("--queue-minutes", type=int, default=40)
    parser.add_argument("--run", default="formal")
    parser.add_argument("--parent-step", type=int)
    args = parser.parse_args()
    observe(args.root, args.job, args.attempt, args.queue_minutes, args.run, args.parent_step)
