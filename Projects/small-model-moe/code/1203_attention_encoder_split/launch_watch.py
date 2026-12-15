"""Read only this E06 allocation and summarize its durable per-arm training state."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path("/data/250010109/MoE_Router/experiments/1203_attention_encoder_split")
REC = ROOT/"receipts"
HELPER = Path("/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py")


def last_json(path, event):
    if not path.exists() or not path.stat().st_size:
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 1_000_000))
        text = f.read().splitlines()
    for line in reversed(text):
        try:
            row = json.loads(line)
            if row.get("event") == event:
                return row
        except (ValueError, UnicodeDecodeError):
            pass
    return None


def platform(workspace, *args):
    p = subprocess.run([sys.executable,str(HELPER),"--workspace",workspace,*args],
                       text=True, capture_output=True, timeout=60)
    if p.returncode:
        raise RuntimeError("ACP query failed: " + (p.stderr or p.stdout).splitlines()[-1][:200])
    return p.stdout


def state():
    submits = []
    for p in sorted(REC.glob("submit-*.json")):
        doc = json.loads(p.read_text())
        if doc.get("status") == "SUBMITTED":
            m = re.search(r"\bpt-[a-z0-9]+\b", doc["raw_output"])
            if m:
                submits.append((m.group(), doc, p))
    if not submits:
        raise SystemExit("No accepted E06 job receipt")
    jobid, receipt, path = submits[-1]
    ws = "share" if receipt["resolved_tuple"]["WORKSPACE"] == "share-space" else "p12"
    live = json.loads(platform(ws, "jobs", "describe", "-o", "json", jobid))
    if live.get("name") != jobid or live.get("display_name") != receipt["job_name"]:
        raise RuntimeError("ACP identity mismatch")
    snap = {k:live.get(k) for k in ("name","display_name","create_time","start_time",
                                      "complete_time","state","workspace_name","scheduling")}
    snap["observed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    snap["submission_receipt"] = str(path)
    hw = REC/"hardware.json"
    snap["devices"] = json.loads(hw.read_text())["devices"] if hw.is_file() else []
    snap["tasks"] = []
    for f in sorted((REC/"tasks").glob("*.json")):
        t = json.loads(f.read_text())
        run = ROOT/"runs"/t["task"]
        progress = last_json(run/"metrics.jsonl", "train")
        validation = last_json(run/"metrics.jsonl", "eval")
        t = {k:t.get(k) for k in ("task","slot","gpu","state","utc_start","utc_end","returncode")}
        t["latest_train"] = progress
        t["latest_validation"] = ({k:validation.get(k) for k in ("step","tokens","metrics","train_seconds","eval_seconds")} if validation else None)
        t["checkpoint"] = {n:(run/n).stat().st_size for n in ("final.pt","latest.pt") if (run/n).is_file()}
        snap["tasks"].append(t)
    by_state = {}
    for t in snap["tasks"]:
        by_state[t["state"]] = by_state.get(t["state"],0)+1
    snap["task_counts"] = by_state
    dest = REC/"latest_platform_training.json"
    tmp = dest.with_name("platform."+str(os.getpid())+".tmp")
    tmp.write_text(json.dumps(snap, ensure_ascii=False, indent=2)+"\n")
    tmp.replace(dest)
    return snap


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--follow", action="store_true")
    options = args.parse_args()
    prior = None
    while True:
        try:
            snap = state()
        except (RuntimeError, subprocess.TimeoutExpired) as err:
            if not options.follow:
                raise
            print(str(err), flush=True)
            time.sleep(25)
            continue
        summary = {k:snap[k] for k in ("name","state","scheduling","observed_utc","task_counts")}
        tag = (snap["state"], tuple(sorted(snap["task_counts"].items())), len(snap["devices"]))
        if prior != tag:
            print(json.dumps(summary,ensure_ascii=False), flush=True)
            if options.follow:
                with (REC/"monitor_transitions.jsonl").open("a") as f:
                    f.write(json.dumps(summary)+"\n")
            prior = tag
        if not options.follow or snap["state"] in ("FAILED","SUCCEEDED","SUSPENDED","STOPPED","CANCELLED","CANCELED"):
            break
        time.sleep(25)
