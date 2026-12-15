"""Inspect only the four registered replacement allocations and E06 training receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

from launch_workers import RECEIPTS, ROOT, atomic, utc
from launch_watch import platform, last_json

S = RECEIPTS/"single"
TERMINAL = {"SUCCEEDED","FAILED","SUSPENDED","STOPPED","CANCELLED","CANCELED"}


def read_lane(slot):
    summary = {"slot":slot}
    accepted = []
    for p in sorted(S.glob(f"submit-attn-encoder-e06-slot{slot}*-full-*.json")):
        r = json.loads(p.read_text())
        if r.get("status")=="SUBMITTED":
            accepted.append((p,r))
    if not accepted:
        return dict(summary, state="UNSUBMITTED")
    path,r = accepted[-1]
    job = re.search(r"\bpt-[a-z0-9]+\b",r["raw_output"]).group()
    summary.update(job=job,receipt=str(path))
    d=json.loads(platform("share","jobs","describe","-o","json",job))
    if d["display_name"]!=r["job_name"] or d["name"]!=job:
        raise RuntimeError(f"Job identity mismatch {job}")
    summary.update({k:d.get(k) for k in ("state","create_time","update_time","start_time","complete_time")})
    hw=S/f"hardware_slot{slot}.json"
    summary["hardware"]=json.loads(hw.read_text()) if hw.exists() else None
    cp=S/f"complete_slot{slot}.json"
    summary["complete_receipt"]=json.loads(cp.read_text()) if cp.exists() else None
    return summary


def collect():
    with ThreadPoolExecutor(4) as pool:
        jobs=list(pool.map(read_lane,range(4)))
    tasks=[]
    for f in sorted((RECEIPTS/"tasks").glob("*.json")):
        row=json.loads(f.read_text())
        t={k:row.get(k) for k in ("task","state","slot","gpu","utc_start","utc_end")}
        r=ROOT/"runs"/t["task"]
        t["latest_train"]=last_json(r/"metrics.jsonl","train")
        e=last_json(r/"metrics.jsonl","eval")
        t["latest_eval"]={k:e.get(k) for k in ("step","tokens","metrics")} if e else None
        t["checkpoint_bytes"]={n:(r/n).stat().st_size for n in ("latest.pt","final.pt") if (r/n).exists()}
        tasks.append(t)
    d=dict(utc=utc(),suspended_original=json.loads((S/"original_suspended.json").read_text())["original_id"],
           lanes=jobs,tasks=tasks)
    atomic(S/"latest_snapshot.json",d)
    return d


def follow():
    last_key=None
    while True:
        try:
            snap=collect()
        except Exception as err:
            print(type(err).__name__,str(err)[:200],flush=True);time.sleep(20);continue
        states=[j["state"] for j in snap["lanes"]]
        summary={"utc":snap["utc"],"states":states,"devices":len({j["hardware"]["uuid"] for j in snap["lanes"] if j["hardware"]}),
                 "completed":sum(t["state"]=="SUCCEEDED" for t in snap["tasks"]),
                 "failed":sum(t["state"]=="FAILED" for t in snap["tasks"]),
                 "running":sum(t["state"]=="RUNNING" for t in snap["tasks"])}
        key=tuple(states)+(summary["devices"],summary["completed"],summary["failed"],summary["running"])
        if key!=last_key:
            print(json.dumps(summary),flush=True)
            with (S/"transitions.jsonl").open("a") as f:f.write(json.dumps(summary)+"\n")
            last_key=key
        if all(v in TERMINAL for v in states):break
        time.sleep(15)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--follow",action="store_true");a=p.parse_args()
    if a.follow:follow()
    else:print(json.dumps(collect()))
