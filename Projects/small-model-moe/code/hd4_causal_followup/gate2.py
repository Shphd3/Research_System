"""Audit the finished shuffled run before permitting the ordered handoff stage."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"hd4_lifecycle"))
from analyze import base_inputs, draws, point_cache, summary, tokenizer_groups, weighted, ratio, write_csv

EXP = Path("/data/250010109/MoE_Router/experiments")
OUT = EXP/"1130_hd4_causal_followup"
OLD = EXP/"1127_qwen_hd4_oracle"/"runs/formal/Qwen-HD4-Oracle"
NEW = OUT/"runs/formal/Qwen-HD4-Oracle"
WHEN = (62_652_416,250_000_000,500_000_000)
SHA = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"


def positions(root, budget):
    for f in sorted(root.glob("eval_*.json")):
        j = json.loads(f.read_text())
        if j.get("tokens")==budget and j.get("positions")==2_097_152 and j.get("eval_token_sha256")==SHA:
            path = f.with_name(f.name.replace("eval_", "positions_")).with_suffix(".npz")
            return point_cache(path)
    return None


def training(root, cap):
    found = {}
    with (root/"metrics.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            r = json.loads(line)
            if r["tokens"]>cap:
                break
            found[r["tokens"]] = r
    return found


def load_audit(before,after):
    rows = []
    for t in WHEN:
        common = sorted(k for k in after if k in before and k<=t)[-50:]
        assert len(common)==50 and common[-1]==t
        for layer in range(4,8):
            for d in range(1,5):
                key = (f"layer_{layer}",f"level{d}")
                hists = [np.sum([side[k]["loads"][key[0]][key[1]] for k in common],axis=0)
                         for side in (before,after)]
                p,q = [x/x.sum() for x in hists]
                rows.append(dict(tokens=t,layer=layer,depth=d,updates=50,
                    realized_load_total_variation=float(.5*np.abs(p-q).sum()),
                    original_max_expert_share=float(p.max()),shuffled_max_expert_share=float(q.max())))
    return rows


def stage_two():
    s = json.loads((NEW/"training_completed.json").read_text())
    assert s["tokens"]==WHEN[-1] and s["step"]==1908
    measured = {t:positions(NEW,t) for t in WHEN}
    assert all(x is not None and np.isfinite(x).all() for x in measured.values())
    n0,n1 = training(OLD,WHEN[-1]),training(NEW,WHEN[-1])
    load = load_audit(n0,n1)
    write_csv(OUT/"shuffled_leaf_load_audit.csv",load)
    h = EXP/"1127_qwen_hd4_oracle/references/A0/positions_001908.npz"
    a0 = point_cache(h)
    oracle = positions(OLD,WHEN[-1])
    assert oracle is not None
    y,b,rarity = base_inputs()
    mask = {"overall":np.ones_like(y,dtype=bool),"E16_low":b[:,:,:3].sum(2),
            "rare_content":tokenizer_groups(y,rarity)["rare_content_proxy"]}
    w = draws(1024)
    report = {}
    for m,u in mask.items():
        difference = weighted(w,measured[WHEN[-1]]-oracle,u)
        fraction = ratio(weighted(w,a0-measured[WHEN[-1]],u),weighted(w,a0-oracle,u))
        report[m] = {"shuffled_minus_locked_nll":summary(difference),
                     "fraction_locked_advantage_retained":summary(fraction)}
    load_max = max(r["realized_load_total_variation"] for r in load if r["tokens"]==500_000_000)
    payload = dict(status="measured_and_verified",completed_tokens=500_000_000,
                   paired_500m=report,max_500m_realized_load_total_variation=load_max)
    print(json.dumps(payload,indent=2),flush=True)
    (OUT/"stage2_verified.json").write_text(json.dumps(payload,indent=2)+"\n")


def extension():
    d = OUT/"runs/handoff"
    t = 1_000_000_000+500_000_000//262144*262144
    status = {"target":t,"extend_to_3b":False}
    a,b = positions(d,t),positions(OLD,t)
    if a is None or b is None:
        status["reason"] = "missing paired locked or handoff 1.5B EVAL"
    else:
        y,bins,rare = base_inputs()
        w = draws(1024)
        masks = {"E16_low":bins[:,:,:3].sum(2),"rare_content":tokenizer_groups(y,rare)["rare_content_proxy"]}
        status["paired"] = {k:summary(weighted(w,a-b,m)) for k,m in masks.items()}
        status["extend_to_3b"] = all(v["ci_hi"]<0 for v in status["paired"].values())
    print(json.dumps(status,indent=2),flush=True)
    (OUT/"handoff_extension_gate.json").write_text(json.dumps(status,indent=2)+"\n")
    return status["extend_to_3b"]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("stage2","extension"))
    a = p.parse_args()
    if a.stage=="stage2":
        stage_two()
    else:
        raise SystemExit(0 if extension() else 3)
