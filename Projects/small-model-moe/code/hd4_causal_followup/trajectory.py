"""Paired next-token evaluations and publication figures for the two training stages."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from branch import BUDGETS, EXEC, OUT, PRIOR, Q, base_inputs, draws, ratio, summary
from branch import tokenizer_groups, weighted, write_csv
from analyze import point_cache

ORIG = EXEC/"1127_qwen_hd4_oracle"/"runs/formal/Qwen-HD4-Oracle"
SHUFFLED = "HD4-Oracle-ShuffledLeaf"
HANDOFF = "HD4-Handoff-500M"
SCHEDULE = (62_652_416,250_000_000,500_000_000)
COLOR = {"A0":"#176796", Q:"#C84F2F", SHUFFLED:"#7B57A4", HANDOFF:"#187D66"}
EVAL_SHA = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"


def actual_eval(directory):
    result = {}
    for meta in sorted(directory.glob("eval_*.json")):
        j = json.loads(meta.read_text())
        if j.get("eval_token_sha256")!=EVAL_SHA or j.get("positions")!=2_097_152:
            continue
        file = meta.with_name(meta.name.replace("eval_", "positions_")).with_suffix(".npz")
        if file.is_file():
            result[int(j["tokens"])] = file
    return result


def masks():
    y,bins,rare = base_inputs()
    m = {"overall":np.ones_like(y,dtype=bool), "E16_low":bins[:,:,0:3].sum(2),
         "E16_high":bins[:,:,7:].sum(2),
         "rare_content":tokenizer_groups(y,rare)["rare_content_proxy"]}
    m.update({f"E16_D{i+1:02d}":bins[:,:,i] for i in range(10)})
    return m


def refs():
    rows = json.loads((PRIOR/"checkpoints.json").read_text())
    out = {name:{} for name in (Q,"A0")}
    for r in rows:
        if r["model"] in out and r["loss"]:
            out[r["model"]][r["tokens"]] = Path(r["loss"])
    return out


def newest_train(directory,limit):
    f = directory/"metrics.jsonl"
    if not f.is_file():
        return None
    rows = {}
    with f.open() as handle:
        for line in handle:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r["tokens"]
            if t>limit:
                break
            rows[t]=r["loss"]
    if limit not in rows or len(rows)<50:
        return None
    window = sorted(rows)[-50:]
    return float(np.mean([rows[t] for t in window]))


def train_reference():
    f = Path(__file__).resolve().parents[4]/"daily_research_reports/1128/a0_oracle_hd4t/source/1127_hier_teacher_50b/progress_1128/oracle_a0_3b/train.csv"
    with f.open() as h:
        return next(r for r in csv.DictReader(h) if int(r["tokens"])==SCHEDULE[0])


def m2(out):
    directory = out/"runs/formal/Qwen-HD4-Oracle"
    actual = actual_eval(directory)
    bank = refs()
    w = draws(1024)
    results = []
    by_group = masks()
    for budget in SCHEDULE:
        actual_a0 = 262_144_000 if budget==250_000_000 else budget
        paths = {Q:bank[Q].get(budget), "A0":bank["A0"].get(actual_a0), SHUFFLED:actual.get(budget)}
        loss = {name:point_cache(path) for name,path in paths.items() if path}
        for m in paths:
            if m not in loss:
                results.append(dict(model=m,tokens=budget,actual_tokens="",panel="EVAL",
                    stratum="overall",metric="nll",status="No same-token archived EVAL" if m!=SHUFFLED else "Pending",
                    point="",ci_lo="",ci_hi="",comparison=""))
        for group, mask in by_group.items():
            for model,l in loss.items():
                actual_t = actual_a0 if model=="A0" else budget
                results.append(dict(model=model,tokens=budget,actual_tokens=actual_t,panel="EVAL",
                    stratum=group,metric="nll",status="nearby reference budget" if actual_t!=budget else "measured",
                    comparison="",support=int(mask.sum()),**summary(weighted(w,l,mask))))
            if SHUFFLED not in loss:
                continue
            for ref in (Q,"A0"):
                if ref not in loss:
                    continue
                actual_t = actual_a0 if ref=="A0" else budget
                results.append(dict(model=SHUFFLED,tokens=budget,actual_tokens=budget,panel="EVAL",stratum=group,
                    metric="paired_nll_difference",comparison=ref,reference_tokens=actual_t,
                    status="paired positions, nearby budget" if actual_t!=budget else "paired positions and budget",
                    support=int(mask.sum()),**summary(weighted(w,loss[SHUFFLED]-loss[ref],mask))))
            if Q in loss and "A0" in loss:
                a = weighted(w,loss["A0"]-loss[SHUFFLED],mask)
                b = weighted(w,loss["A0"]-loss[Q],mask)
                if np.quantile(b[1:],.025)>0:
                    results.append(dict(model=SHUFFLED,tokens=budget,actual_tokens=budget,panel="EVAL",stratum=group,
                        metric="fraction_oracle_advantage_retained",comparison=f"{Q} and A0",
                        status="paired positions and budget" if actual_a0==budget else "sensitivity with 262M A0 proxy",
                        reference_tokens=actual_a0,support=int(mask.sum()),**summary(ratio(a,b))))
    history = train_reference()
    for model, value in [(Q,float(history["oracle"])),("A0",float(history["a0"])),
                         (SHUFFLED,newest_train(directory,SCHEDULE[0]))]:
        results.append(dict(model=model,tokens=SCHEDULE[0],actual_tokens=SCHEDULE[0],panel="50-step training mean",
            stratum="overall",metric="nll",status="measured" if value is not None else "Pending",
            point=value if value is not None else "",ci_lo="",ci_hi="",comparison=""))
    write_csv(out/"shuffled_leaf_eval.csv",results)
    fig,axes = plt.subplots(1,3,figsize=(9.4,3.4),layout="constrained")
    for ax,group,title in zip(axes,("overall","E16_low","rare_content"),
                             ("Overall","Low-frequency SAE","Rare content tokens")):
        for m in (Q,SHUFFLED,"A0"):
            match = [r for r in results if r["panel"]=="EVAL" and r["model"]==m and
                     r["stratum"]==group and r["metric"]=="nll" and r["point"]!="" and r["tokens"]>=250e6]
            plot(ax,match,m)
        ax.set_title(title)
        ax.set(xlabel="Training tokens",xticks=[250e6,500e6],xticklabels=["250M","500M"])
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Held-out NLL (nat)")
    axes[0].legend(fontsize=7,frameon=False)
    fig.suptitle("Fixed semantic vs. frequency-matched shuffled routing" +
                 (" (treatment pending)" if 500_000_000 not in actual else ""))
    save(fig,out/"fig_causal_1_coldstart_vs_semantics")


def plot(ax,rows,model):
    rows = sorted(rows,key=lambda r:r["tokens"])
    exact = [r for r in rows if r.get("actual_tokens")==r["tokens"]]
    if exact:
        t,v,lo,hi = [[r[k] for r in exact] for k in ("tokens","point","ci_lo","ci_hi")]
        ax.plot(t,v,"o-",label=model,color=COLOR[model],ms=4)
        ax.vlines(t,lo,hi,lw=1,color=COLOR[model])
    for r in rows:
        if r not in exact:
            ax.vlines(r["tokens"],r["ci_lo"],r["ci_hi"],color=COLOR[model],lw=1)
            note = "262M A0 proxy" if model=="A0" else f"{r['actual_tokens']/1e6:.1f}M observation"
            ax.scatter(r["tokens"],r["point"],facecolors="white",edgecolors=COLOR[model],label=note)


def save(fig,path):
    fig.savefig(path.with_suffix(".png"),dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def m3(out):
    directory = out/"runs/handoff"
    bank = refs()
    treatment = actual_eval(directory)
    cutover = actual_eval(directory/"cutover_eval")
    treatment.update({t:p for t,p in cutover.items() if t not in treatment})
    # Observation milestones never modify the original partial-update schedule.
    display = {500_000_000:500_000_000,
               500_000_000+250_000_000//262144*262144:750_000_000,
               1_000_000_000:1_000_000_000,
               1_000_000_000+500_000_000//262144*262144:1_500_000_000,
               3_000_000_000:3_000_000_000}
    rows = []
    w = draws(1024)
    by_group = masks()
    for actual_t,t in display.items():
        study = {"A0":bank["A0"].get(actual_t),Q:bank[Q].get(actual_t),
                 HANDOFF:treatment.get(actual_t)}
        loss = {name:point_cache(path) for name,path in study.items() if path}
        for model in study:
            if model not in loss:
                rows.append(dict(model=model,tokens=t,actual_tokens=actual_t,stratum="overall",
                    metric="nll",status="pending" if model==HANDOFF else "no paired archived measurement",
                    comparison="",point="",ci_lo="",ci_hi=""))
        for group, mask in by_group.items():
            for model,l in loss.items():
                rows.append(dict(model=model,tokens=t,actual_tokens=actual_t,
                    stratum=group,metric="nll",status="measured",comparison="",**summary(weighted(w,l,mask))))
                if "A0" in loss:
                    rows.append(dict(model=model,tokens=t,actual_tokens=actual_t,
                        stratum=group,metric="delta_vs_a0",status="measured",comparison="A0",
                        **summary(weighted(w,l-loss["A0"],mask))))
                if model==HANDOFF and Q in loss:
                    rows.append(dict(model=model,tokens=t,actual_tokens=actual_t,
                        stratum=group,metric="delta_vs_locked",status="measured",comparison=Q,
                        **summary(weighted(w,l-loss[Q],mask))))
        archive = directory/f"monitor_{actual_t}.npz"
        if archive.is_file():
            with np.load(archive) as f:
                for key in f.files:
                    if key.startswith("L") and not key.endswith("_ids"):
                        rows.append(dict(model=HANDOFF,tokens=t,actual_tokens=actual_t,
                            stratum="shared 96-sequence probe",metric=key,
                            status="measured",comparison="",**summary(f[key])))
    with (PRIOR/"internal_pathologies_traj.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"]==Q and r["layer"]=="7" and r["metric"]=="root_contribution_energy_share" and not r["comparison"] and int(r["tokens"]) in BUDGETS:
                rows.append(dict(model=Q,tokens=int(r["tokens"]),actual_tokens=int(r["tokens"]),
                    stratum="shared 96-sequence probe",metric="L7_root_write_energy_ratio",
                    status="measured",comparison="",**{k:float(r[k]) for k in ("point","ci_lo","ci_hi")}))
    write_csv(out/"handoff_trajectory.csv",rows)
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.4),layout="constrained")
    for ax,metric,slice_,ylabel in zip(axes,("delta_vs_a0","L7_root_write_energy_ratio"),
            ("E16_low","shared 96-sequence probe"),
            ("Low-frequency SAE NLL − A0 (nat)","L7 root share of write energy")):
        for model in (Q,HANDOFF,"A0"):
            match = [r for r in rows if r["model"]==model and r["metric"]==metric and
                     r["stratum"]==slice_ and r["point"]!=""]
            plot(ax,match,model)
        ax.set(xlabel="Training tokens",ylabel=ylabel,xticks=[5e8,1e9,1.5e9,3e9],
               xticklabels=["500M","1B","1.5B","3B"])
        ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=7,frameon=False)
    axes[1].text(.02,.03,"A0 has no tree root.",transform=axes[1].transAxes,fontsize=7)
    fig.suptitle("Student router handoff at 500M"+(" (treatment pending)" if not treatment else ""))
    save(fig,out/"fig_causal_2_handoff_root_and_nll")


def main():
    p = ArgumentParser()
    p.add_argument("--mode",choices=["shuffled","handoff","all"],required=True)
    p.add_argument("--out",type=Path,default=OUT)
    a = p.parse_args()
    if a.mode in ("shuffled","all"):
        m2(a.out)
    if a.mode in ("handoff","all"):
        m3(a.out)


if __name__=="__main__":
    main()
