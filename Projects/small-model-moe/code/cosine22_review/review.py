"""Measured expert-use heatmap and paired E16 heldout comparison for Cosine22+KD."""
import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"hd4_lifecycle"))
from analyze import base_inputs, draws, point_cache, summary, weighted, write_csv
from inputs import EXP, TOK_SHA

COS = "Cosine22+KD"
A0 = "A0"
ORACLE = "HD4-Oracle"
NARROW = "Narrow896"
SD = "SD-MoE B"
TREE = "HD4-T"
SHUFFLE = "ShuffledLeaf"
HANDOFF = "Handoff (cutover)"
ORDER = (COS,A0,ORACLE,NARROW,SD,TREE,SHUFFLE)
T500, T1B, T3B = (500_000_000,1_000_000_000,3_000_000_000)
OUT = EXP/"1130_cosine22_distill/cosine22_review"
A0_TRAIN = EXP/"20261031_dense_order_aligned_moe_baseline/runs/formal"
A0_REF = EXP/"1125_sd_moe/runs-14-2x2/A0"
A0_500 = EXP/"1127_qwen_hd4_oracle/references/A0"
B = EXP/"1125_sd_moe/runs-14-2x2/B"
COMPARATORS = {
    COS:EXP/"1130_cosine22_distill/runs/formal",
    A0:A0_TRAIN,
    ORACLE:EXP/"1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle",
    NARROW:EXP/"1129_narrow896_shared_fine/runs/formal",
    SD:B,
    TREE:EXP/"1113_hd4/variants/e16_v2/runs/HD4_T/formal",
    SHUFFLE:EXP/"1130_hd4_causal_followup/runs/formal/Qwen-HD4-Oracle",
    HANDOFF:EXP/"1130_hd4_causal_followup/runs/handoff/cutover_eval",
}
GROUPS = {"overall":None,"low":(0,3),"middle":(3,7),"high":(7,10)}
STEP = {T500:1908,T1B:3816,T3B:11446}


def load_plan():
    out = {}
    for model in ORDER:
        for budget in (T500,T1B,T3B):
            if model == SHUFFLE and budget != T500:
                continue
            path = COMPARATORS[model]
            actual = budget
            if model == SD and budget == T500:
                actual = 524_117_248
            if model == SD and budget == T3B:
                path = B/"spot-4x5090"
            if model == TREE:
                actual = {T500:524_288_000,T1B:1_000_341_504,T3B:3_000_500_224}[budget]
            out[model,budget] = actual,path/"metrics.jsonl"
    return out


def positions_and_meta():
    inputs = {}
    for (model,budget),(training_tokens,folder) in load_plan().items():
        path = folder.parent
        step = STEP[budget]
        if model == A0:
            path = A0_500 if budget == T500 else A0_REF
        if model in (SD,TREE) and budget == T500:
            step = 2000
        f = path/f"positions_{step:06d}.npz"
        inputs[model,budget] = (training_tokens,f)
    inputs[HANDOFF,T500] = (T500,COMPARATORS[HANDOFF]/"positions_001908.npz")
    return inputs


def evaluate():
    _, bins, _ = base_inputs()
    masks = {group: np.ones(bins.shape[:2],dtype=bool) if span is None else
             bins[...,span[0]:span[1]].sum(2) for group,span in GROUPS.items()}
    masks.update({f"D{i+1:02d}":bins[...,i] for i in range(10)})
    support = {k:int(v.sum()) for k,v in masks.items()}
    w = draws(1024)
    means, paired, banks = [], [], {}
    for (model,t),(actual,path) in positions_and_meta().items():
        if not path.is_file():
            if model == HANDOFF:
                continue
            raise FileNotFoundError(path)
        meta = json.loads(path.with_name(path.name.replace("positions_","eval_")).with_suffix(".json").read_text())
        if model != TREE:
            if meta["eval_token_sha256"] != TOK_SHA or meta["tokens"] != actual:
                raise ValueError(f"Unexpected token panel/budget for {path}")
        else:
            # The legacy replay has no SHA in its JSON, but the exact script
            # reads the same EVAL_tokens.npy and includes sorted sequence IDs.
            with np.load(path) as arr:
                np.testing.assert_array_equal(arr["seq_ids"],np.arange(1024))
        loss = point_cache(path)
        banks[model,t] = {k:weighted(w,loss,m) for k,m in masks.items()}
        for k, stat in banks[model,t].items():
            means.append(dict(model=model,budget=t,tokens=actual,stratum=k,support=support[k],
                              sequences=1024,**summary(stat),path=str(path)))
    for (other,t),(actual,path) in positions_and_meta().items():
        if other == COS or (other,t) not in banks:
            continue
        key = dict(model=COS,reference=other,budget=t,reference_tokens=actual,
                   alignment="exact" if actual==t else "nearby",sequences=1024)
        contrast = {}
        for k, stat in banks[COS,t].items():
            contrast[k] = stat-banks[other,t][k]
            paired.append(dict(**key,stratum=k,support=support[k],**summary(contrast[k])))
        paired.append(dict(**key,stratum="low_minus_high_gap",support="",
                           **summary(contrast["low"]-contrast["high"])))
    return means,paired


def coordinates(row):
    return int(row.get("tokens_seen",row.get("tokens"))), int(row.get("optimizer_step",row.get("step")))


def training_windows(path, targets):
    windows, last = {}, deque(maxlen=50)
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            tokens,_ = coordinates(r)
            if tokens>max(targets):
                break
            last.append(r)
            if tokens in targets:
                if len(last)!=50:
                    raise ValueError(f"Fewer than 50 steps preceding {tokens} in {path}")
                steps = [coordinates(x)[1] for x in last]
                if steps!=list(range(steps[-1]-49,steps[-1]+1)):
                    raise ValueError(f"Discontinuous window at {tokens}, {path}")
                windows[tokens] = list(last)
    if windows.keys()!=set(targets):
        raise ValueError(f"Unmatched training budgets {set(targets)-windows.keys()} in {path}")
    return windows


def layer_pools(model,row,layer):
    if "layers" in row:
        v = np.asarray(row["layers"][layer]["expert_counts"])
        if model == NARROW and layer >= 4:
            return {"coarse":v[:4],"fine":v[4:]}
        return {"routed":v}
    source = row.get("loads",row.get("shallow_load"))
    if layer < 4:
        c = source[f"layer_{layer}"]
        return {"routed":np.asarray(c.get("router",c.get("expert_counts")))}
    if model == TREE:
        pairs = np.asarray(row["deep_counts"][layer-4])
        return {f"depth_{i+1}": pairs[start:end].ravel()
                for i,(start,end) in enumerate(((0,1),(1,3),(3,7),(7,15)))}
    return {f"depth_{i+1}":np.asarray(source[f"layer_{layer}"][f"level{i+1}"])
            for i in range(4)}


def shared(model,layer):
    return layer>=4 and model in (COS,ORACLE,SD,TREE,SHUFFLE)


def utilization():
    by_file = {}
    for actual,f in load_plan().values():
        by_file.setdefault(f,[]).append(actual)
    cache = {p:training_windows(p,t) for p,t in by_file.items()}
    rows, diagnostics = [], []
    for (model,budget),(actual,path) in load_plan().items():
        sample = cache[path][actual]
        token_count = actual - coordinates(sample[0])[0]
        token_count += int(sample[0].get("effective_tokens_per_update",
                                         sample[0].get("step_tokens",262_144)))
        end_step = coordinates(sample[-1])[1]
        for layer in range(8):
            instances = [layer_pools(model,r,layer) for r in sample]
            for name in instances[0]:
                c = np.stack([r[name] for r in instances])
                total = c.sum(0)
                routed_k, rem = divmod(int(total.sum()),token_count)
                if rem or routed_k < 1 or routed_k > len(total) or np.any(total>token_count):
                    raise ValueError(f"Invalid training dispatch denominator: {model}/{actual}/{layer}/{name}")
                share = total/total.sum()
                normalized = share*len(total)
                entropy = -(share[share>0]*np.log(share[share>0])).sum()
                ctx = dict(model=model,budget=budget,tokens=actual,layer=layer,pool=name,
                           training_window_tokens=token_count,last_training_step=end_step,updates=50,
                           pool_size=len(total),top_k=routed_k,training_log=str(path))
                for expert, assignments in enumerate(total):
                    rows.append(dict(**ctx,expert=expert,assignments=int(assignments),
                                     usage_fraction=float(assignments/token_count),
                                     slot_share=float(share[expert]),over_uniform=float(normalized[expert])))
                diag = dict(**ctx,neff=float(np.exp(entropy)),load_cv=float(share.std()/share.mean()),
                            minimum_usage=float(total.min()/token_count),maximum_usage=float(total.max()/token_count))
                if model == COS and layer>=4:
                    reports = [r["layers"][layer] for r in sample]
                    largest = 0.
                    for rec, cnt in zip(reports,c):
                        expected = .001*np.sign(rec["target_assignments_per_expert"]-cnt)
                        actual_delta = np.asarray(rec["bias_next"])-np.asarray(rec["bias_used"])
                        largest = max(largest,float(np.abs(expected-actual_delta).max()))
                    if largest>=2e-6:
                        raise ValueError(f"Cosine bias update differs from signed count rule: {largest}")
                    diag.update(bias_updates=reports[-1]["bias_updates"],
                                max_bias_rule_error=largest,
                                bias_min=min(reports[-1]["bias_next"]),bias_max=max(reports[-1]["bias_next"]),
                                median_single_update_cv=float(np.median([r["load_cv"] for r in reports])))
                diagnostics.append(diag)
            if shared(model,layer):
                rows.append(dict(**(ctx|dict(pool="shared",pool_size=1,top_k=1)),
                                 expert="shared",assignments=token_count,usage_fraction=1,
                                 slot_share=1,over_uniform=1))
    return rows,diagnostics


def heatmap(out, rows):
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.labelcolor":"#24354A"})
    norm = TwoSlopeNorm(vmin=.25,vcenter=1,vmax=2)
    cmap = plt.get_cmap("RdBu_r")
    fig, axes = plt.subplots(1,2,figsize=(15.0,9.1))
    for axis, budget in zip(axes,(T500,T3B)):
        mat = np.full((len(ORDER)*5-1,22),np.nan)
        percentage = np.full_like(mat,np.nan)
        names = []
        for mi, model in enumerate(ORDER):
            subset = [r for r in rows if r["model"]==model and r["budget"]==budget]
            obs = f'{subset[0]["tokens"]/1e6:.0f}M' if subset else "no run"
            if subset and subset[0]["tokens"] == T3B:
                obs = "3B"
            if subset and subset[0]["tokens"] == 3_000_500_224:
                obs = "3.001B"
            names.append(f"{model}  ({obs})")
            for layer in range(4,8):
                x = [r for r in subset if r["layer"]==layer and r["pool"] in
                     ("routed","depth_4","coarse","fine")]
                for col, row in enumerate(x):
                    mat[mi*5+layer-4,col]=row["over_uniform"]
                    percentage[mi*5+layer-4,col]=100*row["usage_fraction"]
        shown=axis.imshow(mat,aspect="auto",cmap=cmap,norm=norm,interpolation="nearest")
        axis.set_facecolor("#F0F2F4")
        axis.set_xticks(range(22),labels=[f"{i:02d}" for i in range(22)],fontsize=7)
        axis.set_yticks([5*i+1.5 for i in range(len(ORDER))],labels=names,fontsize=8)
        axis.tick_params(length=0)
        for i, model in enumerate(ORDER):
            for row in range(4):
                if not (model==SHUFFLE and budget==T3B):
                    axis.text(-.9,i*5+row,f"L{row+4}",va="center",ha="right",fontsize=6.3,color="#687887")
            if model == NARROW:
                axis.add_patch(Rectangle((-.5,i*5-.5),4,4,fill=False,edgecolor="#697A91",lw=.9))
            if i<len(ORDER)-1:
                axis.axhspan(i*5+3.5,i*5+4.5,color="white")
        for (i,j), val in np.ndenumerate(percentage):
            if np.isfinite(val):
                z = norm(mat[i,j])
                axis.text(j,i,f"{val:.1f}",ha="center",va="center",fontsize=5.35,
                          color="white" if z<=.15 or z>=.81 else "#102032")
        axis.set_title("Near 500M tokens" if budget==T500 else "Near 3B tokens",fontweight="bold")
        axis.set_xlabel("Routed expert / tree leaf index")
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.129,right=.903,top=.88,bottom=.14,wspace=.33)
    cax=fig.add_axes([.923,.27,.012,.51])
    bar=fig.colorbar(shown,cax=cax,ticks=[.25,.5,1,1.5,2],extend="both")
    bar.set_label("Observed / uniform usage within pool")
    fig.text(.129,.959,"How often is each expert selected?",fontsize=18,fontweight="bold",color="#24354A")
    fig.text(.129,.926,"Deep layers · Last 50 training updates · Cell text is percent of valid tokens",
             fontsize=10,color="#4B5D73")
    fig.text(.129,.069,"Tree rows show leaves. Always-on shared/root experts receive 100% of tokens and appear in the CSV.",fontsize=8)
    fig.text(.129,.044,"Narrow896: the outlined first four columns are its coarse pool. Gray cells indicate absent slots or checkpoints.",fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(out/f"expert_usage_heatmap.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",default=OUT,type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    means, paired = evaluate()
    rows, diag = utilization()
    write_csv(out/"eval_frequency_nll.csv",means)
    write_csv(out/"cosine22_paired_gaps.csv",paired)
    write_csv(out/"expert_usage.csv",rows)
    write_csv(out/"expert_balance_summary.csv",diag)
    heatmap(out,rows)
    status = dict(snapshot=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                  training_updates=50,bootstrap_draws=1000,
                  verified_eval_points=len({(r["model"],r["tokens"]) for r in means}))
    (out/"snapshot.json").write_text(json.dumps(status,indent=2)+"\n")


if __name__=="__main__":
    main()
