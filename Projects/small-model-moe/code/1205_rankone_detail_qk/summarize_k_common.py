"""Summarize matched corpus loss and paired retrieval outputs."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def ci(vector):
    return np.quantile(vector, [.025,.975]).tolist()


def retrieval(out):
    with (out/"retrieval.csv").open() as f:
        rows = list(csv.DictReader(f))
    sources = {}
    for row in rows:
        components = {k: float(row[k]) for k in ("gold_mass","wrong_mass","gold_name_mass",
                                                "wrong_name_mass","score_margin","answer_margin","answer_nll")}
        components["edge_margin"] = components["gold_mass"]-components["wrong_mass"]
        components["name_margin"] = components["gold_name_mass"]-components["wrong_name_mass"]
        components["answer_correct"] = float(components["answer_margin"] > 0)
        sources[row["layer"],row["pair"],row["side"],row["condition"]] = components
    pair_ids = sorted({r["pair"] for r in rows})
    rng = np.random.default_rng(17)
    draws = rng.multinomial(len(pair_ids), np.full(len(pair_ids),1/len(pair_ids)), 2000)
    layers = sorted({r["layer"] for r in rows})
    sides = {p:sorted({r["side"] for r in rows if r["pair"]==p}) for p in pair_ids}
    output = {}
    for layer in ["all"] + layers:
        output[layer] = dict()
        data = {}
        eligible_layers = layers if layer=="all" else [layer]
        for cond in sorted({r["condition"] for r in rows}):
            vals = defaultdict(list)
            for pair in pair_ids:
                for key in components:
                    vals[key].append(np.mean([sources[l,pair,s,cond][key] for l in eligible_layers for s in sides[pair]]))
                if len(sides[pair]) == 2:
                    vals["both_correct"].append(float(all(sources[layers[0],pair,s,cond]["answer_correct"] for s in sides[pair])))
            data[cond] = {key:np.array(v) for key,v in vals.items()}
        data["random_mean"] = {k:np.mean([data[c][k] for c in data if c.startswith("random")],axis=0)
                               for k in data["residual"]}
        for c,v in data.items():
            output[layer][c] = {key:dict(level=float(value.mean()), delta_vs_residual=float((value-data["residual"][key]).mean()),
                                      ci95_delta_vs_residual=ci((draws@(value-data["residual"][key]))/len(pair_ids)))
                                for key,value in v.items()}
    return output


def corpus(out):
    q=np.load(out/"corpus_sums.npz")
    counts=q["counts"].astype(np.float64); a=q["sums"]; names=q["conditions"].tolist()
    rng=np.random.default_rng(17); n=counts.shape[0]
    draws=rng.multinomial(n,np.full(n,1/n),2000).astype(np.float64)
    all_sum=dict(zip(names,a));all_sum["random_mean"]=a[2:].mean(0)
    columns=["overall"]+[f"SAE_D{i:02d}" for i in range(1,11)]
    result={}
    for name,value in all_sum.items():
        result[name]={}
        for i,column in enumerate(columns):
            diff=value[:,i]-a[0,:,i]
            result[name][column]=dict(nll=float(value[:,i].sum()/counts[:,i].sum()),
                delta_vs_residual=float(diff.sum()/counts[:,i].sum()),
                ci95_delta_vs_residual=ci((draws@diff)/(draws@counts[:,i])),support=int(counts[:,i].sum()))
    return result


if __name__=="__main__":
    root=Path(sys.argv[1])
    data={"retrieval":retrieval(root)}
    if (root/"corpus_sums.npz").is_file():
        data["corpus"]=corpus(root)
    (root/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    for c,values in data["retrieval"]["all"].items():
        print("retrieval",c,{k:values[k] for k in ("gold_mass","wrong_mass","edge_margin","score_margin","answer_nll","answer_correct","both_correct") if k in values})
    for c,values in data.get("corpus",{}).items():
        print("corpus",c,values["overall"],values["SAE_D01"])
