"""Summarize independent, paired continuation seeds on the frozen test gate."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np


def seed_stats(xs):
    if not xs:
        return None
    values = np.asarray(xs, dtype=np.float64)
    estimates = None
    if len(values) == 3:
        means = [values[list(chosen)].mean() for chosen in product(range(3), repeat=3)]
        estimates = np.quantile(means, [.025, .975]).tolist()
    return {"seed_values": list(xs), "mean": float(values.mean()),
            "mean_iid_seed_bootstrap95": estimates}


def risk_fields(row):
    actual = row["test"]
    initial = row["test_baseline"]
    risk_change = actual["public"]["risk"] - initial["public"]["risk"]
    top1_drop = initial["public"]["top1"] - actual["public"]["top1"]
    return {"tail_max_risk": actual["tail_max_risk"],
            "tail_balanced_risk": actual["tail_balanced"]["risk"],
            "tail_natural_risk": actual["tail_natural"]["risk"],
            "tail_balanced_top1": actual["tail_balanced"]["top1"],
            "tail_balanced_code_exact": actual["tail_balanced"]["code_exact"],
            "tail_min_group_top1": actual["min_group_top1"],
            "public_risk": actual["public"]["risk"],
            "public_top1": actual["public"]["top1"],
            "public_risk_change": risk_change,
            "public_top1_drop": top1_drop,
            "terminal_test_quality_pass": actual["tail_max_risk"] <= .01
                    and risk_change <= .005 and top1_drop <= .01,
            "paraphrase_tail_max_risk": row["paraphrase"]["tail_max_risk"]}


def aggregate(root):
    groups = defaultdict(dict)
    provenance = []
    for path in sorted((root/"continue").glob("*/*/*/seed*/results.json")):
        rep, fraction, opt = path.relative_to(root/"continue").parts[:3]
        provenance.append(str(path))
        for r in json.loads(path.read_text()):
            name = r["spec"]["label"]
            groups[rep, fraction, opt, name][r["spec"]["seed"]] = r

    report = []
    for (rep, fraction, opt, name), keyed in sorted(groups.items()):
        seeds = sorted(keyed)
        rows = [keyed[s] for s in seeds]
        same_s = groups.get((rep, fraction, opt, "S_" + name.split("_")[-1]), {})
        eligible = len(rows) == 3 and all(r["status"] == "passed" for r in rows)
        pairable = eligible and all(s in same_s and same_s[s]["status"] == "passed" for s in seeds)
        records = []
        for r in rows:
            item = {"seed": r["spec"]["seed"], "lr": r["spec"]["lr"],
                    "status": r["status"], "steps": r["steps"], "global_samples": r["global_samples"],
                    "tail_samples":r["tail_samples"], "branch_updates":r["branch_updates"],
                    "branch_empty_rate":r["branch_empty_rate"],
                    "nominal_forward_mac_per_example":r["nominal_forward_mac_per_example"]}
            item["initial_update_probes"] = [p for p in r["probes"] if p["step"] == 1]
            if "test" in r:
                item.update(risk_fields(r))
            records.append(item)
        report.append({
            "representation":rep, "tail_fraction":float(fraction[4:]), "optimizer":opt,
            "condition":name, "observed_seeds":len(seeds),
            "passed_tests":sum(r["status"]=="passed" for r in rows),
            "per_seed":records,
            "paired_sample_efficiency_vs_shared":
                seed_stats([same_s[s]["global_samples"]/keyed[s]["global_samples"] for s in seeds])
                if pairable else None,
            "stable_observed_samples":seed_stats([r["global_samples"] for r in rows]) if eligible else None,
        })

    pilot_grid = []
    for path in sorted((root/"continue").glob("*/*/*/lr_scan/*.json")):
        rep, fraction, opt = path.relative_to(root/"continue").parts[:3]
        if opt not in ("SGD", "AdamW"):
            continue
        record = json.loads(path.read_text())
        metrics = [h["dev"] for h in record["history"] if "dev" in h]
        pilot_grid.append({"representation":rep, "tail_fraction":float(fraction[4:]),
                           "optimizer":opt, "spec":record["spec"], "observed_steps":record["steps"],
                           "first_hit":record["hit"], "last_dev_tail_max_risk":
                               metrics[-1]["tail_max_risk"] if metrics else None})
    return {"source_results":provenance, "cells":report, "lr_scan":pilot_grid}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    out = aggregate(args.root)
    payload = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    path = args.root/"aggregate_training.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(payload+"\n")
    temp.replace(path)
    for r in out["cells"]:
        print(r["optimizer"],r["condition"],r["observed_seeds"],r["passed_tests"],
              [(p["steps"],round(p.get("tail_max_risk",0),5)) for p in r["per_seed"]])


if __name__ == "__main__":
    cli()
