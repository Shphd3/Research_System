"""Check traces, summarize stable learning rates, and draw one scan figure."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


MODEL_NAMES = ("d10_k00", "d10_k65", "m1")
TITLE_NAMES = {"d10_k00": r"D10 $\kappa=0$", "d10_k65": r"D10 $\kappa=0.65$", "m1": "M1"}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    if not values:
        return None
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()), "max": float(values.max()),
    }


def validate_and_collect(root):
    config = json.loads((root / "launch_manifest.json").read_text())["settings"]
    paths = sorted(root.glob("*/*/result.json"))
    assert len(paths) == 34, f"Missing shards: {34-len(paths)}"
    expected_hashes = None
    selected = []
    verified_batches = 0
    used_prefixes = set()
    target = 0.01
    for path in paths:
        partial = json.loads(path.read_text())
        assert not partial["smoke"]
        if expected_hashes is None:
            expected_hashes = partial["hashes"]
        assert partial["hashes"] == expected_hashes
        with np.load(path.parent/"trace.npz") as loaded:
            trace = loaded["trace"]
            assert loaded["fields"][0] == "risk_max"
        assert trace.shape[1] == len(partial["rows"]) == 18
        assert len(list((path.parent/"tensorboard").glob("events.*"))) >= 1
        for j, row in enumerate(partial["rows"]):
            assert row["common_max_error"] == 0.0
            end = row["observed_steps"]
            assert end <= config["max_steps"]
            risks = trace[1:end+1,j,0]
            hits = np.flatnonzero(risks <= target)
            first = int(hits[0]+1) if len(hits) else None
            assert row["first_hit"] == first
            qualifies = ((risks <= target) & np.isfinite(risks)).astype(np.int8)
            window = config["stability_window"]
            total = np.r_[0, qualifies.cumsum()]
            starts = np.flatnonzero((total[window:] - total[:-window]) == window)
            stable = int(starts[0]+1) if len(starts) else None
            assert row["stable_start"] == stable, (path, j, row["stable_start"], stable)
            if row["status"] == "stable":
                assert row["stable_end"] == end == stable+window-1
            elif row["status"] == "diverged":
                assert not np.isfinite(risks[-1]) or risks[-1] > config["divergence_risk"]
            else:
                assert end == config["max_steps"] and row["status"] == "budget"
            if row["batch"] is not None:
                assert row["observed_samples"] == end*row["batch"]
                expected_samples = stable*row["batch"] if stable is not None else None
                assert row["stable_start_samples"] == expected_samples
            selected.append(row)

        if partial["batch"] is not None:
            used_prefixes.add((partial["batch"], partial["seed"]))
            if partial["optimizer"] == "SGD":
                with np.load(path.parent/"sample_counts.npz") as f:
                    h = f["counts"]
                    assert np.all(h.sum(axis=(1,2)) == partial["batch"])
                    assert len(h) >= max(r["observed_steps"] for r in partial["rows"])
                verified_batches += len(h)
    assert len(used_prefixes) == 16
    assert len(selected) == 612
    assert len({(r["batch"], r["seed"], r["optimizer"], r["model"], r["multiplier"])
                for r in selected}) == 612
    totals = Counter(r["status"] for r in selected)
    (root/"scan_audit.json").write_text(json.dumps({
        "trajectories": len(selected), "shards": len(paths), "status": totals,
        "sample_streams": len(used_prefixes), "verified_saved_batch_rows": verified_batches,
        "public_prediction_max_error": max(r["common_max_error"] for r in selected)
    }, indent=2)+"\n")
    return config, selected


def summarize(config, raw):
    cells, best, efficiency = [], [], []
    for batch in config["batch_sizes"]:
        for opt in config["optimizers"]:
            for model in MODEL_NAMES:
                matching = [r for r in raw if (r["batch"],r["optimizer"],r["model"]) == (batch,opt,model)]
                stable_groups = []
                for multiplier in config["multipliers"]:
                    rows = sorted((r for r in matching if r["multiplier"] == multiplier),
                                  key=lambda r: r["seed"] or 0)
                    assert len(rows) == (1 if batch is None else 4)
                    stable = [r for r in rows if r["status"] == "stable"]
                    hit = [r for r in rows if r["first_hit"] is not None]
                    aggregated = {
                        "batch": batch, "optimizer": opt, "model": model, "multiplier": multiplier,
                        "stable_count": len(stable), "seed_count": len(rows),
                        "diverged_count": sum(r["status"]=="diverged" for r in rows),
                        "budget_count": sum(r["status"]=="budget" for r in rows),
                        "first_hits": [r["first_hit"] for r in rows],
                        "stable_starts": [r["stable_start"] for r in rows],
                        "stable_entry_steps": stats([r["stable_start"] for r in stable]),
                        "first_hit_steps": stats([r["first_hit"] for r in hit]),
                        "certified_steps": stats([r["stable_end"] for r in stable]),
                        "stable_entry_samples": stats([r["stable_start_samples"] for r in stable])
                            if batch is not None else None,
                        "cap_fraction": stats([r["capped_update_fraction"] for r in rows]),
                        "nominal_QK_lr": rows[0]["nominal_QK_lr"], "nominal_V_lr": rows[0]["nominal_V_lr"],
                    }
                    for q in ("Q", "K", "V"):
                        idx = ("Q", "K", "V").index(q)
                        aggregated[f"delta_{q}_step1"] = stats([
                            r["delta_QKV_step1"][idx] for r in rows if r["delta_QKV_step1"][idx] is not None
                        ])
                        aggregated[f"delta_{q}_rms_first128"] = stats([
                            r["delta_QKV_rms_first128"][idx] for r in rows if r["delta_QKV_rms_first128"] is not None
                        ])
                    if len(stable) == len(rows):
                        stable_groups.append(aggregated)
                    cells.append(aggregated)
                lead = min(stable_groups, key=lambda r:(r["stable_entry_steps"]["mean"],r["multiplier"])) \
                    if stable_groups else None
                largest = stable_groups[-1] if stable_groups else None
                best.append({
                    "batch": batch, "optimizer": opt, "model": model, "best": lead, "largest_stable": largest,
                })

            ranked = {r["model"]:r for r in best if (r["batch"],r["optimizer"]) == (batch,opt)}
            for model in ("d10_k00", "d10_k65"):
                for comparison in ("1x", "best"):
                    if comparison == "best":
                        left, right = (ranked[k]["best"] for k in (model,"m1"))
                    else:
                        left, right = [next(r for r in cells if (r["batch"],r["optimizer"],r["model"],r["multiplier"])
                                            == (batch,opt,k,1)) for k in (model,"m1")]
                    if left and right and all(r["stable_count"] == r["seed_count"] for r in [left,right]):
                        ratios = [a/b for a,b in zip(left["stable_starts"],right["stable_starts"])]
                        efficiency.append({
                            "batch": batch, "optimizer": opt, "compared_D10": model, "comparison": comparison,
                            "d10_mult": left["multiplier"], "m1_mult": right["multiplier"],
                            "m1_efficiency": stats(ratios), "paired_ratios": ratios,
                        })
    return cells, best, efficiency


def tune_over_both(config, best):
    rows = []
    for batch in config["batch_sizes"]:
        winners = {}
        for model in MODEL_NAMES:
            wins = [r["best"] for r in best if r["batch"] == batch and r["model"] == model and r["best"]]
            winners[model] = min(wins, key=lambda r: r["stable_entry_steps"]["mean"])
        ratio = {}
        for compare in ("d10_k00", "d10_k65"):
            ratio[compare] = stats([
                a/b for a,b in zip(winners[compare]["stable_starts"], winners["m1"]["stable_starts"])
            ])
        rows.append({"batch": batch, "models": winners, "m1_efficiency": ratio})
    return rows


def make_figure(cells, budget, folder, batch=4096):
    folder.mkdir(parents=True, exist_ok=True)
    colors = {"d10_k00":"#1a6096", "d10_k65":"#a62e5a", "m1":"#187465"}
    styles = {"SGD":("-", "o"), "Adam":((0, (4, 2)), "s")}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.0, "axes.linewidth":0.8,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none", "pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(7.25, 4.15), layout="constrained")
    plot_data = []
    for model in MODEL_NAMES:
        for opt, (style, marker) in styles.items():
            rows = [r for r in cells if (r["batch"],r["optimizer"],r["model"]) == (batch,opt,model)]
            x = [r["multiplier"] for r in rows]
            y = [r["stable_entry_steps"]["mean"] if r["stable_count"] == 4 else np.nan for r in rows]
            low = [r["stable_entry_steps"]["min"] if r["stable_count"] == 4 else np.nan for r in rows]
            high = [r["stable_entry_steps"]["max"] if r["stable_count"] == 4 else np.nan for r in rows]
            interval = (np.asarray(y)-low, np.asarray(high)-y)
            ax.errorbar(x, y, yerr=interval, color=colors[model], lw=1.65, ls=style,
                        marker=marker, ms=4.4, capsize=2.3)
            for xr, row in zip(x, rows):
                plot_data.append({
                    "batch":batch, "model":model, "optimizer":opt, "multiplier":xr,
                    "stable_count":row["stable_count"],
                    "stable_steps_mean":row["stable_entry_steps"]["mean"] if row["stable_count"]==4 else None,
                    "stable_steps_sd":row["stable_entry_steps"]["sd"] if row["stable_count"]==4 else None,
                    "stable_steps_min":row["stable_entry_steps"]["min"] if row["stable_count"]==4 else None,
                    "stable_steps_max":row["stable_entry_steps"]["max"] if row["stable_count"]==4 else None,
                })
                if row["stable_count"] < 4:
                    # Offset multiplicative positions so coincident failures remain visible.
                    shift = {"d10_k00":.935,"d10_k65":1.0,"m1":1.065}[model]
                    height = budget*(.88 if opt=="SGD" else 1.07)
                    ax.scatter(xr*shift, height, marker="x", s=34, color=colors[model], linewidths=1.25)
    ax.set(xscale="log", yscale="log", xlim=(.87, 37), ylim=(20, 32500),
           xlabel="Nominal learning-rate multiplier", ylabel="Updates to stable risk threshold")
    ax.xaxis.set_major_locator(FixedLocator([1,2,4,8,16,32]))
    ax.yaxis.set_major_locator(FixedLocator([30,100,300,1000,3000,10000,20000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}×"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f"{y:,.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#e1e6eb", lw=.6)
    ax.set_axisbelow(True)
    ax.axhline(budget, color="#8b9298", ls=":", lw=.85)
    ax.text(0.02, 0.04, f"Batch size {batch:,}", transform=ax.transAxes,
            color="#444c54", fontsize=8.5, va="bottom")
    handles = [Line2D([0],[0],color=colors[m], lw=2, label=TITLE_NAMES[m]) for m in MODEL_NAMES]
    handles.extend([Line2D([0],[0],color="#494e53",ls=s,marker=m,label=o) for o,(s,m) in styles.items()])
    handles.append(Line2D([0],[0],color="#494e53",marker="x",ls="none",label="Failed criterion"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01, 1, .1),
              ncols=3, mode="expand", fontsize=8.2, frameon=False, borderaxespad=0)
    assert len(fig.axes) == 1
    for ext in ("svg","pdf","png"):
        fig.savefig(folder/f"snr_lr_scan.{ext}", dpi=300)
    plt.close(fig)
    return plot_data


def main(root, figures):
    config, all_rows = validate_and_collect(root)
    cells, best, efficiency = summarize(config, all_rows)
    write_csv(root/"runs.csv", all_rows)
    grid = []
    for r in cells:
        row = {k:v for k,v in r.items() if not isinstance(v, dict)}
        for metric, val in r.items():
            if isinstance(val, dict):
                row.update({f"{metric}_{k}":v for k,v in val.items()})
        grid.append(row)
    write_csv(root/"grid.csv", grid)
    payload = {"cells":cells,"best":best,"efficiency":efficiency,
               "best_across_optimizers":tune_over_both(config,best)}
    (root/"summary.json").write_text(json.dumps(payload, indent=2)+"\n")
    write_csv(root/"figure_points.csv", make_figure(cells, config["max_steps"], figures))
    print("Verified", len(all_rows), "trajectories and", len(cells), "scan cells.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    main(args.out,args.figures)
