"""Summarize paired synthetic runs and render one convergence figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


def stats(values):
    values = np.asarray(values)
    return {
        "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
        "min": float(values.min()), "max": float(values.max()),
    }


def summarize(population, finite):
    population_by_name = {row["name"]: row for row in population}
    deterministic = {}
    for name, row in population_by_name.items():
        step = row["first_hit_step"]
        deterministic[name] = {
            **row, "M1_efficiency": step / population_by_name["separated"]["first_hit_step"],
            "relative_to_k00": step / population_by_name["k00"]["first_hit_step"],
        }
        if name.startswith("k"):
            ratio = deterministic[name]["relative_to_k00"]
            deterministic[name]["relative_error_of_inverse_scale"] = (1.0 - row["kappa"]) * ratio - 1.0
    finite_stats = []
    for batch in sorted({row["batch"] for row in finite}, reverse=True):
        by_name = {name: sorted((row for row in finite if row["name"] == name and row["batch"] == batch),
                                key=lambda row: row["seed"]) for name in deterministic}
        for name, runs in by_name.items():
            assert [row["seed"] for row in runs] == [row["seed"] for row in by_name["separated"]]
            entry = {"name": name, "batch": batch, "n_reached": sum(row["status"] == "reached" for row in runs),
                     "n_runs": len(runs), "A": runs[0]["A"], "kappa": runs[0]["kappa"]}
            if entry["n_reached"] == len(runs):
                steps = np.array([row["first_hit_step"] for row in runs])
                entry.update(
                    steps_per_seed=steps.tolist(),
                    steps=stats(steps), samples=stats(batch * steps),
                    capped_global_fraction=stats([row["capped_updates"] / row["first_hit_step"] for row in runs]),
                    max_risk_at_stop=stats([row["max_risk_at_stop"] for row in runs]),
                    delta_steps_vs_population=stats(steps - deterministic[name]["first_hit_step"]),
                )
                for base_name, key in (("separated", "M1_efficiency"), ("k00", "relative_to_k00")):
                    base_steps = [row["first_hit_step"] for row in by_name[base_name]]
                    if all(step is not None for step in base_steps):
                        entry[key] = stats(steps / np.asarray(base_steps))
                        entry[key + "_per_seed"] = (steps / np.asarray(base_steps)).tolist()
                        entry[key + "_ratio_of_means"] = float(steps.mean() / np.mean(base_steps))
            if name == "separated":
                empty = np.array([row["expert_empty_batches"] for row in runs])
                draws = np.asarray([row["steps_observed"] for row in runs])
                entry["expert_empty_events"] = empty.sum(axis=1).tolist()
                entry["expert_pooled_empty_fraction"] = (empty.sum(axis=0) / draws.sum()).tolist()
                caps = np.array([row["expert_capped_updates"] for row in runs])
                entry["expert_pooled_capped_fraction"] = (caps.sum(axis=0) / draws.sum()).tolist()
            finite_stats.append(entry)
    return {"population": deterministic, "finite": finite_stats}


def convergence_figure(records, trace, target, batch):
    """Draw all controlled overlap levels on one axis at a fixed batch size."""
    style = [
        ("separated", "#252e32", (0, (4, 2)), "M1"),
        ("k00", "#17659c", "-", r"D10 $\kappa=0$"),
        ("k25", "#3f7c66", (0, (4, 2)), r"D10 $\kappa=0.25$"),
        ("k50", "#826e2c", (0, (1, 1.3)), r"D10 $\kappa=0.50$"),
        ("k65", "#a82752", "-", r"D10 $\kappa=0.65$"),
        ("k75", "#6c5e92", (0, (4, 1.5, 1, 1.5)), r"D10 $\kappa=0.75$"),
        ("k90", "#405576", "-", r"D10 $\kappa=0.90$"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    left_samples_millions = 0.4
    ax.set(xscale="log", yscale="log", xlim=(left_samples_millions, 300), ylim=(0.0072, 0.325),
           xlabel="Global training samples (millions)",
           ylabel=r"Maximum conditional risk $\max_i R_i$")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100, 200]))
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#e2e7eb", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, f"Batch size {batch:,}", transform=ax.transAxes,
            fontsize=8, color="#535b63", va="top")
    ax.axhline(target, color="#777e84", ls=(0, (2, 2)), lw=0.9, zorder=1)
    ax.annotate("Target 0.01", xy=(0.465, target), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color="#535b63", va="bottom")

    curves, endpoints = [], []
    highlighted = {"separated", "k00", "k65"}
    for name, color, linestyle, label in style:
        which = [n for n, row in enumerate(records) if row["name"] == name and row["batch"] == batch]
        shared_end = min(records[n]["steps_observed"] for n in which)
        first_visible = int(np.ceil(left_samples_millions * 1e6 / batch))
        steps = np.arange(first_visible, shared_end + 1)
        vals = trace[steps[:, None], which, 0]
        x = steps * batch / 1e6
        median, low, high = np.median(vals, axis=1), vals.min(axis=1), vals.max(axis=1)
        ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, median, color=color, linestyle=linestyle, label=label,
                lw=1.85 if name in highlighted else 1.2, zorder=3 if name in highlighted else 2)
        reached = [records[n] for n in which if records[n]["status"] == "reached"]
        ax.scatter([r["samples"] / 1e6 for r in reached], [r["max_risk_at_stop"] for r in reached],
                   s=10, zorder=4, color=color, linewidths=0)
        if name in highlighted and len(reached) == len(which):
            mean_hit = np.mean([r["samples"] for r in reached]) / 1e6
            ax.annotate(f"{mean_hit:.2f}", xy=(mean_hit, target), xytext=(0, -7),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=8, color=color, fontweight="semibold")
        curves.extend({
            "batch": batch, "condition": name, "step": int(step), "global_samples": int(step * batch),
            "median_max_risk": float(med), "min_max_risk": float(lo), "max_max_risk": float(hi),
            "num_seeds": len(which),
        } for step, med, lo, hi in zip(steps, median, low, high))
        endpoints.extend({
            "batch": batch, "condition": name, "seed": r["seed"], "step": r["first_hit_step"],
            "global_samples": r["samples"], "max_risk": r["max_risk_at_stop"],
        } for r in reached)
    handles, labels = ax.get_legend_handles_labels()
    legend_order = (0, 4, 1, 5, 2, 6, 3)
    ax.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order],
              ncols=4, mode="expand", bbox_to_anchor=(0, 1.018, 1, 0.1),
              loc="lower left", borderaxespad=0, frameon=False, fontsize=8.2, handlelength=2.8)
    return fig, curves, endpoints


def run(root, figures):
    figures.mkdir(parents=True, exist_ok=True)
    population = json.loads((root / "population" / "summary.json").read_text())["runs"]
    finite = json.loads((root / "finite" / "summary.json").read_text())["runs"]
    results = summarize(population, finite)
    (root / "statistics.json").write_text(json.dumps(results, indent=2) + "\n")

    trace_fin = np.load(root / "finite" / "trace.npz")["trace"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.4, "axes.linewidth": 0.75,
        "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.labelcolor": "#20262e", "xtick.color": "#20262e", "ytick.color": "#20262e",
    })
    fig, points, endpoints = convergence_figure(finite, trace_fin, target=0.01, batch=4096)
    assert len(fig.axes) == 1
    for ext in ("svg", "pdf", "png"):
        fig.savefig(figures / f"synthetic_overlap_curves.{ext}", dpi=300)
    plt.close(fig)
    for name, rows in (("figure_curves.csv", points), ("figure_first_hits.csv", endpoints)):
        with (root / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.figures)
