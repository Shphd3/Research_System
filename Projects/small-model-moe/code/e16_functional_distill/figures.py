"""Plot the paired held-out uncertainty and consolidate all reported numbers."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLES = {"SAE": "#137F74", "NMF64": "#535EAD", "hidden": "#6B7280", "oracle": "#1C3144",
          "random": "#AE6A42", "atom": "#7C858C", "nmf": "#137F74", "random_partition_oracle": "#CB9555"}
NAMES = {"SAE": "Full SAE", "NMF64": "NMF 64", "hidden": "Hidden", "oracle": "Oracle",
         "random": "Random bundles", "atom": "Matched atoms", "nmf": "NMF",
         "random_partition_oracle": "Random-partition oracle"}


def load(out):
    sources = ("semantic_metrics.csv", "gradient_metrics.csv", "function_metrics.csv")
    rows = []
    for source in sources:
        with (out / source).open() as f:
            for row in csv.DictReader(f):
                rows.append(dict(source=source, **row))
    with (out / "summary.csv").open("w", newline="") as f:
        header = list(rows[0])
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    def get(panel, cohort, model, metric, ref=""):
        found = [r for r in rows if (r["panel"], r["cohort"], r["model"], r["metric"], r["reference"]) ==
                 (panel, cohort, model, metric, ref)]
        if len(found) != 1:
            return np.full(3, np.nan)
        return np.array([float(found[0][k]) for k in ("value", "ci_low", "ci_high")])
    return get


def interval(ax, x, point, name, label=False, scale=1):
    v, lo, hi = point * scale
    if not np.all(np.isfinite([v, lo, hi])):
        return
    color = STYLES[name]
    ax.vlines(x, lo, hi, color=color, linewidth=1.55)
    ax.hlines([lo, hi], x - .025, x + .025, color=color, linewidth=1.25)
    ax.scatter(x, v, color=color, zorder=3, s=19, label=NAMES[name] if label else None)


def gradient_figure(out, get):
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6), sharex=True, layout="constrained")
    for ax, (panel, subset, title) in zip(axes.flat, [
            ("EVAL", "content", "DCLM · Content positions"), ("EVAL", "rare", "DCLM · Rare target"),
            ("arxiv_test", "content", "arXiv · Content positions"), ("arxiv_test", "rare", "arXiv · Rare target")]):
        ax.axhline(0, color="#DDDFE3", zorder=0)
        if panel == "EVAL":
            ax.axhline(.033, color="#737B84", linestyle="--", linewidth=1)
        for j, k in enumerate((16, 32, 64)):
            for kind, xpos, key in (("nmf", -.20, "nmf"), ("random", 0, "random"), ("atoms", .20, "atom")):
                v = get(panel, subset, f"{kind}_{k}", "gradient_median_cosine")
                interval(ax, j + xpos, v, key, ax is axes[0, 0] and j == 0)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=.15)
        ax.set_xticks(range(3), ("K = 16", "K = 32", "K = 64"))
    fig.supylabel("Median cross-document gradient cosine")
    axes[0, 0].legend(ncols=3, fontsize=8, frameon=False)
    fig.suptitle("Does a feature bundle stabilize native next-token gradients?", fontsize=14, fontweight="bold")
    fig.savefig(out / "gradient_coherence.png", dpi=200)
    plt.close(fig)


def function_figure(out, get):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True, layout="constrained")
    models = ("E8_r64", "E8_r128", "E16_r64", "E16_r128")
    arms = ("oracle", "SAE", "NMF64", "hidden", "random_partition_oracle")
    for ax, subset, title in zip(axes, ("content", "rare_target"), ("Content positions", "Rare next-token targets")):
        ax.axhline(0, color="#9298A0", linewidth=.9, zorder=0)
        for i, model in enumerate(models):
            for j, name in enumerate(arms):
                v = get("DCLM L27", subset, f"{model}/{name}", "relative_MSE_reduction", "dense")
                interval(ax, i + (j - 2) * .14, v, name, ax is axes[0] and i == 0, 100)
        ax.set_xticks(range(4), ("8 × 64", "8 × 128", "16 × 64", "16 × 128"))
        ax.set_xlabel("Number of experts × rank per expert")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("MLP MSE reduction vs. global linear fit (%)")
    axes[0].legend(ncols=2, fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Teacher MLP reconstruction by routing method", fontsize=14, fontweight="bold")
    fig.savefig(out / "functional_routing.png", dpi=200)
    plt.close(fig)


def semantic_figure(out, get):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), sharey=True, layout="constrained")
    for ax, panel in zip(axes, ("DCLM site", "arXiv field")):
        for j, subset in enumerate(("content", "rare")):
            spec = (("top_atom", "atom"), ("random_64", "random"), ("nmf_64", "nmf"))
            for i, (model, style) in enumerate(spec):
                interval(ax, j + (i - 1) * .20, get(panel, subset, model, "probe_macro_F1"), style,
                         ax is axes[0] and j == 0)
        ax.set_xticks(range(2), ("Content positions", "Rare target"))
        ax.set_title(panel, loc="left")
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Linear probe macro-F1")
    axes[0].legend(["Top-1 atom", "Random bundles", "NMF"], fontsize=8, frameon=False)
    fig.suptitle("Semantic readout for 64 bundles", fontsize=14, fontweight="bold")
    fig.savefig(out / "semantic_readout.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    look = load(args.out)
    gradient_figure(args.out, look)
    function_figure(args.out, look)
    semantic_figure(args.out, look)
