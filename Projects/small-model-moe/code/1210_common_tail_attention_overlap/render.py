#!/usr/bin/env python3
"""Plot A and kappa from completed, audited E01 layer measurements."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    ("qwen06", 19): ("Qwen3-0.6B L19", "#13726a", "-", "o"),
    ("qwen8", 24): ("Qwen3-8B L24", "#214f9c", "-", "s"),
    ("qwen8", 28): ("Qwen3-8B L28", "#5293cd", "--", "s"),
    ("a0_05b", 7): ("A0 0.5B L7", "#ad4d37", ":", "D"),
    ("a0_19b", 7): ("A0 19B L7", "#bf7552", "--", "D"),
    ("a0_37b", 7): ("A0 37B L7", "#814239", "-", "D"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.results.read_text())
    by_name = {(x["model"], x["layer"]): x for x in records}
    items = [(by_name[name], style) for name, style in STYLES.items() if name in by_name]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.65), layout="constrained")
    ax, curve = axes
    labels = [style[0] for _, style in items]
    ax.axvline(0, color="#747b85", lw=1, ls=":")
    ax.axvline(1.5, color="#9298a3", lw=1, ls="--")
    ax.text(1.5, 0.97, "v1: 1.5", transform=ax.get_xaxis_transform(), va="top", ha="left", fontsize=8)
    for y, (row, style) in enumerate(items):
        label, color, linestyle, marker = style
        p10, _, median, _, p90 = row["a"]["quantile_10_25_50_75_90"]
        ax.errorbar(median, y, xerr=[[median - p10], [p90 - median]], fmt=marker,
                    color=color, alpha=0.95, capsize=3, lw=1.45, ms=5)
        ranks = [int(r) for r in row["kappa_eval_all_ranks"]]
        kappa = list(row["kappa_eval_all_ranks"].values())
        curve.plot(ranks, kappa, label=label, color=color, linestyle=linestyle, marker=marker, ms=4, lw=1.5)
    ax.set_yticks(range(len(items)), labels)
    ax.set_ylim(len(items) - 0.5, -0.65)
    ax.set_xlabel("Common logit margin A (median, P10–P90)")
    ax.set_title("Evidence vs. distractor, rank 8", loc="left", fontsize=11, fontweight="semibold")
    curve.set_xscale("log", base=2)
    curve.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    curve.set_ylim(0, 1)
    curve.set_xlabel("Rank of the Common parameter subspace")
    curve.set_ylabel("Tail gradient energy fraction")
    curve.set_title("Held-out overlap κ", loc="left", fontsize=11, fontweight="semibold")
    curve.grid(axis="y", color="#dce0e5", lw=0.6)
    curve.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e0e3e8", fontsize=7)
    for ext in ("svg", "png"):
        fig.savefig(args.out.with_suffix("." + ext), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
