"""Publication figures for paired NLL and the expert load diagnosis."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from summarize import TRACKS

STYLES = {
    "oracle": ("#223D53", "o", "-", "MSE oracle"),
    "balanced_oracle": ("#647387", "D", ":", "Balanced oracle"),
    "sae": ("#007C73", "s", "-", "SAE linear router"),
    "random": ("#AA6946", "^", "--", "Load-matched random"),
    "fixed": ("#785F9E", "v", "--", "DEV-selected fixed"),
    "global": ("#606A73", "x", "-.", "Global linear, same active rank"),
}


def read_index(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {(r["panel"], r["cohort"], r["model"], r["metric"], r["reference"]):
            [float(r[key]) for key in ("value", "ci_low", "ci_high")] for r in rows}


def interval(ax, x, stats, color, marker, line, label):
    v, lo, hi = np.asarray(stats).T
    ax.plot(x, v, linestyle=line, color=color, lw=1.3, marker=marker if line == "none" else None, markersize=4.1, label=label)
    ax.errorbar(x, v, yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt=marker, ms=4.1,
                linestyle="none", capsize=2.2, lw=.9, color=color, zorder=3)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def nll_figure(out, rows):
    fig, chart = plt.subplots(2, 2, figsize=(10.2, 7.15), sharex="col")
    labels = (("rare_target", "Rare next-token targets"), ("sae_low", "Low-frequency SAE events"))
    for col, (track, configs) in enumerate(TRACKS.items()):
        for row, (cohort, designation) in enumerate(labels):
            ax = chart[row, col]
            ks = np.array([k for k, _ in configs])
            for i, (arm, style) in enumerate(STYLES.items()):
                data = [rows["Frozen EVAL", cohort, f"k{k}_r{rank}_raw/{arm}", "NLL_delta", "native"]
                        for k, rank in configs]
                interval(ax, ks + (i - 2.5) * .032, data, *style)
            ax.set_xticks(ks)
            ax.set_xlabel("Experts active per token, k" if row == 1 else "")
            ax.set_title(designation, fontsize=10.5, loc="left", pad=8)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.19)
    for i, text in enumerate(("A   Equal active expert rank  ·  k × r = 128",
                              "B   Fixed expert rank  ·  r = 64")):
        fig.text(.115 + i * .464, .855, text, fontsize=12, weight="semibold")
    handles, entries = chart[0, 0].get_legend_handles_labels()
    fig.legend(handles, entries, loc="lower center", bbox_to_anchor=(.51, .025), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Next-token loss after replacing the frozen teacher’s L27 MLP",
                 fontsize=15, fontweight="semibold", x=.51, y=.967)
    fig.text(.115, .909, "Qwen3-0.6B  /  DCLM EVAL  /  original MLP is zero on the plotted scale",
             fontsize=10, color="#465465")
    fig.supylabel("Excess next-token NLL over the original MLP (nat)", x=.025, fontsize=10)
    fig.subplots_adjust(.115, .165, .985, .805, wspace=.23, hspace=.37)
    save(fig, out, "figure1_topk_nll")


def diagnosis_figure(out, rows):
    fig, axes = plt.subplots(2, 1, figsize=(9.25, 6.6), sharex=True)
    references = (
        ("unbalanced_k1_r64/previous", "#AB674B", "o", "Previous collapsed fit"),
        ("unbalanced_k1_r64/fresh", "#9B8159", "^", "New fit, no balance"),
        ("k1_r64_raw/dev_price_oracle", "#35566E", "s", "Balanced fit, DEV price"),
        ("k1_r64_raw/sae", "#007C73", "D", "Balanced fit, SAE readout"),
    )
    def get(model, e, metric):
        return rows["Expert diagnostics", "legacy_content", f"{model}/e{e}", metric, ""]

    xs = np.arange(1, 9)
    axes[0].axhspan(.7, 1.3, color="#D0E9E1", alpha=.65, zorder=0)
    axes[0].axhline(1, color="#64877C", linewidth=.8, alpha=.65)
    for j, (ref, color, marker, name) in enumerate(references):
        order = sorted(range(8), key=lambda e: get(ref, e, "load_per_uniform")[0], reverse=True)
        for ax, metric in zip(axes, ("load_per_uniform", "mean_output_norm")):
            stats = [get(ref, e, metric) for e in order]
            interval(ax, xs + (j - 1.5) * .12, stats, color, marker, "none", name)
    axes[0].set_ylabel("Load / uniform load")
    axes[0].set_yscale("symlog", linthresh=1.35)
    axes[0].set_yticks([0, .5, 1, 2, 4, 8], ["0", "0.5", "1", "2", "4", "8"])
    axes[1].set_ylabel("Mean native MLP output norm")
    axes[1].set_xlabel("Expert, sorted by its load within each fit")
    axes[1].set_xticks(xs)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
    handles, entries = axes[0].get_legend_handles_labels()
    fig.legend(handles, entries, ncol=2, frameon=False, loc="lower center",
               bbox_to_anchor=(.53, .017), fontsize=9)
    fig.text(.119, .905, "E = 8, k = 1, r = 64  /  original EVAL content positions  /  95% sequence-paired intervals",
             fontsize=9.4, color="#465465")
    fig.suptitle("Expert load and teacher output norm before and after balance", fontsize=14.1,
                 fontweight="semibold", x=.52, y=.968)
    fig.subplots_adjust(left=.119, right=.973, top=.858, bottom=.18, hspace=.20)
    save(fig, out, "figure2_load_and_output_norm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    index = read_index(out / "summary.csv")
    nll_figure(out, index)
    diagnosis_figure(out, index)
