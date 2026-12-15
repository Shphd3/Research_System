"""Generate the two figures in the Loop mechanism report from run outputs."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


BLUE, TEAL, ORANGE, INK = "#2e5384", "#1b7f77", "#b05322", "#243346"


def read(root, name):
    return json.loads((root / name).read_text())


def errorbars(ax, records, x, color, axis="y", **kwargs):
    value = np.array([row["mean"] for row in records])
    lo, hi = np.array([row["ci95"] for row in records]).T
    error = np.array([value - lo, hi - value]).clip(0)
    if axis == "y":
        return ax.errorbar(x, value, yerr=error, color=color, capsize=3, **kwargs)
    return ax.errorbar(value, x, xerr=error, color=color, capsize=3, **kwargs)


def export(fig, name, output, run):
    fig.savefig(output / (name + ".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(run / (name + ".png"), dpi=230, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out, run = args.output, args.run
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "path",
                         "lines.linewidth": 1.75, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.25), layout="constrained")
    k = read(run, "frozen_k1_review/H01_topic.json")
    r = read(run, "frozen_r4_review/H01_topic.json")
    ax = axes[0]
    errorbars(ax, [row["accuracy"] for row in k], np.arange(10), BLUE, marker="o", label="K1", markersize=4)
    errorbars(ax, [row["accuracy"] for row in r], np.arange(4), TEAL, marker="s", label="R4", markersize=4)
    ax.axhline(.125, color="#adb9c7", linestyle="--", linewidth=1.2, label="8-class chance")
    ax.set(title="A   Distant topic readout", xlabel="Loop index (starts at 0)", ylabel="Held-out accuracy",
           ylim=(.02, .55), xticks=(0, 1, 2, 3, 5, 7, 9))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax = axes[1]
    focus = read(run, "frozen_k1_review/H01_natural.json")["focus"]
    l1, = ax.plot(np.arange(10), [r["normalized_position_entropy"] for r in focus],
                  marker="o", color=BLUE, label="Position entropy", markersize=4)
    a2 = ax.twinx()
    a2.spines["right"].set_visible(True)
    l2, = a2.plot(np.arange(10), [r["focal_scale"] for r in focus], marker="s", linestyle="--",
                  color=ORANGE, label="Learned Q scale", markersize=4)
    a2.set_ylabel("Mean learned Q scale", color=ORANGE)
    a2.tick_params(axis="y", colors=ORANGE)
    ax.set(title="B   Observed focus in K1", xlabel="Loop index (starts at 0)",
           ylabel="Position entropy / maximum", ylim=(.35, .87), xticks=(0, 1, 3, 5, 6, 7, 9))
    ax.legend(handles=[l1, l2], frameon=False, loc="lower right", fontsize=8)
    ax = axes[2]
    d = read(run, "frozen_k1_review/H02_H04_H11.json")
    arms = ("raw_zero", "uniform", "body_o_equal_norm")
    for j, (key, label, col) in enumerate((("most_frequent", "Top frequency (1,740)", TEAL),
                                            ("least_frequent", "Bottom frequency (45)", ORANGE))):
        errorbars(ax, [d[a][key] for a in arms], np.arange(3) + (.13 if j else -.13),
                  col, axis="x", marker="o", linestyle="none", markersize=4, label=label)
    ax.axvline(0, color="#adb9c7", linewidth=1.2)
    ax.set_yticks(np.arange(3), ["Remove raw V", "Equal slot weight", "Early O, equal norm"])
    ax.invert_yaxis()
    ax.set(title="C   Last-loop interventions", xlabel="Next-token CE change (nat)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    export(fig, "loop_representations", out, run)

    fig, axes = plt.subplots(1, 2, figsize=(9.45, 3.75), layout="constrained")
    ax = axes[0]
    g = read(run, "gradients/H07_frozen_r4.json")
    for j, (arm, label, col) in enumerate((("tail_raw_1e-04", "Original tail update", BLUE),
                                          ("tail_orthogonal_1e-04", "Orthogonal, equal norm", ORANGE))):
        errorbars(ax, [g[split][arm] for split in ("common_eval", "tail_eval")],
                  np.arange(2) + (-.12 if j == 0 else .12), col, axis="x", marker="o", linestyle="none",
                  markersize=5, label=label)
    ax.axvline(0, color="#adb9c7", linewidth=1.2)
    ax.set_yticks([0, 1], ["Common (120)", "Tail (80)"])
    ax.invert_yaxis()
    ax.set(title="A   R4 held-out answers", xlabel="Answer CE change (nat / token)", xlim=(-.112, .012))
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax = axes[1]
    t = read(run, "synthetic_review/H07.json")
    for n, color, shift in ((4, BLUE, -.08), (20, ORANGE, .08)):
        vals = {x["kappa"]: x["joint_threshold_steps"] for x in t if x["common_steps"] == n and
                x["common_target"] == 1 and x["equal_initial_tail"] and x["axis_rate"] == 1 and x["arm"] == "shared"}
        xx = np.arange(len(vals)) + shift
        ax.plot(xx, list(vals.values()), marker="o", linestyle="--", color=color, label=f"Shared, {n} common steps")
    ax.axhline(36, color=TEAL, linewidth=1.3, label="Separated, 36 tail samples")
    ax.set_xticks([0, 1, 2], ["0.35", "0.65", "0.95"])
    ax.set(title="B   Joint target in a controlled task", xlabel="Squared gradient overlap", ylabel="Tail samples to target")
    ax.set_yscale("log")
    ax.set_ylim(28, 1500)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    export(fig, "loop_update_mechanisms", out, run)


if __name__ == "__main__":
    main()
