"""Publication figures for the frozen-head pass criterion and refit diagnostics."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

INK = "#172E40"
BLUE = "#276688"
TEAL = "#007F72"
ORANGE = "#B17842"
GRAY = "#6A7179"
RED = "#AA3B45"
MSE = "#758B9A"
NLL = "#00796E"


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {(r["panel"], r["cohort"], r["model"], r["metric"], r["reference"]):
            np.array([float(r[x]) for x in ("value", "ci_low", "ci_high")]) for r in rows}


def interval(ax, x, y, value, color, symbol="o", horizontal=False):
    loc, lo, hi = value
    if horizontal:
        ax.hlines(y, lo, hi, color=color, lw=1.25, zorder=2)
        ax.vlines([lo, hi], y - .072, y + .072, color=color, lw=.85, zorder=2)
        ax.scatter(loc, y, color=color, marker=symbol, s=22, zorder=3)
    else:
        ax.vlines(x, lo, hi, color=color, lw=1.25, zorder=2)
        ax.scatter(x, loc, color=color, marker=symbol, s=23, zorder=3)


def style(ax, axis):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A9B2B9")
    ax.grid(axis=axis, color="#DCE3E8", linewidth=.75)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def nll_figure(out, data):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 7.6), sharey=True)
    base = (
        ("Native teacher", "native", INK, "o"),
        ("Global rank 192 · MSE", "global_mse", GRAY, "o"),
        ("Global rank 192 · NLL", "global_nll", RED, "D"),
        ("Prior MSE Top-1 SAE", "prior_mse_sae", GRAY, "s"),
        ("Fixed NLL combination", "fixed", ORANGE, "v"),
        ("Load-matched random", "random", ORANGE, "^"),
        ("True-label NLL oracle", "oracle", BLUE, "o"),
        ("SAE · oracle-selected epoch", "sae", TEAL, "s"),
        ("SAE · DEV-route-selected epoch", "route_selected", TEAL, "D"),
        ("SAE · DEV-selected, equal weights", "sae_uniform", TEAL, "^"),
        ("SAE · DEV-selected, calibrated load", "sae_calibrated", TEAL, "D"),
    )
    label_size = len(base)
    for ax, (cohort, title) in zip(axes, (("rare_target", "A   Rare next-token targets"),
                                        ("sae_low", "B   Low-frequency SAE events"))):
        def value(key):
            return data["Frozen EVAL", cohort, key, "NLL", ""]
        for row, (_, tag, color, mark) in enumerate(base):
            y = label_size - row
            if tag in ("native", "global_mse", "global_nll", "prior_mse_sae"):
                interval(ax, 0, y, value(tag), color, mark, True)
                continue
            suffix, arm = {"route_selected": ("_route_selected", "sae"),
                           "sae_uniform": ("_route_selected", "sae_uniform"),
                           "sae_calibrated": ("_route_selected", "sae_calibrated")}.get(tag, ("", tag))
            cfgs = (("k2_r64", .0, "^"),) if tag == "sae_uniform" else (
                ("k1_r128", .16, "o"), ("k2_r64", -.16, "s"))
            for config, dy, symbol in cfgs:
                interval(ax, 0, y + dy, value(f"{config}{suffix}/{arm}"), color, symbol, True)
        ax.axvline(value("global_nll")[0], color=RED, linestyle="--", lw=1.1, alpha=.8)
        ax.axvline(value("global_mse")[0], color=GRAY, linestyle=":", lw=1.0, alpha=.75)
        ax.set_title(title, loc="left", fontsize=12.7, fontweight="semibold", color=INK, pad=13)
        ax.set_xlabel("Held-out next-token NLL (nat)", fontsize=10)
        ax.set_ylim(.45, label_size + .6)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks(np.arange(label_size, 0, -1), [x[0] for x in base])
        ax.tick_params(axis="y", length=0, labelsize=9)
        style(ax, "x")
    fig.suptitle("True next-token loss after replacing the frozen teacher’s L27 MLP",
                 x=.57, y=.962, fontsize=15, fontweight="semibold", color=INK)
    fig.text(.234, .908, "DCLM EVAL · fixed rank 192 per token · 95% sequence bootstrap intervals",
             color=GRAY, fontsize=9.6)
    marks = [Line2D([0], [0], marker="o", color=INK, linestyle="none", label="Top-1 × rank 128"),
             Line2D([0], [0], marker="s", color=INK, linestyle="none", label="Top-2 × rank 64"),
             Line2D([0], [0], color=RED, linestyle="--", label="Required NLL-linear baseline")]
    fig.legend(handles=marks, loc="lower center", bbox_to_anchor=(.60, .035), ncol=3,
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=.233, right=.981, top=.83, bottom=.157, wspace=.185)
    save(fig, out, "figure1_native_nll")


def diagnostic_figure(out, data):
    fig, charts = plt.subplots(2, 2, figsize=(10.8, 7.4))
    names = (("k1_r128", "Top-1 × rank 128"), ("k2_r64", "Top-2 × rank 64"))
    top, loads = charts[0]
    for j, (key, _) in enumerate(names):
        for offset, fit, color, symbol in ((-.12, "MSE", MSE, "o"), (.12, "NLL", NLL, "s")):
            r = data["Independent DEV refits", "overall", f"{key}/{fit}", "ARI", ""]
            interval(top, j + offset, 0, r, color, symbol)
        for offset, method, color, symbol in (
                (-.24, "MSE_oracle", MSE, "o"), (-.08, "NLL_priced_oracle", BLUE, "D"),
                (.08, "NLL_SAE", NLL, "s"), (.24, "NLL_SAE_calibrated", NLL, "^")):
            r = data["Expert diagnostics", "overall", f"{key}/{method}", "effective_experts", ""]
            interval(loads, j + offset, 0, r, color, symbol)
    old = data["Independent DEV refits", "overall", "k4_r32/MSE", "ARI", ""]
    top.axhline(old[0], color="#AAB1B5", ls=":", lw=1)
    top.text(.48, old[0], "Prior Top-4 MSE", fontsize=8, color=GRAY, va="bottom")
    loads.axhline(8, color="#AAB1B5", ls=":", lw=1)
    loads.set_ylim(0, 8.45)
    for ax in (top, loads):
        ax.set_xlim(-.40, 1.40)
        ax.set_xticks(range(2), [d[1] for d in names], fontsize=8.8)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        style(ax, "y")
    top.set_title("A   Independent-document refit agreement", loc="left", fontweight="semibold")
    top.set_ylabel("Dominant expert ARI")
    loads.set_title("B   Held-out use of expert capacity", loc="left", fontweight="semibold")
    loads.set_ylabel("Effective expert count, exp(entropy)")

    for i, (key, label) in enumerate(names):
        ax = charts[1, i]
        for method, hue, dx in (("MSE_oracle", MSE, -.14), ("NLL_oracle", NLL, .14)):
            for j in range(8):
                for metric, marker in (("rare_target_fraction", "o"), ("format_input_fraction", "^")):
                    r = data["Expert diagnostics", "overall", f"{key}/{method}/e{j}", metric, ""]
                    interval(ax, j + dx, 0, r, hue, marker)
        ax.set_title(f"{'CD'[i]}   Oracle token categories · {label}", loc="left", fontweight="semibold")
        ax.set_xlabel("Expert ID, initialized from the matched MSE fit", fontsize=9)
        ax.set_ylabel("Fraction of routed positions")
        ax.set_xticks(range(8))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        style(ax, "y")
    handles = [
        Line2D([0], [0], marker="o", color=MSE, linestyle="none", label="MSE"),
        Line2D([0], [0], marker="s", color=NLL, linestyle="none", label="NLL"),
        Line2D([0], [0], marker="D", color=BLUE, linestyle="none", label="NLL oracle + DEV price (B)"),
        Line2D([0], [0], marker="^", color=NLL, linestyle="none", label="NLL SAE with calibrated load (B)"),
        Line2D([0], [0], marker="o", color=INK, linestyle="none", label="Rare target (C–D)"),
        Line2D([0], [0], marker="^", color=INK, linestyle="none", label="Format / non-content input (C–D)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .024), ncol=3, fontsize=8.2, frameon=False)
    fig.suptitle("Expert reproducibility and routed token composition",
                 fontsize=15, y=.963, fontweight="semibold", color=INK)
    fig.text(.096, .900, "Matched rank configurations · 1,024 frozen EVAL sequences",
             fontsize=9.5, color=GRAY)
    fig.subplots_adjust(left=.097, right=.977, bottom=.171, top=.835, wspace=.30, hspace=.47)
    save(fig, out, "figure2_refits_and_categories")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    metrics = read(out / "summary.csv")
    nll_figure(out, metrics)
    diagnostic_figure(out, metrics)
