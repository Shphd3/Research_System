"""Render result figures from saved measurements, including interrupted runs."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"A0": "#344862", "A1": "#007d78", "A2": "#ac572b"}
SLATE, BLUE, TEAL, ORANGE, PURPLE = "#435569", "#315fc3", "#007d78", "#ac572b", "#7751a1"


def read_csv(path):
    if not path.is_file() or not path.stat().st_size:
        return []
    with path.open() as inp:
        return list(csv.DictReader(inp))


def finish(fig, out, name):
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def curves(run, out, seed):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.45), layout="constrained")
    any_rows = False
    for arm, color in COLORS.items():
        path = run / seed / arm / "curve.jsonl"
        if not path.is_file():
            continue
        rows = {}
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                rows[row["step"]] = row
            except (KeyError, json.JSONDecodeError):
                continue
        if not rows:
            continue
        any_rows = True
        data = [rows[s] for s in sorted(rows)]
        x = [row["valid_tokens"] / 1e6 for row in data]
        axes[0].plot(x, [row["val_ce"] for row in data], color=color, marker="o", label=arm)
        axes[1].plot(x, [row["buckets"][-1] for row in data], color=color, marker="o", label=arm)
    if not any_rows:
        plt.close(fig)
        return
    axes[0].set(title="All targets", ylabel="Fixed validation panel CE (nats/token)")
    axes[1].set(title="Rarest frequency bucket")
    for ax in axes:
        ax.set_xlabel("Cumulative supervised NTP targets (millions)")
        ax.legend(frameon=False)
    finish(fig, out, "validation_curves")


def d1(diag, out):
    geo = read_csv(diag / "A0/d1_geometry.csv")
    tokens = read_csv(diag / "A0/d1_token_readouts.csv")
    topics = read_csv(diag / "A0/d1_topic_readouts.csv")
    if not geo:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.1, 3.7), layout="constrained")
    colors = {"before_attn": SLATE, "after_attn": BLUE, "after_ffn": TEAL}
    for site, color in colors.items():
        rows = [row for row in geo if row["site"] == site]
        axs[0].plot([int(row["loop"]) for row in rows], [float(row["effective_rank"]) for row in rows],
                    color=color, marker="o", label=site.replace("_", " "))
    axs[0].set(title="State geometry", ylabel="Centered effective rank")
    specs = [
        (tokens, "current_token_id", "Token identity", TEAL),
        (tokens, "previous_token_id", "Previous token", BLUE),
        (topics, "natural", "Topic in natural text", PURPLE),
        (topics, "matched", "Topic at a fixed suffix", ORANGE),
    ]
    for source, task, label, color in specs:
        rows = [row for row in source if row["site"] == "after_ffn" and row["status"] == "measured"
                and row.get("layout", row.get("label")) == task]
        if not rows:
            continue
        x = [int(row["loop"]) for row in rows]
        axs[1].plot(x, [100*float(row["balanced_accuracy"]) for row in rows], color=color, marker="o", label=label)
        axs[1].plot(x, [100*float(row["shuffled_label_accuracy"]) for row in rows], color=color, ls="--", alpha=.5)
    axs[1].set(title="After-FFN readout, dashed = shuffled labels", ylabel="Balanced accuracy (%)")
    for ax in axs:
        ax.set(xlabel="Loop index", xticks=range(10))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    finish(fig, out, "d1_layerwise_readouts")


def d2(diag, out):
    slots = read_csv(diag / "A0/d2_slots.csv")
    ablation = read_csv(diag / "A0/d2_slot_ablation.csv")
    if not slots:
        return
    main = {(int(r["loop"]), int(r["slot"])):float(r["mass"]) for r in slots
            if r["group_axis"] == "all" and r["head"] == "-1" and int(r["loop"]) >= 6}
    loops = sorted({l for l, s in main})
    sids = sorted({s for l, s in main})
    if not loops or not sids:
        return
    n = 2 if ablation else 1
    fig, axs = plt.subplots(1, n, figsize=(8.6 if n == 2 else 5.0, 3.9), layout="constrained")
    axes = np.atleast_1d(axs)
    matrix = [[main.get((l, s), np.nan) for s in sids] for l in loops]
    im = axes[0].imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=max(.3, np.nanmax(matrix)))
    axes[0].set(title="Native history slot mass", xlabel="Semantic KV slot", ylabel="Receiving loop",
                xticks=range(len(sids)), xticklabels=sids, yticks=range(len(loops)), yticklabels=loops)
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], label="Mass averaged over queries and heads")
    highlighted = [(6, 6), (9, 3), (9, 6)]
    for loop, slot in highlighted:
        value = main.get((loop, slot))
        if value is not None:
            axes[0].text(sids.index(slot), loops.index(loop), f"{value:.1%}",
                         ha="center", va="center", color="white" if value > .35 else SLATE)
    if n == 2:
        selected = {(int(r["loop"]), int(r["slot"])):float(r["delta_ce"]) for r in ablation
                    if int(r["target_bucket"]) == -1}
        matrix = [[selected.get((l, s), np.nan) for s in sids] for l in loops]
        limit = max(.002, np.max(np.abs([x for row in matrix for x in row if np.isfinite(x)])))
        im = axes[1].imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axes[1].set(title="Block one slot at one loop", xlabel="Blocked semantic KV slot", ylabel="Receiving loop",
                    xticks=range(len(sids)), xticklabels=sids, yticks=range(len(loops)), yticklabels=loops)
        axes[1].grid(False)
        fig.colorbar(im, ax=axes[1], label="Change in CE (nats/target)")
        for loop, slot in highlighted:
            value = selected.get((loop, slot))
            if value is not None:
                axes[1].text(sids.index(slot), loops.index(loop), f"{value:+.3f}",
                             ha="center", va="center", color="white" if abs(value) > .6 * limit else SLATE)
    finish(fig, out, "d2_slots_and_ablation")


def d3(diag, out):
    rows = read_csv(diag / "A1/d3_router_intervention.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.1, 3.68), layout="constrained")
    conditions = (
        ("other_prefix", "Different prefix", TEAL, -.12),
        ("zero", "Zero context", SLATE, 0),
        ("disjoint_next_best", "Disjoint experts", ORANGE, .12),
    )
    axs[1].axhline(0, color="#a3afbc", ls="--", lw=1)
    for mode, label, color, offset in conditions:
        current = [r for r in rows if r["intervention"] == mode]
        if not current:
            continue
        loops = np.array([int(r["loop"]) for r in current])
        values = lambda k: np.array([float(r[k]) for r in current])
        axs[0].plot(loops + offset, 100*values("topk_overlap"), "o-", label=label, color=color)
        ce = values("anchor_delta_ce")
        lower, upper = values("anchor_low95"), values("anchor_high95")
        errors = [np.maximum(0, ce - lower), np.maximum(0, upper - ce)]
        axs[1].errorbar(loops + offset, ce, yerr=errors, fmt="o", color=color, label=label, capsize=3)
    axs[0].set(title="Change in expert choice", ylabel="Top-4 overlap with original (%)")
    axs[1].set(title="Predictive effect of routing interventions", ylabel="Anchor CE change (nats/target)")
    for ax in axs:
        ax.set(xlabel="Perturbed loop index", xticks=range(6,10))
    axs[0].legend(frameon=False, fontsize=8)
    finish(fig, out, "d3_router_and_prediction")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--diagnostics", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seed-dir", default="seed0")
    args = ap.parse_args()
    diagnostics = args.diagnostics or args.run / "diagnostics"
    output = args.output or args.run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": SLATE,
                         "axes.labelcolor": SLATE, "axes.titlecolor": SLATE, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .24,
                         "svg.fonttype": "none", "svg.hashsalt": "history-readout-routing"})
    curves(args.run, output, args.seed_dir)
    d1(diagnostics, output)
    d2(diagnostics, output)
    d3(diagnostics, output)
