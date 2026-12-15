"""Make manuscript figures from audited Loop losses and frozen SAE frequency bands."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_run import read
from replay_pairwise_checkpoints import FORKS, TARGETS_PER_UPDATE


WIDTH_IN = 178 / 25.4
BLUE = "#0072B2"
ORANGE = "#B85317"
TEAL = "#157265"
TEXT = "#18242D"
REF = "#7B858E"
GRID = "#E1E7EB"
FIXED_STYLE = dict(color=ORANGE, ls=(0, (4, 2.3)), marker="s", mfc="white", mew=.7, ms=2.75, lw=1.18)
ADDED_STYLE = dict(color=BLUE, ls="-", marker="o", mec=BLUE, ms=2.6, lw=1.25)


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def use_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0, "mathtext.fontset": "dejavusans",
        "axes.labelsize": 8.0, "axes.titlesize": 8.0, "axes.linewidth": .65,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 7.0,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.formatter.useoffset": False,
    })


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=.60, pad=2.4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.48)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))


def panel(ax, label, x=-.13):
    ax.text(x, 1.081, f"({label})", transform=ax.transAxes,
            fontweight="bold", ha="left", va="center", fontsize=9.2, clip_on=False)


def save(fig, output, stem):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def load_training(run, source):
    rows = [r for r in csv_rows(source / "paired_eval_nll.csv") if r["metric"] == "eval/loss"]
    budget = csv_rows(source / "paired_equal_budget_nll.csv")
    audit = json.loads((source / "pairwise_acceptance.json").read_text())["pairs"]
    events = read(run / "main/log.jsonl") + read(run / "paired_r4_finish/log.jsonl")
    points = {(r["step"], r["loops"]): r["eval/loss"] for r in events if r["kind"] == "eval"}
    switch = {(r["step"], r["loops"]): r["eval/loss_after_add"] for r in events if r["kind"] == "loop_added"}
    before = sorted((step, value) for (step, loops), value in points.items()
                    if loops == 1 and step <= FORKS[0][1])
    assert before and before[-1][0] == FORKS[0][1]
    phases = []
    for r, start, end, *_ in FORKS:
        part = [x for x in rows if int(x["fixed_depth"]) == r]
        steps = np.asarray([int(x["step"]) for x in part])
        fixed, added, gain = (np.asarray([float(x[k]) for x in part])
                              for k in ("fixed_nll", "added_nll", "gain"))
        result = audit[f"{r}-{r+1}"]
        assert (result["fork_step"], result["end_step"], result["paired_evaluations"]) == (start, end, len(part))
        assert not result["missing_fixed_evals"] and not result["missing_added_evals"]
        assert all(int(x["fork_step"]) == start and int(x["added_depth"]) == r+1 for x in part)
        np.testing.assert_array_equal(steps, np.arange(start+1000, end+1, 1000))
        np.testing.assert_allclose(added, [points[step, r+1] for step in steps], atol=1e-12, rtol=0)
        np.testing.assert_allclose(fixed-added, gain, atol=1e-12, rtol=0)
        np.testing.assert_allclose([fixed[-1], added[-1]],
                                   [result["reference_nll"], result["added_nll"]], atol=1e-12, rtol=0)
        equal = [x for x in budget if x["metric"] == "eval/loss" and int(x["fixed_depth"]) == r
                 and int(x["updates_since_fork"]) == 10000]
        assert len(equal) == 1
        selected = np.flatnonzero(steps == start+10000).item()
        np.testing.assert_allclose([fixed[selected], added[selected], gain[selected]],
                                   [float(equal[0][k]) for k in ("fixed_nll", "added_nll", "gain")],
                                   atol=1e-12, rtol=0)
        phases.append(dict(r=r, start=start, end=end, steps=steps, fixed=fixed, added=added, gain=gain,
                           shared=points[start, r], immediate=switch[start, r+1],
                           gain_10k=float(gain[selected])))
    return before, phases


def training_csv(before, phases):
    def row(role, step, depth, value, start=None):
        return dict(role=role, step=int(step), loops=depth, nll=float(value), fork_step=start,
                    updates_from_fork=None if start is None else int(step-start),
                    cumulative_targets=int(step)*TARGETS_PER_UPDATE)

    rows = [row("pre_fork", step, 1, value) for step, value in before]
    for phase in phases:
        r, start = phase["r"], phase["start"]
        rows.extend([row("shared_fork", start, r, phase["shared"], start),
                     row("immediate_added", start, r+1, phase["immediate"], start)])
        for role, depth in (("fixed", r), ("added", r+1)):
            rows.extend(row(role, step, depth, value, start)
                        for step, value in zip(phase["steps"], phase[role]))
    return rows


def plot_training(before, phases, output):
    fig = plt.figure(figsize=(WIDTH_IN, 4.38))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.17, 1], left=.106, right=.982,
                          top=.847, bottom=.129, wspace=.39, hspace=.64)
    full = fig.add_subplot(gs[0, :])
    style(full)
    panel(full, "a", x=-.034)
    x, y = np.asarray(before).T
    full.plot(x/1000, y, color=REF, lw=1.08, marker="o", ms=2.4, zorder=2)
    for phase in phases:
        start = phase["start"]/1000
        full.axvline(start, color=REF, lw=.58, ls=":", alpha=.85, zorder=1)
        full.plot([start, start], [phase["shared"], phase["immediate"]], color=BLUE,
                  lw=.74, ls=":", alpha=.80, zorder=2)
        full.plot(np.r_[start, phase["steps"]/1000], np.r_[phase["immediate"], phase["added"]],
                  **ADDED_STYLE, markevery=range(1, len(phase["steps"])+1))
        full.plot(np.r_[start, phase["steps"]/1000], np.r_[phase["shared"], phase["fixed"]],
                  **FIXED_STYLE, markevery=range(1, len(phase["steps"])+1))
        full.plot(start, phase["immediate"], marker="D", mfc="white", mec=BLUE, ms=3.6, mew=.85, zorder=5)
    limits = (0, *(x["start"]/1000 for x in phases), phases[-1]["end"]/1000)
    for k, (left, right) in enumerate(zip(limits, limits[1:]), 1):
        full.text((left+right)/2, 1.044, f"R = {k}", transform=full.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=7.55, color=TEXT, fontweight="semibold")
    full.set_xlim(0, 52.2)
    full.set_xticks([0, 10, 20, 30, 40, 50])
    full.set_ylabel("Held-out NLL (nats/token)")
    full.set_xlabel("Training updates (thousands)")
    full.margins(y=.10)
    for i, phase in enumerate(phases):
        ax = fig.add_subplot(gs[1, i])
        style(ax)
        panel(ax, "bcd"[i])
        r = phase["r"]
        ax.set_title(f"R = {r} vs. {r+1}", fontweight="semibold", pad=4)
        x = (phase["steps"]-phase["start"])/1000
        ax.axvline(10, color=REF, lw=.65, ls=":", zorder=1)
        ax.plot(np.r_[0, x], np.r_[phase["shared"], phase["fixed"]],
                **FIXED_STYLE, markevery=range(1, len(x)+1))
        ax.plot(x, phase["added"], **ADDED_STYLE)
        ax.plot(0, phase["shared"], marker="D", color=TEXT, ms=3.55, zorder=5)
        ax.set_xlim(-.40, 13.47)
        ax.set_xticks([0, 5, 10])
        ax.margins(y=.15)
        if i == 0:
            ax.set_ylabel("Held-out NLL (nats/token)")
    fig.text(.55, .039, "Updates after fork (thousands)", ha="center")
    fig.legend(handles=[
        Line2D([], [], color=REF, lw=1.08, label="Before first fork"),
        Line2D([], [], **FIXED_STYLE, label="Fixed loops"),
        Line2D([], [], **ADDED_STYLE, label="Add one loop"),
        Line2D([], [], ls="none", marker="D", mfc="white", mec=BLUE, ms=3.6, label="Immediate switch"),
    ], loc="upper center", bbox_to_anchor=(.55, .991), ncol=4, frameon=False,
       columnspacing=1.40, handlelength=1.90, borderaxespad=0)
    save(fig, output, "fig1_loop_loss")


def load_frequency(source):
    rows = csv_rows(source / "frequency_band_losses.csv")
    report = json.loads((source / "frequency_band_summary.json").read_text())
    phases = []
    for r, start, end, *_ in FORKS:
        name = f"R={r} vs R={r+1}"
        part = [x for x in rows if x["stage"] == name and int(x["end_step"]) == end]
        assert all(int(x["start_step"]) == start for x in part)
        assert [int(x["band"]) for x in part] == list(range(1, 17))
        assert sum(int(x["features"]) for x in part) == report["supported_features"]
        v = {k: np.asarray([float(x[k]) for x in part]) for k in (
            "raw_gain", "adjusted_gain", "raw_sim95_lo", "raw_sim95_hi",
            "adjusted_sim95_lo", "adjusted_sim95_hi", "fixed_nll", "added_nll")}
        np.testing.assert_allclose(v["fixed_nll"]-v["added_nll"], v["raw_gain"], atol=2e-7, rtol=0)
        assert (v["raw_sim95_lo"] > 0).all()
        for metric in ("raw", "adjusted"):
            assert (v[f"{metric}_sim95_lo"] <= v[f"{metric}_gain"]).all()
            assert (v[f"{metric}_sim95_hi"] >= v[f"{metric}_gain"]).all()
        contrast = next(s for s in report["contrasts"] if s["stage"] == name)
        for metric in ("raw", "adjusted"):
            np.testing.assert_allclose(v[f"{metric}_gain"][0]-v[f"{metric}_gain"][-1],
                                       contrast[f"lowest_minus_highest_{metric}_gain"], atol=1e-12, rtol=0)
        phases.append(dict(r=r, start=start, end=end, rows=part, values=v, contrast=contrast))
    return phases, report


def plot_frequency(phases, output):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 3.55))
    fig.subplots_adjust(left=.112, right=.975, top=.913, bottom=.172, wspace=.42, hspace=.45)
    bins = np.arange(1, 17)
    for col, phase in enumerate(phases):
        r, end = phase["r"], phase["end"]
        for row, (metric, color) in enumerate((("raw", BLUE), ("adjusted", TEAL))):
            ax = axes[row, col]
            style(ax)
            panel(ax, "abcdef"[row*3+col])
            if row == 0:
                ax.set_title(f"R = {r} vs. {r+1} at {end//1000}k", fontweight="semibold", pad=4)
            data = phase["values"]
            y, lo, hi = (data[k] for k in (f"{metric}_gain", f"{metric}_sim95_lo", f"{metric}_sim95_hi"))
            ax.axhline(0, color=REF, lw=.68, ls=(0, (3, 2)), zorder=1)
            ax.errorbar(bins, y, yerr=[y-lo, hi-y], color=color, lw=1.02, elinewidth=.72,
                        marker="o", ms=2.35, capsize=1.35, capthick=.68, zorder=3)
            y0, y1 = min(0., lo.min()), max(0., hi.max())
            span = y1-y0
            ax.set_ylim(y0-.07*span, y1+.12*span)
            ax.set_xlim(.42, 16.58)
            ax.set_xticks([1, 4, 8, 12, 16])
            ax.tick_params(labelbottom=row==1)
            if col == 0:
                ax.set_ylabel(("Raw gain" if row == 0 else "Target-centered gain") + "\n(nats/token)")
    fig.text(.545, .061, "Teacher SAE activation-frequency bin (low to high)", ha="center")
    save(fig, output, "fig2_feature_frequency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("paired_source", type=Path)
    parser.add_argument("frequency_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    use_style()
    pre, training = load_training(args.run, args.paired_source)
    frequency, receipt = load_frequency(args.frequency_source)
    plot_training(pre, training, args.output)
    plot_frequency(frequency, args.output)
    table(args.output / "fig1_loss_points.csv", training_csv(pre, training))
    table(args.output / "fig2_frequency_bins.csv", [row for phase in frequency for row in phase["rows"]])
    stats = dict(targets_per_update=TARGETS_PER_UPDATE,
                 feature_scoring={k: receipt[k] for k in ("aligned_positions", "heldout_sequences", "supported_features")},
                 stages=[
                     dict(fixed_loops=t["r"], start_step=t["start"], end_step=t["end"],
                          common_nll=t["shared"], immediate_added_nll=t["immediate"],
                          endpoint_fixed_nll=float(t["fixed"][-1]), endpoint_added_nll=float(t["added"][-1]),
                          gain_at_10000_updates=t["gain_10k"], gain_at_endpoint=float(t["gain"][-1]),
                          **f["contrast"])
                     for t, f in zip(training, frequency)
                 ])
    (args.output / "figure_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Verified three audited forks, three 10k comparisons, and the 48 primary teacher-frequency estimates.")


if __name__ == "__main__":
    main()
