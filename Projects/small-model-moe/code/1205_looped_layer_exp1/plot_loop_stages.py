"""Plot the full loop training path and matched K/V anisotropy comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot_kv_loop_review import (
    INK, MUTED, ROUNDS, geometry_tables, header, heading, overlap, spectra_rows, style, table,
)
from plot_run import fixed_r1_directory, read, write_figure

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter


TARGETS_PER_UPDATE = 262144
FORK_COLOR = "#b5c3cb"
PASS_AXES = (("key", "K"), ("val", "V"))


def step_tokens(step):
    return step * TARGETS_PER_UPDATE / 1e9


def color(pass_id):
    return ROUNDS[pass_id - 1] if pass_id <= len(ROUNDS) else plt.cm.tab10((pass_id - 1) % 10)


def evals(events):
    return sorted((event for event in events if event["kind"] == "eval"), key=lambda event: event["step"])


def checked_forks(events, adaptive, controls):
    for row in [*adaptive, *(row for run in controls.values() for row in run)]:
        assert row["tokens"] == row["step"] * TARGETS_PER_UPDATE
    forks = []
    for event in sorted((e for e in events if e["kind"] == "loop_added"), key=lambda e: e["step"]):
        r, start = event["loops"] - 1, event["step"]
        old = next(row for row in adaptive if row["step"] == start and row["loops"] == r)
        added = [row for row in adaptive if row["step"] > start and row["loops"] == r + 1]
        reference = {row["step"]: row for row in controls.get(r, []) if row["loops"] == r}
        pairs = [(row, reference[row["step"]]) for row in added if row["step"] in reference]
        forks.append(dict(old=old, immediate=event, added=added, reference=reference, pairs=pairs,
                          end_step=added[-1]["step"] if added else start))
    return forks


def plot_loss(adaptive, forks, output):
    fig = plt.figure(figsize=(13.2, 8.05))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.42, 1], left=0.073, right=0.968,
                           top=0.803, bottom=0.114, wspace=0.32, hspace=0.45)
    full = fig.add_subplot(grid[0, :])
    header(fig, "Next-token loss across all loop stages",
           "Overall held-out NLL  •  262,144 training targets per update  •  Fixed-depth controls branch from the same checkpoints")
    handles = [Line2D([], [], c=color(r), lw=2, marker="o", ms=4, label=f"Main R={r}")
               for r in sorted({row["loops"] for row in adaptive})]
    handles += [
        Line2D([], [], c=MUTED, lw=1.5, ls="--", marker="s", mfc="white", ms=4, label="Fixed-depth continuation"),
        Line2D([], [], c=MUTED, ls="none", marker="D", mfc="white", ms=5, label="Immediately after adding a pass"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.014, 0.897), frameon=False,
               ncol=len(handles), fontsize=9)
    style(full)
    x_end = step_tokens(max([adaptive[-1]["step"], *[step for fork in forks for step in fork["reference"]]]))
    full.set_xlim(-0.06, x_end * 1.027)
    full.set_xlabel("Cumulative training targets (billions)")
    full.set_ylabel("Held-out NLL (nats/token)")
    top = full.secondary_xaxis("top", functions=(lambda x: x / step_tokens(1000),
                                                  lambda k: k * step_tokens(1000)))
    top.xaxis.set_major_locator(MaxNLocator(6))
    top.set_xlabel("Optimizer updates (thousands)", color=MUTED, labelpad=5)
    top.tick_params(length=0, labelsize=9, colors=MUTED)
    top.spines["top"].set_visible(False)

    rows = [row for row in adaptive if row["loops"] == 1]
    full.plot([step_tokens(row["step"]) for row in rows], [row["eval/loss"] for row in rows],
              c=color(1), lw=1.9, marker="o", ms=3.5)
    for i, fork in enumerate(forks):
        old, instant = fork["old"], fork["immediate"]
        start, r = old["step"], old["loops"]
        before, after = old["eval/loss"], instant["eval/loss_after_add"]
        start_x = step_tokens(start)
        full.axvline(start_x, c=FORK_COLOR, ls=":", lw=0.95)
        full.plot([start_x, start_x], [before, after], c=color(r + 1), ls=":", lw=1.5)
        full.scatter(start_x, after, marker="D", facecolors="white", edgecolors=color(r + 1), s=27, zorder=5)
        full.plot([start_x, *[step_tokens(row["step"]) for row in fork["added"]]],
                  [after, *[row["eval/loss"] for row in fork["added"]]], c=color(r + 1),
                  lw=1.85, marker="o", markevery=range(1, len(fork["added"]) + 1), ms=3.5)
        if i >= 3:
            continue
        ax = fig.add_subplot(grid[1, i])
        style(ax)
        added = fork["added"]
        reference = list(fork["reference"].values())
        for a, offset, points in ((full, 0, reference), (ax, start, reference)):
            if points:
                a.plot([step_tokens(row["step"] - offset) for row in points], [row["eval/loss"] for row in points],
                       c=color(r), lw=1.6, ls="--", marker="s", mfc="white", ms=3.8)
        if added:
            ax.plot([step_tokens(row["step"] - start) for row in added], [row["eval/loss"] for row in added],
                    c=color(r + 1), lw=1.65, marker="o", ms=3.6)
        ax.scatter([0], [before], c=INK, s=24, marker="D", zorder=5)
        pairs = fork["pairs"]
        if pairs:
            matched_updates = pairs[-1][0]["step"] - start
            status = f"{matched_updates // 1000}k paired updates"
            if pairs[-1][0]["step"] < fork["end_step"]:
                ax.axvline(step_tokens(matched_updates), c=FORK_COLOR, ls=":", lw=1.15)
                ax.axvspan(step_tokens(matched_updates), step_tokens(fork["end_step"] - start), color="#edf1f4")
        else:
            status = "Fixed control has no evals"
        ax.text(0.97, 0.96, status, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.4, color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2})
        heading(ax, "abc"[i], f"R={r} vs R={r + 1} · from {start // 1000}k")
        ax.margins(y=0.18)
        ax.set_xlabel("Targets since fork (billions)")
        ax.set_ylabel("Held-out NLL (nats/token)")
    fig.text(0.017, 0.034, "Bottom panels zoom in on the post-fork training trajectory. "
             "Their filled diamonds mark the common checkpoints at the original depth.",
             fontsize=8.8, color=MUTED)
    write_figure(fig, output, "01_full_loop_loss")


def plot_native_spectra(main, forks, output):
    final_step, depth, last = main[-1]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), gridspec_kw={"width_ratios": [1.05, 1.05, 1]})
    fig.subplots_adjust(top=0.816, bottom=0.12, left=0.075, right=0.97, wspace=0.32, hspace=0.48)
    header(fig, "Anisotropy of each loop's K and V",
           "Centered covariance on the same 32 held-out sequences  •  131,072 token positions per evaluation")
    fig.legend(handles=[Line2D([], [], c=color(r), lw=1.9, marker="o", ms=4, label=f"Pass {r}")
                        for r in range(1, depth + 1)],
               frameon=False, loc="upper left", bbox_to_anchor=(0.014, 0.892), ncol=depth, fontsize=9.5)
    for i, (kind, label) in enumerate(PASS_AXES):
        leader, rank, spectrum = axes[i]
        for j, (ax, metric) in enumerate(((leader, "top1"), (rank, "erank"))):
            style(ax)
            for r in range(1, depth + 1):
                values = [(step_tokens(step), parts[kind, r][metric])
                          for step, _, parts in main if (kind, r) in parts]
                ax.plot(*zip(*values), c=color(r), lw=1.7, marker="o", ms=2.5)
            for fork in forks:
                ax.axvline(step_tokens(fork["old"]["step"]), c=FORK_COLOR, ls=":", lw=1)
            ax.set_xlim(-0.05, step_tokens(final_step) * 1.025)
            ax.set_xlabel("Cumulative training targets (billions)")
            if j == 0:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            heading(ax, "abde"[i * 2 + j], f"{label} · {'leading direction share' if j == 0 else 'effective rank'}")
        style(spectrum)
        for r in range(1, depth + 1):
            p = last[kind, r]["p"]
            kept = p > 0
            spectrum.plot(np.arange(1, p.size + 1)[kept], p[kept], c=color(r), lw=1.75)
        spectrum.set(xscale="log", yscale="log", xlim=(1, 1024), xlabel="Eigenvalue index",
                     ylabel="Fraction of centered variance")
        heading(spectrum, "cf"[i], f"{label} · spectrum at {final_step // 1000}k")
    fig.text(0.017, 0.033, "Dotted vertical lines mark a pass addition. A new pass first appears at that "
             "checkpoint before any further optimization.", color=MUTED, fontsize=8.9)
    write_figure(fig, output, "02_each_loop_kv_anisotropy")


def spectral_pairs(main, fixed, forks):
    native = {step: parts for step, _, parts in main}
    comparisons = []
    for fork in forks:
        r, start = fork["old"]["loops"], fork["old"]["step"]
        control = fixed.get(r, {})
        if not control:
            continue
        for step in [start, *[a["step"] for a, _ in fork["pairs"] if a["step"] in control and a["step"] in native]]:
            for kind, _ in PASS_AXES:
                for pass_id in range(1, r + 1):
                    later = native[step][kind, pass_id]
                    earlier = (native[start] if step == start else control[step])[kind, pass_id]
                    values = dict(fixed_loops=r, added_loops=r + 1, step=step, valid_tokens=step * TARGETS_PER_UPDATE,
                                  pass_id=pass_id, tensor=kind,
                                  source="common_checkpoint" if step == start else "paired_dumps")
                    for metric in ("top1", "erank", "dim90", "mean_energy_share"):
                        values[f"fixed_{metric}"] = earlier[metric]
                        values[f"added_{metric}"] = later[metric]
                        values[f"delta_{metric}"] = later[metric] - earlier[metric]
                    values["cross_run_top32_overlap"] = overlap(earlier["pc"], later["pc"], 32)
                    comparisons.append(values)
    return comparisons


def plot_matched_kv(comparisons, output):
    if not comparisons:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.85))
    fig.subplots_adjust(top=0.804, bottom=0.126, left=0.083, right=0.975, wspace=0.26, hspace=0.49)
    header(fig, "What changed in the same pass after adding another one?",
           "At the same total training tokens, compare each pass present in both arms")
    shared = sorted({row["pass_id"] for row in comparisons})
    fig.legend(handles=[Line2D([], [], c=color(r), lw=1.9, marker="o", ms=4, label=f"Pass {r} in both arms")
                        for r in shared], frameon=False, loc="upper left", bbox_to_anchor=(0.014, 0.884),
               ncol=len(shared), fontsize=9.5)
    arms = sorted({row["fixed_loops"] for row in comparisons})
    domain = [step_tokens(row["step"]) for row in comparisons]
    for i, (kind, label) in enumerate(PASS_AXES):
        for j, (metric, axis_label) in enumerate((("top1", "Leading direction share"), ("erank", "Effective rank"))):
            ax = axes[i, j]
            style(ax)
            ax.axhline(0, color="#8b9faa", lw=0.85)
            for r in arms:
                entries = [row for row in comparisons if row["fixed_loops"] == r and row["tensor"] == kind]
                limits = (step_tokens(entries[0]["step"]), step_tokens(entries[-1]["step"]))
                if r != arms[0]:
                    ax.axvspan(*limits, color="#edf4f8", zorder=0)
                    ax.axvline(limits[0], color=FORK_COLOR, ls=":", lw=0.95)
                if i == 0:
                    ax.text(sum(limits) / 2, 0.97, f"R={r + 1} vs fixed R={r}",
                            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.2, color=MUTED,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1})
                for pass_id in range(1, r + 1):
                    vals = [(step_tokens(row["step"]), row[f"delta_{metric}"] * (100 if j == 0 else 1))
                            for row in entries if row["pass_id"] == pass_id]
                    ax.plot(*zip(*vals), c=color(pass_id), lw=1.65, marker="o", ms=3.4)
            ax.set_xlim(min(domain) - 0.06, max(domain) + 0.1)
            ax.margins(y=0.22)
            if j == 0:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} pp"))
            heading(ax, "abcd"[i * 2 + j], f"{label} · {axis_label}")
            ax.set(xlabel="Cumulative training targets (billions)", ylabel="Added-pass arm − fixed arm")
    fig.text(0.017, 0.038, "Both arms inherit the same geometry at each fork. "
             "The newly added pass has no counterpart in the fixed-depth arm.", color=MUTED, fontsize=8.9)
    write_figure(fig, output, "03_matched_pass_anisotropy")


def write_loss_data(adaptive, forks, controls, output):
    rows = [dict(arm="main", event=row["kind"], step=row["step"], valid_tokens=row["tokens"],
                 loops=row["loops"], loss=row["eval/loss"])
            for row in adaptive]
    for r, control in controls.items():
        rows.extend(dict(arm=f"fixed_r{r}", event="eval", step=row["step"], valid_tokens=row["tokens"],
                         loops=r, loss=row["eval/loss"]) for row in control)
    coverage, paired = [], []
    for fork in forks:
        entry = fork["immediate"]
        r = fork["old"]["loops"]
        rows.append(dict(arm="main", event="added_before_updates", step=entry["step"], valid_tokens=entry["tokens"],
                         loops=entry["loops"], loss=entry["eval/loss_after_add"]))
        pair = fork["pairs"]
        for adaptive_row, fixed in pair:
            paired.append(dict(fixed_r=r, added_r=r+1, step=fixed["step"], valid_tokens=fixed["tokens"],
                               fixed_loss=fixed["eval/loss"], added_loss=adaptive_row["eval/loss"],
                               fixed_minus_added=fixed["eval/loss"] - adaptive_row["eval/loss"]))
        coverage.append(dict(fixed_r=r, added_r=r+1, common_checkpoint=fork["old"]["step"],
                             main_stage_last_eval=fork["end_step"], paired_points=len(pair),
                             paired_last_step=pair[-1][0]["step"] if pair else None))
    table(output / "overall_loss.csv", sorted(rows, key=lambda row: (row["step"], row["arm"])))
    table(output / "matched_loss.csv", paired)
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    events = read(args.run / "main/log.jsonl")
    adaptive = evals(events)
    root = {1: fixed_r1_directory(args.run), 2: args.run / "fixed_r2_parallel",
            3: args.run / "fixed_r3_parallel"}
    controls = {r: evals(read(folder / "log.jsonl")) for r, folder in root.items()}
    forks = checked_forks(events, adaptive, controls)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_loss(adaptive, forks, args.output)
    write_loss_data(adaptive, forks, controls, args.output)
    available = [int(path.stem[4:]) for path in (args.run / "main/svd").glob("step*.pt")]
    primary = spectra_rows(args.run / "main/svd", max(s for s in available if s <= adaptive[-1]["step"]))
    plot_native_spectra(primary, forks, args.output)
    geometry_tables(primary, args.output)
    fixed = {}
    for r, folder in root.items():
        paths = list((folder / "svd").glob("step*.pt"))
        if controls[r] and paths:
            through = max(int(path.stem[4:]) for path in paths)
            fixed[r] = {step: spectra for step, _, spectra in spectra_rows(folder / "svd", through)}
    measurements = spectral_pairs(primary, fixed, forks)
    table(args.output / "matched_kv_anisotropy.csv", measurements)
    plot_matched_kv(measurements, args.output)


if __name__ == "__main__":
    main()
