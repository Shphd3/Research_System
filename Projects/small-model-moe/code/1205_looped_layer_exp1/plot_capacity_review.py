"""Compare loop continuation using saved evaluations and the teacher's PPU snapshot."""

import argparse
import csv
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from plot_run import read, write_figure

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


METRICS = {
    "eval/loss": "All targets",
    "eval/low_loss": "Low-frequency targets",
    "eval/sae_rare_loss": "Teacher SAE rare-feature contexts",
}
SAE_MATCHED = ("eval/sae_rare_matched_loss", "eval/sae_control_loss")
COLORS = {1: "#565e70", 2: "#008574", 3: "#1e64b5", 4: "#963b8c"}
INK, MUTED, GRID = "#172635", "#566573", "#dbe3ea"


def evaluations(events):
    return sorted((row for row in events if row["kind"] == "eval"), key=lambda row: row["step"])


def measure(rows, metric, first=0, last=float("inf")):
    return [(row["tokens"] / 1e9, row[metric])
            for row in rows if first <= row["step"] <= last and metric in row]


def line(ax, points, *, color, fixed=False, label=None, break_gap=None):
    if not points:
        return
    x, y = [], []
    for time, loss in points:
        if break_gap is not None and x and time - x[-1] > break_gap:
            x.append(float("nan"))
            y.append(float("nan"))
        x.append(time)
        y.append(loss)
    ax.plot(x, y, color=color, label=label, linewidth=1.65,
            linestyle="--" if fixed else "-", marker="s" if fixed else "o",
            markersize=3.9, markeredgecolor=color,
            markerfacecolor="white" if fixed else color)


def skin(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=MUTED, labelsize=9, pad=5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def title(fig, headline, subtitle):
    fig.text(0.02, 0.983, headline, color=INK, fontsize=21, weight="bold", va="top")
    subtitle_y = 0.983 - 0.39 / fig.get_figheight()
    fig.text(0.02, subtitle_y, subtitle, color=MUTED, fontsize=11, va="top")


def paired_rows(adaptive, controls, fork_steps):
    pairs = []
    for loops, fixed in controls.items():
        fork = fork_steps[loops]
        advanced = {row["tokens"]: row for row in adaptive
                    if row["loops"] == loops + 1 and row["step"] > fork["step"]}
        for row in fixed:
            other = advanced.get(row["tokens"])
            if other is None:
                continue
            for metric in (*METRICS, *SAE_MATCHED):
                if metric in row and metric in other:
                    pairs.append(dict(
                        fixed_loops=loops, extra_loops=loops + 1, step=row["step"],
                        tokens=row["tokens"], tokens_since_fork=row["tokens"] - fork["tokens"],
                        metric=metric, fixed_loss=row[metric], extra_loop_loss=other[metric],
                        fixed_minus_extra=row[metric] - other[metric],
                    ))
    return pairs


def plot_pairs(adaptive, controls, forks, paired, output):
    fig, axs = plt.subplots(3, 3, figsize=(14.8, 8.8), gridspec_kw={"width_ratios": [1.65, 1, 1]})
    fig.subplots_adjust(top=0.836, bottom=0.102, left=0.071, right=0.979, wspace=0.32, hspace=0.5)
    title(fig, "The largest gain came with the second pass",
          "5090 experiment  •  Held-out next-token NLL  •  Each right-hand panel uses its own vertical scale")
    rounds = sorted({row["loops"] for row in adaptive if row["loops"] in COLORS})
    handles = [Line2D([], [], c=COLORS[r], lw=2, marker="o", ms=4, label=f"Adaptive R={r}") for r in rounds]
    handles.append(Line2D([], [], c=MUTED, ls="--", marker="s", mfc="white", ms=4, label="Fixed R continuation"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 0.907),
               ncol=len(handles), frameon=False, fontsize=9.5)
    paired_extent = {r: max(row["tokens_since_fork"] / 1e9 for row in paired if row["fixed_loops"] == r)
                     for r in controls}
    last_token = adaptive[-1]["tokens"] / 1e9
    for index, (metric, name) in enumerate(METRICS.items()):
        left, *right = axs[index]
        for r in rounds:
            line(left, measure([row for row in adaptive if row["loops"] == r], metric),
                 color=COLORS[r], break_gap=0.27)
        for r, rows in controls.items():
            line(left, measure(rows, metric), color=COLORS[r], fixed=True)
        for r, row in forks.items():
            value = row["tokens"] / 1e9
            left.axvline(value, color="#bdc7d0", ls=":", linewidth=1.05)
            if index == 0:
                left.text(value + 0.08, 0.98, f"R={r + 1}", transform=left.get_xaxis_transform(),
                          ha="left", va="top", fontsize=8.5, color=COLORS.get(r + 1, MUTED))
        left.set_title(name, loc="left", color=INK, fontsize=11, weight="bold")
        left.set_ylabel("NLL · nats/token", color=MUTED)
        left.set_xlim(0, last_token * 1.03)
        for r, ax in enumerate(right, start=1):
            entries = [row for row in paired if row["metric"] == metric and row["fixed_loops"] == r]
            ax.axhline(0, color="#9ea9b3", linewidth=0.9)
            if r == 1:
                ax.axvline(paired_extent[2], color="#bdc7d0", ls=":", linewidth=1.05)
            line(ax, [(row["tokens_since_fork"] / 1e9, row["fixed_minus_extra"]) for row in entries],
                 color=COLORS[r + 1])
            ax.set_xlim(-0.05, paired_extent[r] * 1.1)
            if len(entries) == 1:
                ax.text(0.035, 0.92, "One paired evaluation", transform=ax.transAxes, color=MUTED,
                        fontsize=8.5, va="top")
            ax.set_title(f"R={r + 1} gain over fixed R={r}", loc="left", color=INK,
                         fontsize=11, weight="bold")
            ax.set_ylabel("NLL gain", color=MUTED)
        for ax in axs[index]:
            skin(ax)
    axs[-1, 0].set_xlabel("Cumulative training targets (billions)", color=MUTED)
    for ax in axs[-1, 1:]:
        ax.set_xlabel("Training targets since fork (billions)", color=MUTED)
    fig.text(0.02, 0.025, "Gain = fixed R loss − extra-pass loss at the same token count. "
             "The dotted guide in the center marks the common 5k-update budget.",
             color=MUTED, fontsize=10)
    write_figure(fig, output, "01_loss_and_paired_gains")


def slope_rows(adaptive, controls, forks):
    first_r2, first_r3 = (forks[r]["step"] for r in (2, 3))
    end_r2 = controls[2][-1]["step"]
    end_r4 = max(row["step"] for row in adaptive if row["loops"] == 4)
    windows = [
        ("Fixed R=1", 1, controls[1], first_r2 - 5000, first_r2),
        ("Adaptive R=2", 2, adaptive, first_r2 - 5000, first_r2),
        ("Fixed R=2", 2, controls[2], first_r2 + 1000, end_r2),
        ("Adaptive R=3", 3, adaptive, first_r2 + 1000, end_r2),
        ("Late R=3", 3, adaptive, max(first_r2 + 1000, first_r3 - 5000), first_r3),
        ("Early R=4", 4, adaptive, first_r3 + 1000, end_r4),
    ]
    values = []
    for name, loops, source, first, last in windows:
        for metric in METRICS:
            points = measure([row for row in source if row["loops"] == loops], metric, first, last)
            secants = [(loss_a - loss_b) / (token_b - token_a)
                       for (token_a, loss_a), (token_b, loss_b) in combinations(points, 2)]
            values.append(dict(window=name, loops=loops, first_step=first, last_step=last, metric=metric,
                               n_eval=len(points), decline_per_billion=median(secants) if secants else None))
    return values


def plot_slopes(adaptive, forks, slopes, output):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.4), gridspec_kw={"height_ratios": [1, 1.18]})
    fig.subplots_adjust(top=0.823, bottom=0.13, left=0.185, right=0.977, wspace=0.28, hspace=0.58)
    title(fig, "Did the loss keep falling after the fourth pass?",
          "Above: late held-out history  •  Below: fitted decline across multiple points  •  Positive means improving")
    fig.legend(handles=[Line2D([], [], c=COLORS[r], marker="o", ms=4, label=f"Adaptive R={r}")
                        for r in (3, 4)], loc="upper right", bbox_to_anchor=(0.984, 0.891),
               ncol=2, fontsize=9.5, frameon=False)
    plateau = forks[3]
    for column, (metric, name) in enumerate(METRICS.items()):
        levels, rates = axs[:, column]
        for r in (3, 4):
            rows = [row for row in adaptive if row["loops"] == r]
            line(levels, measure(rows, metric, plateau["step"] - 5000), color=COLORS[r])
        levels.axvline(plateau["tokens"] / 1e9, ls=":", color=MUTED, linewidth=1.1)
        if metric == "eval/loss":
            levels.axhline(plateau["plateau/loss"] - 0.01, color="#bf8128", ls="--", linewidth=1.15)
            levels.text(0.03, 0.89, "R=3 plateau − 0.01", fontsize=8.5, color="#9a5b13",
                        transform=levels.transAxes)
        levels.set_title(name, loc="left", color=INK, fontsize=11, weight="bold")
        levels.set_xlabel("Cumulative training targets (billions)", color=MUTED)
        if column == 0:
            levels.set_ylabel("NLL · nats/token", color=MUTED)
        skin(levels)
        selected = [row for row in slopes if row["metric"] == metric]
        y = [7.5, 6.5, 4.9, 3.9, 2.3, 1.3]
        skin(rates)
        rates.grid(False, axis="y")
        rates.axvline(0, color="#98a6b1", lw=1)
        for position in (3.1, 5.7):
            rates.axhline(position, color=GRID, lw=0.8)
        for position, row in zip(y, selected):
            value = row["decline_per_billion"]
            color = COLORS[row["loops"]]
            if value is None:
                rates.text(0.06, position, "Too few points", fontsize=8.5, color=MUTED,
                           va="center", transform=rates.get_yaxis_transform())
                continue
            fixed = row["window"].startswith("Fixed")
            rates.plot([0, value], [position, position], color=color, alpha=0.4, lw=1.3)
            rates.scatter(value, position, s=38, facecolor="white" if fixed else color,
                          edgecolor=color, marker="s" if fixed else "o", zorder=4)
        rates.margins(x=0.25)
        rates.set_ylim(0.6, 8.15)
        rates.set_yticks(y, [
            f'{row["window"]}  ·  {row["first_step"] // 1000}–{row["last_step"] // 1000}k'
            if column == 0 else "" for row in selected
        ])
        rates.set_xlabel("NLL decline per 1B training targets", color=MUTED)
    fig.text(0.02, 0.048, "Slope = median of slopes between evaluation points in each window. "
             "The last two rows use different tokens and are descriptive only.",
             fontsize=9.5, color=MUTED)
    write_figure(fig, output, "02_late_loss_and_slopes")


def plot_teacher(snapshot, output):
    logged = snapshot["data"]
    series = {name: {row["step"]: row["value"] for row in logged.get(name, {}).get("points", [])}
              for name in ("scheduled_loop_eval_loss", "independent_8_eval_loss",
                           "scheduled_loop_plateau_loss")}
    looped, baseline, switches = series.values()
    if not looped or not baseline:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(top=0.77, bottom=0.23, left=0.075, right=0.978, wspace=0.29)
    title(fig, "Li Shang's scheduled loop run and eight-layer baseline",
          "Live dashboard measurements  •  262,144 targets per update  •  Nominal token budgets aligned")
    line(left, [(s / 1000, v) for s, v in sorted(looped.items())], color=COLORS[3],
         label="Shared block, +1 pass every 10k")
    line(left, [(s / 1000, v) for s, v in sorted(baseline.items())], color=COLORS[2], fixed=True,
         label="Eight independent layers")
    for step in switches:
        left.axvline(step / 1000, ls=":", color="#bdc7d0", lw=0.95)
    left.set_ylabel("Held-out NLL · nats/token", color=MUTED)
    left.legend(loc="upper right", fontsize=8.6, frameon=False)
    grads = logged.get("independent_8_train_grad_norm", {}).get("points", [])
    samples = [(row["step"] / 1000, row["value"]) for row in sorted(grads, key=lambda row: row["step"])
               if row["value"] > 0]
    if samples:
        right.scatter(*zip(*samples), color=COLORS[2], alpha=0.46, linewidth=0, s=12)
        right.set_title("Eight-layer gradient spike", loc="left", color=INK, fontsize=11, weight="bold")
        right.set_ylabel("Gradient norm before clipping", color=MUTED)
        right.axvspan(9.5, 10, color="#e7b45a", alpha=0.2, lw=0)
    else:
        right.axhline(0, color="#9ea9b3", lw=0.9)
        common = sorted(looped.keys() & baseline.keys())
        line(right, [(s / 1000, baseline[s] - looped[s]) for s in common], color=COLORS[3])
        right.set_title("Gap at the same update", loc="left", color=INK, fontsize=11, weight="bold")
        right.set_ylabel("Independent − shared NLL", color=MUTED)
    for ax in (left, right):
        skin(ax)
        ax.set_xlabel("Training updates (thousands)", color=MUTED)
    if samples:
        right.set_yscale("log")
    fig.text(0.02, 0.048, "Dotted lines denote scheduled pass additions. "
             "The eight-layer loss jump at 10k needs a run check before interpreting the gap.",
             color=MUTED, fontsize=9.5)
    write_figure(fig, output, "03_teacher_ppu_comparison")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--teacher-snapshot", type=Path)
    args = parser.parse_args()
    events = read(args.run / "main/log.jsonl")
    adaptive = evaluations(events)
    for replay in json.loads((args.run / "teacher_sae/points.json").read_text()):
        if replay["kind"] != "eval":
            continue
        matching = next((row for row in adaptive if (row["step"], row["loops"]) ==
                         (replay["step"], replay["loops"])), None)
        if matching is not None:
            for key, value in replay.items():
                if key.startswith("eval/sae"):
                    matching.setdefault(key, value)
        else:
            adaptive.append(replay)
    adaptive.sort(key=lambda row: row["step"])
    controls = {r: evaluations(read(args.run / f"fixed_r{r}_parallel/log.jsonl")) for r in (1, 2)}
    forks = {row["loops"]: row for row in events if row["kind"] == "plateau"}
    paired = paired_rows(adaptive, controls, forks)
    slopes = slope_rows(adaptive, controls, forks)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_pairs(adaptive, controls, forks, paired, args.output)
    plot_slopes(adaptive, forks, slopes, args.output)
    if args.teacher_snapshot is not None:
        plot_teacher(json.loads(args.teacher_snapshot.read_text()), args.output)
    write_csv(args.output / "paired_gains.csv", paired)
    write_csv(args.output / "loss_slopes.csv", slopes)
    observations = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "latest_train": next(row for row in reversed(events) if row["kind"] == "train"),
        "latest_evaluations": {name: rows[-1] for name, rows in
                               (("adaptive", adaptive), ("fixed_r1", controls[1]), ("fixed_r2", controls[2]))},
        "plateaus": list(forks.values()),
    }
    (args.output / "local_snapshot.json").write_text(json.dumps(observations, indent=2) + "\n")


if __name__ == "__main__":
    main()
