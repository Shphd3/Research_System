"""Plot the matched stage, teacher-feature, and Q/K/V spectrum measurements."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np

from pairwise_geometry import TENSORS, WEIGHTS, collect_pairs, main_timeline, paired_trajectory, tables
from plot_kv_loop_review import INK, MUTED, header, overlap, style, table
from plot_loop_stages import checked_forks, color, evals, plot_loss, step_tokens
from plot_run import read, write_figure
from replay_pairwise_checkpoints import FORKS

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


METRICS = {"eval/loss": "All targets", "eval/low_loss": "Low-frequency targets",
           "eval/sae_rare_loss": "Teacher low-feature contexts"}
LOW, HIGH = "#aa4c2f", "#2263a7"
REFERENCE = "#ccd6de"


def rank_energy(p):
    """Prefix fraction of normalized variance or weight energy."""
    return np.arange(1, len(p) + 1), np.cumsum(p)


def learn_slope(steps, measurements):
    return median((b - a) / step_tokens(y - x)
                  for (x, a), (y, b) in combinations(zip(steps, measurements), 2))


def losses(run, features):
    events = read(run / "main/log.jsonl") + read(run / "paired_r4_finish/log.jsonl")
    adaptive = evals(events)
    controls = {r: evals(read(run / arm / "log.jsonl")) for r, _, _, arm, _ in FORKS}
    for r, _, endpoint, _, _ in FORKS:
        phase = features.get(f"{r}-{r + 1}")
        if not phase:
            continue
        endpoint_sae = phase["groups"]["sae_low"]
        for record in controls[r]:
            if record["step"] == endpoint:
                record.setdefault("eval/sae_rare_loss", endpoint_sae["fixed_nll"])
        for record in adaptive:
            if record["step"] == endpoint and record["loops"] == r + 1:
                record.setdefault("eval/sae_rare_loss", endpoint_sae["added_nll"])
    return adaptive, checked_forks(events, adaptive, controls)


def plot_gap(forks, output):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), sharex=False)
    fig.subplots_adjust(top=0.73, left=0.076, right=0.98, bottom=0.20, wspace=0.32)
    header(fig, "Loss advantage of one additional pass",
           "Fixed depth − added pass  •  Same checkpoint, target count, and holdout")
    colors = ("#172833", "#a24e2d", "#0b8177")
    handles = []
    rows, slopes = [], []
    for axis, fork in zip(axes, forks):
        style(axis)
        axis.axhline(0, color=REFERENCE, linewidth=1)
        start, fixed = fork["old"]["step"], fork["old"]["loops"]
        axis.set_title(f"R={fixed} vs {fixed + 1} · {start // 1000}k fork", loc="left", color=INK, weight="bold")
        axis.set_xlabel("Targets since fork (billions)")
        axis.set_ylabel("Gain (nats/token)")
        for line_color, (metric, label) in zip(colors, METRICS.items()):
            values = [(new["step"], old[metric], new[metric]) for new, old in fork["pairs"]
                      if metric in old and metric in new]
            for step, old, new in values:
                rows.append(dict(fixed_depth=fixed, added_depth=fixed + 1, fork_step=start, step=step,
                                 metric=metric, fixed_nll=old, added_nll=new, gain=old - new))
            if not values:
                continue
            steps, original, deeper = zip(*values)
            gap = [a - b for a, b in zip(original, deeper)]
            axis.plot([step_tokens(step - start) for step in steps], gap, c=line_color, lw=1.65,
                      marker="o", ms=3.6, ls="-" if len(steps) > 1 else "None")
            if len(steps) >= 5:
                late, old, new, shift = steps[-5:], original[-5:], deeper[-5:], gap[-5:]
                slopes.append(dict(fixed_depth=fixed, metric=metric, first_step=late[0], last_step=late[-1],
                                   paired_points=5, fixed_slope=learn_slope(late, old),
                                   added_slope=learn_slope(late, new), gain_slope=learn_slope(late, shift),
                                   median_gain=median(shift), min_gain=min(shift), max_gain=max(shift)))
            if axis is axes[0]:
                handles.append(Line2D([], [], c=line_color, lw=1.6, marker="o", ms=4, label=label))
        axis.set_xlim(-0.06, step_tokens(fork["end_step"] - start) + 0.08)
    fig.legend(handles=handles, ncol=len(handles), frameon=False, loc="upper left",
               bbox_to_anchor=(0.014, 0.86), fontsize=9.5)
    fig.text(0.018, 0.035, "Each dot is a paired measurement. Positive values favor adding a pass. "
             "The historical teacher feature evaluation is available at the R=1/R=2 endpoint.",
             color=MUTED, fontsize=8.7)
    write_figure(fig, output, "02_paired_loss_gaps")
    table(output / "paired_eval_nll.csv", rows)
    table(output / "paired_late_slopes.csv", slopes)
    table(output / "paired_equal_budget_nll.csv",
          [dict(updates_since_fork=row["step"] - row["fork_step"], **row) for row in rows
           if row["step"] - row["fork_step"] in (5000, 10000)])


def error_bar(ax, label, value, interval, marker_color):
    ax.errorbar(value, label, xerr=np.array([[value - interval[0]], [interval[1] - value]]),
                marker="o", markersize=5, color=marker_color, linewidth=1.4, capsize=3)


def plot_features(summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.8), gridspec_kw={"height_ratios": [1, 1.05]})
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.17, right=0.974, wspace=0.32, hspace=0.50)
    header(fig, "Does looping preferentially help low-frequency features?",
           "Qwen3-0.6B teacher SAE  •  Each feature receives equal weight  •  Same held-out text for every arm")
    fig.legend(handles=[Line2D([], [], color=c, marker="o", label=t) for t, c in
                        (("Low-frequency features", LOW), ("High-frequency features", HIGH))],
               ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.015, 0.891), fontsize=9.5)
    order = ("Low macro", "High macro", "Low − high, raw", "Low − high, same target", "Low hit − control")
    for r, (top, bottom) in enumerate(axes.T, start=1):
        style(top)
        style(bottom)
        item = summary.get(f"{r}-{r + 1}")
        top.set_title(f"R={r} vs {r + 1}", loc="left", fontsize=11, weight="bold", color=INK)
        if not item:
            top.set_axis_off()
            bottom.set_axis_off()
            continue
        groups = item["macro_features"]
        for freq, c in (("low", LOW), ("high", HIGH)):
            stat = groups[freq]
            top.scatter([0], [stat["fork_nll"]], color=c, marker="D", s=30, zorder=3)
            top.plot([0, 1], [stat["fork_nll"], stat["fixed_nll"]], marker="o", color=c,
                     markevery=[1], lw=1.4, ms=4.5)
            top.plot([0, 2], [stat["fork_nll"], stat["added_nll"]], marker="o", color=c, ls="--",
                     markevery=[1], lw=1.4, ms=4.5)
        top.set_xticks([0, 1, 2], ["Fork", f"Fixed R={r}", f"Added R={r + 1}"])
        top.set_ylabel("Macro NLL (nats/token)" if r == 1 else "")
        top.margins(x=0.13)
        bottom.axvline(0, color=REFERENCE, linewidth=1.2)
        contrast = groups["low_minus_high"]
        rows = ((groups["low"]["gain"], groups["low"]["gain_ci95"], LOW),
                (groups["high"]["gain"], groups["high"]["gain_ci95"], HIGH),
                (contrast["gain"], contrast["gain_ci95"], "#575e7d"),
                (contrast["same_target_centered_gain"], contrast["centered_gain_ci95"], "#575e7d"),
                (item["matched_low_specificity"]["gain"], item["matched_low_specificity"]["ci95"], "#575e7d"))
        for i, (value, ci, marker) in enumerate(rows):
            error_bar(bottom, i, value, ci, marker)
        bottom.set_yticks(range(len(order)), order if r == 1 else [""] * len(order))
        bottom.set_ylim(len(order) - 0.48, -0.52)
        bottom.margins(x=0.14)
        bottom.set_xlabel("Gain or gain difference (nats/token)")
    fig.text(0.018, 0.035, "95% intervals cluster by packed sequence. Same-target centering removes each target ID’s "
             "mean gain. The last row compares low-feature hits with exact target-ID matched controls.",
             color=MUTED, fontsize=8.7)
    write_figure(fig, output, "03_teacher_feature_loss")


def feature_profiles(features, output):
    labels = ("1-2", "2-3", "3-4")
    results = []
    for label in labels:
        with (output / features[label]["feature_nll_csv"]).open() as handle:
            results.append({int(row["feature_id"]): row for row in csv.DictReader(handle)})
    assert all(set(row) == set(results[0]) for row in results)
    fields = ("fixed_nll", "added_nll", "gain", "same_target_fixed_nll", "same_target_added_nll",
              "same_target_centered_gain", "centered_gain_even_sequences", "centered_gain_odd_sequences",
              "centered_added_nll_even_sequences", "centered_added_nll_odd_sequences")
    rows = []
    for feature, first in results[0].items():
        row = {key: first[key] for key in ("feature_id", "frequency_bucket", "calibration_positions",
                                           "heldout_positions", "heldout_sequences", "supported")}
        for index, phase in enumerate(results, start=1):
            assert all(phase[feature][key] == value for key, value in row.items() if key in first)
            row.update({f"r{index}_to_r{index + 1}_{key}": phase[feature][key] for key in fields})
        rows.append(row)
    table(output / "feature_across_forks.csv", rows)

    def data_for(r, group):
        data = [f for f in results[r] if results[r][f]["frequency_bucket"] == group
                and results[r][f]["supported"] == "True"]
        return np.asarray([[float(results[r][f][key]) for key in
                           ("same_target_added_nll", "same_target_centered_gain")] for f in data])

    groups = ("low", "high")
    data = [[data_for(r, group) for r in range(3)] for group in groups]
    xlim = np.quantile(np.concatenate([points[:, 0] for row in data for points in row]), [0.01, 0.99])
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.0))
    fig.subplots_adjust(top=0.87, bottom=0.13, left=0.085, right=0.93, wspace=0.28, hspace=0.47)
    header(fig, "Which features are easier, and which benefit from another pass?",
           "A feature contributes one point  •  Both axes control for the identity of the next token")
    norm = LogNorm(vmin=1, vmax=300)
    for col in range(3):
        ylimit = np.quantile(np.abs(np.concatenate([row[col][:, 1] for row in data])), 0.98)
        for index, group in enumerate(groups):
            ax = axes[index, col]
            style(ax)
            x, y = data[index][col].T
            image = ax.hexbin(x, y, gridsize=34, extent=(*xlim, -ylimit, ylimit), mincnt=1,
                              linewidths=0, norm=norm, cmap="Blues")
            ax.axhline(0, c="#748794", lw=0.8, ls="--")
            ax.axvline(0, c="#748794", lw=0.8, ls="--")
            ax.set(xlim=xlim, ylim=(-ylimit, ylimit), xlabel="NLL minus same-target mean (nats/token)",
                   ylabel="Same-target gain (nats/token)" if col == 0 else "")
            ax.set_title(f"{group.capitalize()} frequency · R={col + 1} vs {col + 2}",
                         loc="left", fontsize=11, color=INK, weight="bold")
    fig.colorbar(image, ax=axes[:, -1].tolist(), fraction=0.05, pad=0.04, label="Features per bin", extend="max")
    fig.text(0.018, 0.036, "Left of zero means easier than other contexts for the same target. Above zero means a larger "
             "gain than usual for the same target. Central ranges are shown, with a separate gain scale per column.",
             color=MUTED, fontsize=8.45)
    write_figure(fig, output, "09_feature_profiles")

    def rank(values):
        _, codes, frequencies = np.unique(values, return_inverse=True, return_counts=True)
        return (frequencies.cumsum() - (frequencies - 1) / 2)[codes]

    ranks = {}
    for group, panels in zip(groups, data):
        estimates = dict(features=len(panels[0]), paired_stages=labels)
        for col, metric in enumerate(("added_nll", "gain")):
            estimates[f"cross_fork_spearman_{metric}"] = np.corrcoef(
                [rank(points[:, col]) for points in panels]).tolist()
            split = []
            for phase in results:
                keys = [f"centered_{metric}_{half}_sequences" for half in ("even", "odd")]
                values = np.asarray([[float(feature[key]) for key in keys] for feature in phase.values()
                                     if feature["frequency_bucket"] == group and feature["supported"] == "True"
                                     and all(feature[key] for key in keys)])
                split.append(dict(features=len(values), spearman=float(np.corrcoef([rank(x) for x in values.T])[0, 1])))
            estimates[f"split_half_spearman_{metric}"] = split
        ranks[group] = estimates
    (output / "feature_profiles_summary.json").write_text(json.dumps(ranks, indent=2) + "\n")


def plot_context_loss(forks, features, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.65, 6.25))
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.083, right=0.98, wspace=0.33, hspace=0.50)
    header(fig, "Loss trajectories on rare targets and rare-feature contexts",
           "Fixed holdout  •  Matched training targets within each fork")
    fig.legend(handles=[Line2D([], [], c=INK, ls=ls, marker=marker, label=label) for ls, marker, label in
                        (("--", "s", "Fixed depth"), ("-", "o", "Added pass"), ("None", "D", "Shared fork"))],
               ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.014, 0.90), fontsize=9)
    for col, fork in enumerate(forks):
        r, step = fork["old"]["loops"], fork["old"]["step"]
        for row, metric, key, title in ((0, "eval/low_loss", "low_token", "Low-frequency targets"),
                                        (1, "eval/sae_rare_loss", "sae_low", "Low SAE feature contexts")):
            ax = axes[row, col]
            style(ax)
            phase = features.get(f"{r}-{r + 1}", {})
            start = fork["old"].get(metric, phase.get("groups", {}).get(key, {}).get("fork_nll"))
            for arm, ls, marker, label_color in ((fork["reference"].values(), "--", "s", color(r)),
                                                (fork["added"], "-", "o", color(r + 1))):
                points = [(step_tokens(value["step"] - step), value[metric])
                          for value in arm if value["step"] > step and metric in value]
                if points:
                    ax.plot(*zip(*points), c=label_color, marker=marker, lw=1.55, ms=3.5, ls=ls)
            if start is not None:
                ax.scatter(0, start, c=INK, marker="D", s=29, zorder=3)
            ax.set_xlim(-0.06, step_tokens(fork["end_step"] - step) + 0.09)
            ax.set_xlabel("Targets since fork (billions)")
            ax.set_ylabel("NLL (nats/token)" if col == 0 else "")
            ax.set_title(f"{title} · R={r} vs {r + 1}", loc="left", weight="bold", color=INK, fontsize=10)
    fig.text(0.018, 0.035, "Historical R=2 teacher-feature evaluation is a checkpoint replay at its endpoint. "
             "The feature-average high/low comparison uses the exact paired endpoints.",
             color=MUTED, fontsize=8.7)
    write_figure(fig, output, "07_rare_context_trajectories")


def plot_qkv(timeline, output):
    final_step, last = max(timeline.items())
    latest_query = max((step, record) for step, record in timeline.items()
                       if ("query", 1) in record["activations"])
    if latest_query[0] != final_step:
        final_step, last = latest_query
    depth = last["loops"]
    fig, axes = plt.subplots(3, 3, figsize=(12.7, 9.15), gridspec_kw={"width_ratios": [1.4, 1, 0.75]})
    fig.subplots_adjust(top=0.849, bottom=0.105, left=0.08, right=0.963, wspace=0.33, hspace=0.52)
    header(fig, "Query, key, and value geometry across loop passes",
           "Centered covariance  •  131,072 identical held-out positions per measurement")
    fig.legend(handles=[Line2D([], [], color=color(r), lw=2, label=f"Pass {r}") for r in range(1, depth + 1)],
               ncol=depth, frameon=False, loc="upper left", bbox_to_anchor=(0.015, 0.922), fontsize=9.5)
    for i, (kind, label) in enumerate(TENSORS.items()):
        trace, shape, heat = axes[i]
        style(trace)
        style(shape)
        for _, start, _, _, _ in FORKS:
            trace.axvline(step_tokens(start), color=REFERENCE, ls=":", lw=1)
        for r in range(1, depth + 1):
            vals = [(step_tokens(step), m["activations"][kind, r]["top1"])
                    for step, m in sorted(timeline.items()) if (kind, r) in m["activations"]]
            if vals:
                trace.plot(*zip(*vals), color=color(r), marker="o", ms=2.7, lw=1.5,
                           ls="None" if kind == "query" else "-")
            p = last["activations"][kind, r]["p"]
            positive = p > 0
            shape.plot(np.flatnonzero(positive) + 1, p[positive], color=color(r), lw=1.6)
        trace.yaxis.set_major_formatter(PercentFormatter(1))
        trace.set_xlim(-0.15, step_tokens(max(timeline)) + 0.20)
        trace.set_title(f"{label} · leading variance share", loc="left", color=INK, weight="bold", fontsize=11)
        trace.set_xlabel("Cumulative training targets (billions)")
        trace.set_ylabel("Variance in top direction")
        shape.set(xscale="log", yscale="log", xlim=(1, 1024), xlabel="Eigenvalue index", ylabel="Variance share")
        shape.set_title(f"{label} · spectrum at {final_step / 1000:g}k", loc="left", color=INK, weight="bold", fontsize=11)
        heat.set_title(f"{label} · overlap at {final_step / 1000:g}k", loc="left", color=INK, weight="bold", fontsize=11)
        matrix = [[overlap(last["activations"][kind, a]["pc"], last["activations"][kind, b]["pc"], 32)
                   for b in range(1, depth + 1)] for a in range(1, depth + 1)]
        image = heat.imshow(matrix, cmap="Blues", norm=Normalize(0, 1))
        heat.set_xticks(range(depth), range(1, depth + 1))
        heat.set_yticks(range(depth), range(1, depth + 1))
        heat.tick_params(length=0, labelsize=9, colors=MUTED)
        heat.spines[:].set_visible(False)
        for (a, b), value in np.ndenumerate(matrix):
            heat.text(b, a, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.53 else INK,
                      fontsize=9)
    fig.colorbar(image, ax=axes[:, -1].tolist(), fraction=0.045, pad=0.06, label="Top-32 overlap")
    fig.text(0.018, 0.035, "Q is shown at measured checkpoints. Dotted lines mark pass additions. "
             "Expected overlap for independently random 32-dimensional subspaces is 0.031.",
             color=MUTED, fontsize=8.65)
    write_figure(fig, output, "04_qkv_geometry")


def plot_activation_pairs(results, output):
    fig, axes = plt.subplots(3, 3, figsize=(12.1, 8.8))
    fig.subplots_adjust(top=0.865, bottom=0.105, left=0.085, right=0.975, wspace=0.32, hspace=0.45)
    header(fig, "How adding a pass changes the existing passes",
           "Cumulative centered variance at each shared endpoint  •  Same axes in every panel")
    handles = [Line2D([], [], c=INK, lw=1.5, ls=ls, label=label)
               for ls, label in (("--", "Fixed-depth arm"), ("-", "Added-pass arm"))]
    handles += [Line2D([], [], c=color(r), lw=2.15, label=f"Pass {r}") for r in range(1, 5)]
    fig.legend(handles=handles, ncol=len(handles), frameon=False, loc="upper left",
               bbox_to_anchor=(0.014, 0.930), fontsize=9)
    for index, (kind, name) in enumerate(TENSORS.items()):
        for r in range(1, 4):
            ax = axes[index, r - 1]
            if r not in results:
                ax.set_axis_off()
                continue
            style(ax)
            groups = results[r]
            for arm, ls in (("fixed", "--"), ("added", "-")):
                for iteration in range(1, groups[arm]["loops"] + 1):
                    p = groups[arm]["activations"][kind, iteration]["p"]
                    ax.plot(*rank_energy(p), c=color(iteration), lw=1.6, ls=ls)
            ax.set(xscale="log", xlim=(1, 1024), ylim=(0, 1.02), xlabel="Number of leading directions",
                   ylabel="Variance explained" if r == 1 else "")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_title(f"{name} · R={r} vs {r + 1} at {groups['fixed']['step'] // 1000}k",
                         loc="left", color=INK, weight="bold", fontsize=10.5)
    fig.text(0.018, 0.036, "Matching colors compare the same pass. Each endpoint also shows the additional pass "
             "in its own color.", color=MUTED, fontsize=8.7)
    write_figure(fig, output, "05_paired_activation_spectra")


def plot_weights(results, output):
    fig = plt.figure(figsize=(13.0, 7.6))
    grid = fig.add_gridspec(2, 12, height_ratios=[0.84, 1.25], top=0.81, bottom=0.12, left=0.075,
                           right=0.965, hspace=0.50, wspace=0.94)
    phase = max(results)
    header(fig, "Anisotropy and common directions in the shared parameters",
           "Normalized squared singular values  •  Each matrix is used at every pass within the same model")
    fig.legend(handles=[Line2D([], [], c=color(phase), lw=1.6, ls="--", label=f"Fixed R={phase}"),
                        Line2D([], [], c=color(phase + 1), lw=1.6, label=f"Added R={phase + 1}"),
                        Line2D([], [], c=MUTED, lw=1.2, ls=":", label="Common starting checkpoint")],
               ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.014, 0.893), fontsize=9)
    for i, name in enumerate(("w_q", "w_k", "w_v", "w_o")):
        ax = fig.add_subplot(grid[0, i * 3:(i + 1) * 3])
        style(ax)
        for arm, c, ls in (("fixed", color(phase), "--"), ("added", color(phase + 1), "-"),
                           ("fork", MUTED, ":")):
            p = results[phase][arm]["weights"][name]["p"]
            ax.plot(np.flatnonzero(p > 0) + 1, p[p > 0], color=c, lw=1.5, ls=ls)
        ax.set(xscale="log", yscale="log", xlim=(1, 1024), xlabel="Singular-value index",
               ylabel="Weight energy share" if i == 0 else "")
        ax.set_title(f"{WEIGHTS[name]} · R={phase} vs {phase + 1}", loc="left", color=INK, weight="bold", fontsize=10.5)
    pair_ticks = [f"R={r} vs {r + 1}" for r in sorted(results)]
    measures = [[], [], []]
    for name in WEIGHTS:
        rank, inputs, outputs = [], [], []
        for group in results.values():
            a, b = [group[arm]["weights"][name] for arm in ("fixed", "added")]
            rank.append(b["effective_rank"] - a["effective_rank"])
            inputs.append(overlap(a["input"], b["input"], 32))
            outputs.append(overlap(a["output"], b["output"], 32))
        for bucket, row in zip(measures, (rank, inputs, outputs)):
            bucket.append(row)
    delta_scale = max(0.01, np.max(np.abs(measures[0])))
    for i, (label, matrix) in enumerate(zip(("Effective rank change", "Top-32 input overlap",
                                             "Top-32 output overlap"), measures)):
        ax = fig.add_subplot(grid[1, i * 4:(i + 1) * 4])
        norm = TwoSlopeNorm(0, -delta_scale, delta_scale) if i == 0 else Normalize(0, 1)
        heat = ax.imshow(matrix, cmap="RdBu" if i == 0 else "Blues", norm=norm, aspect="auto")
        ax.set_xticks(range(len(pair_ticks)), pair_ticks)
        ax.set_yticks(range(len(WEIGHTS)), list(WEIGHTS.values()) if i == 0 else [])
        ax.set_title(label, loc="left", color=INK, weight="bold", fontsize=10.5)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        ax.spines[:].set_visible(False)
        for (row, col), value in np.ndenumerate(matrix):
            light = abs(value) / delta_scale > 0.65 if i == 0 else value > 0.55
            ax.text(col, row, f"{value:+.1f}" if i == 0 else f"{value:.2f}", ha="center", va="center",
                    color="white" if light else INK, fontsize=9)
        fig.colorbar(heat, ax=ax, fraction=0.045, pad=0.045)
    fig.text(0.018, 0.037, "Rank change is added-pass arm minus fixed-depth arm. Overlap compares the two arms "
             "for each matrix at the same training step.", color=MUTED, fontsize=8.7)
    write_figure(fig, output, "06_parameter_spectra")


def plot_weight_trajectory(rows, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.75, 6.7), sharex="col")
    fig.subplots_adjust(top=0.815, bottom=0.14, left=0.083, right=0.981, wspace=0.32, hspace=0.43)
    header(fig, "When do the attention weights diverge between arms?",
           "Same matrix and training budget at each point  •  Both arms start from identical weights")
    color_by_matrix = dict(WQ="#2665a7", WK="#9d405c", WV="#257a6d", WO="#a97423")
    fig.legend(handles=[Line2D([], [], c=c, marker="o", ms=4, label=label) for label, c in color_by_matrix.items()],
               ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.015, 0.896), fontsize=9)
    for r, (top, bottom) in enumerate(axes.T, 1):
        points = [row for row in rows if row["fixed_depth"] == r]
        if not points:
            top.set_axis_off()
            bottom.set_axis_off()
            continue
        style(top)
        style(bottom)
        top.axhline(0, c=REFERENCE, linewidth=1)
        bottom.axhline(32 / 1024, c=REFERENCE, linewidth=1, ls=":")
        for name, c in color_by_matrix.items():
            samples = [row for row in points if row["matrix"] == name]
            x = [step_tokens(row["step"] - row["fork_step"]) for row in samples]
            top.plot(x, [row["rank_delta"] for row in samples], c=c, marker="o", ms=3, lw=1.5)
            bottom.plot(x, [row["input_overlap"] for row in samples], c=c, marker="o", ms=3, lw=1.5)
        top.set_title(f"R={r} vs {r + 1} · {points[0]['fork_step'] // 1000}k fork",
                      weight="bold", loc="left", color=INK, fontsize=11)
        top.set_ylabel("Effective rank change" if r == 1 else "")
        bottom.set_ylabel("Top-32 input overlap" if r == 1 else "")
        bottom.set_ylim(-0.025, 1.045)
        bottom.set_xlabel("Targets since fork (billions)")
    fig.text(0.018, 0.035, "Effective rank change is added-pass arm minus fixed-depth arm. The dotted line is "
             "the expected overlap of independent random 32-dimensional subspaces.", color=MUTED, fontsize=8.7)
    write_figure(fig, output, "08_parameter_trajectory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    summary_path = out / "teacher_feature_pairwise_summary.json"
    features = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    adaptive, forks = losses(args.run, features)
    plot_loss(adaptive, forks, out)
    plot_gap(forks, out)
    plot_context_loss(forks, features, out)
    if features:
        plot_features(features, out)
    if all(label in features for label in ("1-2", "2-3", "3-4")):
        feature_profiles(features, out)
    trajectory = main_timeline(args.run, out)
    comparisons = collect_pairs(out)
    tables(out, trajectory, comparisons)
    training_weights, training_activations = paired_trajectory(args.run, trajectory)
    table(out / "parameter_paired_trajectory.csv", training_weights)
    table(out / "activation_paired_trajectory.csv", training_activations)
    plot_weight_trajectory(training_weights, out)
    plot_qkv(trajectory, out)
    if comparisons:
        plot_activation_pairs(comparisons, out)
        plot_weights(comparisons, out)


if __name__ == "__main__":
    main()
