"""Render supervised A0 rank sensitivity and real equal-quality curves."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from plot_narrow896_losses import BLUE, GRAY, PURPLE, axes_style


ROOT = Path(__file__).resolve().parents[3]
RUN = Path("/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/analysis_supervised_rank")
OUT = ROOT / "daily_research_reports/1129/meeting_report"
SIZES = (1024, 4096, 16384)
METRICS = (("overall", "Overall"), ("rare_word", "Rare word"), ("sae_low", "SAE bands 0–2"))
MODES = (("learned896", BLUE, "Learned rank 896"), ("pca896", PURPLE, "Fixed PCA rank 896"))
INK = "#233245"
MUTED = "#526578"


def saver(fig, stem):
    for suffix in ("png", "pdf"):
        dest = stem.with_suffix(f".{suffix}")
        temporary = dest.with_suffix(f".{suffix}.tmp")
        fig.savefig(temporary, format=suffix, dpi=200)
        temporary.replace(dest)
    plt.close(fig)


def rank_main(results, out, all_label=False):
    fig, axes = plt.subplots(len(results), len(METRICS), sharex=True, figsize=(13, 7.8), squeeze=False)
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.16, wspace=.29, hspace=.31)
    all_axes = axes.ravel()
    for row, result in zip(axes, results):
        index = {(x["fit_positions"], x["mode"], x["criterion"], x["band"], x["contrast"]): x for x in result["bands"]}
        for col, (axis, (name, label)) in enumerate(zip(row, METRICS)):
            axis.set_xscale("log", base=2)
            axis.axhline(0, color=GRAY, ls="--", lw=.8)
            axis.set_title(f"{result['tokens'] / 1e9:g}B · {label}", fontsize=12)
            modes = MODES[:1] if all_label else MODES
            for j, (arm, color, legend) in enumerate(modes):
                positions = np.asarray(SIZES) * (1.05 if j == 0 else .95)
                for criterion, marker, linewidth in (("selected", "o", 1.7), ("best_nonzero", "x", .85)):
                    rows = [index[(size, arm, criterion, name, "rank_minus_matched_full")] for size in SIZES]
                    values = [r["delta"] for r in rows]
                    if criterion == "selected":
                        axis.vlines(positions, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows],
                                    color=color, lw=linewidth, alpha=.72)
                    axis.plot(positions, values, marker=marker, linewidth=linewidth, markersize=5, color=color,
                              linestyle="-" if criterion == "selected" else "None",
                              label=legend if criterion == "selected" else None)
            axis.set_xticks(SIZES, ["1,024", "4,096", "16,384"])
            axis.set_xlim(810, 20500)
            if col == 0:
                axis.set_ylabel("Rank 896 − full rank (nats/token)")
    for axis in axes[-1]:
        axis.set_xlabel("Nested labeled DEV positions")
    axes_style(all_axes)
    title = "All-label gradient step with frozen A0" if all_label else "Supervised full-vocabulary readout with frozen A0"
    subtitle = ("Each nonzero update averages the full-vocabulary gradient of every labeled example in its DEV budget." if all_label else
                "Every budget uses the same training-only PCA initialization within a checkpoint. Both alternatives see identical examples.")
    fig.text(.085, .942, title, fontsize=20, weight="bold", color=INK)
    fig.text(.085, .885, subtitle, color=MUTED, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.078, .861), ncols=2, frameon=False, fontsize=9)
    fig.text(.085, .081, "Dots and intervals select by DEV and may use step zero. Crosses mark best nonzero paired comparisons.",
             color=MUTED, fontsize=9)
    positions = len(results[0]["panel"]["confirm_sequence_ids"]) * 128
    fig.text(.085, .044, f"{positions:,} scored positions with complete causal prefixes up to 2,048 tokens; 95% paired whole-sequence bootstrap intervals.",
             color=MUTED, fontsize=9)
    saver(fig, out / ("narrow896_supervised_rank_all_labels" if all_label else "narrow896_supervised_rank"))


def rank_bands(results, out):
    fig, axes = plt.subplots(len(results), 1, sharex=True, figsize=(11, 7.2), squeeze=False)
    fig.subplots_adjust(left=.088, right=.986, top=.785, bottom=.16, hspace=.33)
    x = np.arange(10)
    for result, (axis,) in zip(results, axes):
        axis.axhline(0, color=GRAY, ls="--", lw=.8)
        rows = {(r["fit_positions"], r["mode"], r["criterion"], r["band"]): r for r in result["bands"]
                if r["contrast"] == "rank_minus_matched_full"}
        for size, color, shift in zip(SIZES, (GRAY, BLUE, PURPLE), (-.13, 0, .13)):
            series = [rows[(size, "learned896", "selected", f"sae_{i}")] for i in x]
            axis.vlines(x + shift, [r["ci_low"] for r in series], [r["ci_high"] for r in series], color=color, alpha=.75, lw=1.3)
            axis.plot(x + shift, [r["delta"] for r in series], "o-", color=color, label=f"{size:,}", lw=1.2, ms=4)
        axis.set_ylabel("Rank 896 − full rank")
        axis.set_title(f"A0 at {result['tokens'] / 1e9:g}B effective tokens", fontsize=12)
    axes[-1, 0].set(xlabel="Frozen SAE activation frequency band (low → high)", xticks=x, xlim=(-.4, 9.4))
    axes[0, 0].legend(frameon=False, loc="best", ncols=3, title="Supervised DEV positions")
    axes_style(axes.ravel())
    fig.text(.088, .941, "Learned rank constraint across ten SAE frequency bands", fontsize=20, weight="bold", color=INK)
    fig.text(.088, .88, "NLL differences in nats/token, with frequency weights from positive SAE activation counts.", color=MUTED, fontsize=10)
    positions = len(results[0]["panel"]["confirm_sequence_ids"]) * 128
    fig.text(.088, .061, f"Same {positions:,} EVAL positions and same targets across all arms; whiskers are 95% paired whole-sequence intervals.",
             color=MUTED, fontsize=9)
    saver(fig, out / "narrow896_supervised_rank_bands")


def absolute_rank_bands(source, out):
    arms = (("full1024", GRAY, "Full rank 1024", "s"), ("learned896", BLUE, "Learned rank 896", "o"))
    with source.open(newline="") as stream:
        rows = {(int(r["tokens"]), int(r["band"][4:]), r["mode"], int(r["fit_positions"])): float(r["arm_loss"])
                for r in csv.DictReader(stream)
                if r["contrast"] == "rank_minus_matched_full" and r["criterion"] == "best_nonzero"
                and r["mode"] in {arm[0] for arm in arms} and r["band"][4:].isdigit()}
    for checkpoint in sorted({key[0] for key in rows}):
        fig, axes = plt.subplots(2, 5, figsize=(14, 6.7), sharex=True)
        fig.subplots_adjust(left=.075, right=.98, top=.765, bottom=.20, wspace=.46, hspace=.36)
        for band, axis in enumerate(axes.ravel()):
            observed = []
            axis.set_xscale("log", base=2)
            for arm, color, label, marker in arms:
                nll = [rows[(checkpoint, band, arm, budget)] for budget in SIZES]
                axis.plot(SIZES, nll, color=color, label=label, marker=marker, linewidth=1.6, markersize=4.6)
                observed.extend(nll)
            span = max(.075, 1.45 * (max(observed) - min(observed)))
            center = (min(observed) + max(observed)) / 2
            axis.set(title=f"Band {band}", xlim=(850, 19750), ylim=(center - span / 2, center + span / 2))
            axis.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            axis.tick_params(labelsize=8.5)
        axes_style(axes.ravel())
        fig.supylabel("Held-out NLL (nats/token)", x=.019, y=.475)
        fig.supxlabel("Labeled DEV positions used in the gradient", y=.113)
        fig.text(.075, .939, f"Absolute NLL by SAE frequency and readout sample size · A0 {checkpoint / 1e9:g}B",
                 fontsize=19, weight="bold", color=INK)
        fig.text(.075, .88, "Frozen A0 trunk. Each nonzero update uses all labels at its sample size; DEV selects the update scale.",
                 fontsize=10, color=MUTED)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.069, .853), ncols=2, frameon=False)
        fig.text(.075, .055, "Band 0 is the lowest frequency. NLL uses positive SAE activation-count weights. Vertical scales vary by panel.",
                 fontsize=9, color=MUTED)
        saver(fig, out / f"narrow896_supervised_rank_absolute_{checkpoint // 10**9}b")


def efficiency(report, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=.083, right=.98, top=.75, bottom=.21, wspace=.27)
    for axis, target, label in zip(axes, ("prespecified_A0_1B", "local_A0_3B"), ("Prespecified A0 1B target", "Local A0 3B target")):
        record = next(r for r in report["estimates"] if r["target"] == target and r["coordinate"] == "linear_tokens")
        axis.axhline(0, color=GRAY, ls="--", lw=.8)
        for color, arm in zip((GRAY, BLUE), ("A0", "Narrow896")):
            rows = [r for r in report["raw_metrics"] if r["model"] == arm]
            progress = [r["tokens"] / 1e9 for r in rows]
            for k, metric in enumerate(("overall_nll", "rare_word_nll")):
                values = [r[metric] - record["thresholds"][metric] for r in rows]
                axis.plot(progress, values, marker=("o", "s")[k], linestyle=("-", "--")[k], linewidth=1.45,
                          color=color, markersize=4.5, label=f"{arm} {'overall' if k==0 else 'rare word'}")
            estimated = record["models"][arm]["local_interpolated_tokens"] / 1e9
            axis.plot(estimated, 0, marker="x", color=color, markersize=7, mew=1.75)
        axis.set(title=label, xlabel="Effective training tokens (billions)", ylabel="NLL − target (nats/token)", xticks=[.5, 1, 3])
    axes_style(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="upper left", bbox_to_anchor=(.075, .833), frameon=False, fontsize=8.8)
    fig.text(.083, .946, "Equal-quality comparison on the common held-out grid", fontsize=20, weight="bold", color=INK)
    fig.text(.083, .882, "Both metrics must reach their target. Dots and squares mark actual EVAL; crosses are model-based linear interpolations.",
             color=MUTED, fontsize=9.5)
    fig.text(.083, .065, "1,024 × 2,048 EVAL positions per observation. Crossings between measurements depend on the assumed curve.",
             color=MUTED, fontsize=9)
    saver(fig, out / "narrow896_equal_quality")


def write_optimization(out, sgd, full_gradient):
    rows = []
    for results, treatment in ((sgd, "sgd"), (full_gradient, "all_label_gradient")):
        for report in results:
            for item in report["arms"]:
                if treatment == "sgd":
                    initial_validation = item["trace"][0]["dev_nll"]
                    best_nonzero_validation = min(row["dev_nll"] for row in item["trace"][1:])
                    selected_labels = item["selected_step"] * item["batch"]
                    best_nonzero_labels = item["best_nonzero_step"] * item["batch"]
                else:
                    initial_validation = item["validation_trace"][0]["dev_nll"]
                    best_nonzero_validation = min(row["dev_nll"] for row in item["validation_trace"][1:])
                    selected_labels = item["selected_applied_supervised_gradient_positions"]
                    best_nonzero_labels = item["total_training_positions_in_exact_supervised_gradient"]
                rows.append(dict(tokens=report["tokens"], optimization=treatment, arm=item["mode"], fit_budget=item["size"],
                                 selected_step=item["selected_step"], best_nonzero_step=item["best_nonzero_step"],
                                 selected_supervised_labels=selected_labels, best_nonzero_supervised_labels=best_nonzero_labels,
                                 dev_step0_nll=initial_validation, dev_best_nonzero_nll=best_nonzero_validation,
                                 best_nonzero_head_update_norm=item["head_residual_norm"],
                                 best_nonzero_subspace_blend_norm=item["subspace_blend_norm"],
                                 selected_subspace_blend_norm=item["subspace_blend_norm"] if selected_labels else 0.))
    if rows:
        with (out / "narrow896_supervised_rank_optimization.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--absolute-csv", type=Path, help="Render only absolute NLL panels from the existing all-label CSV")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.absolute_csv:
        absolute_rank_bands(args.absolute_csv, args.out)
        return
    read = lambda path: json.loads(path.read_text())
    quality = read(args.run / "narrow896_equal_quality.json")
    efficiency(quality, args.out)
    copyfile(args.run / "narrow896_equal_quality_grid.csv", args.out / "narrow896_equal_quality_grid.csv")
    results = [read(path) for path in sorted(args.run.glob("supervised_rank_*.json"))]
    full_gradient = [read(path) for path in sorted(args.run.glob("all_label_rank_*.json"))]
    if results:
        rank_main(results, args.out)
        rank_bands(results, args.out)
        rows = [row for result in results for row in result["bands"]]
        with (args.out / "narrow896_supervised_rank.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if full_gradient:
        rank_main(full_gradient, args.out, all_label=True)
        rows = [row for result in full_gradient for row in result["bands"]]
        destination = args.out / "narrow896_supervised_rank_all_labels.csv"
        with destination.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        absolute_rank_bands(destination, args.out)
    write_optimization(args.out, results, full_gradient)


if __name__ == "__main__":
    main()
