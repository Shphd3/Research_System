"""Publication figures for loop spectra, frozen reuse, and the R3/R4 continuation."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from plot_run import read, write_figure

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROUNDS = ("#5b6473", "#118475", "#2363aa", "#b24166")
MODES = {"K": "#2363aa", "V": "#cc781e", "KV": "#864498"}
INK, MUTED, GRID = "#172833", "#516471", "#d9e3e8"
GROUPS = {"all": "All targets", "low_token": "Low-frequency targets",
          "sae_rare": "Teacher SAE rare-feature contexts"}
METRICS = {"all": "eval/loss", "low_token": "eval/low_loss", "sae_rare": "eval/sae_rare_loss"}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", which="both", length=0, labelsize=9, pad=5, colors=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def heading(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", weight="bold", color=INK, fontsize=11)


def header(fig, title, subtitle):
    fig.text(0.018, 0.98, title, va="top", color=INK, weight="bold", fontsize=19)
    fig.text(0.018, 0.98 - 0.35 / fig.get_figheight(), subtitle, va="top", color=MUTED, fontsize=10)


def table(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def overlap(a, b, rank):
    return float(np.square(a[:rank] @ b[:rank].T).sum() / rank)


def spectra_rows(folder, through):
    recorded = []
    for path in sorted(folder.glob("step*.pt")):
        step = int(path.stem[4:])
        if step > through:
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["step"] == step and data["tokens"] == 131072
        parts = {}
        for name, value in data["activations"].items():
            kind, sep, index = name.partition("_r")
            if not sep:
                continue
            raw = value["eigenvalues"].numpy().astype(np.float64)
            assert (raw.size == 1024 and np.isfinite(raw).all() and raw[0] > 0
                    and raw[-1] >= -1e-5 * raw[0])
            energy = np.maximum(raw, 0)
            p = energy / energy.sum()
            mean_energy = np.linalg.norm(value["mean"].numpy().astype(np.float64))**2
            nonzero = p[p > 0]
            directions = value["directions"].numpy().astype(np.float64)
            np.testing.assert_allclose(directions @ directions.T, np.eye(32), atol=5e-5)
            parts[(kind, int(index))] = dict(
                p=p, pc=directions, top1=p[0], erank=np.exp(-sum(nonzero * np.log(nonzero))),
                dim90=int(np.searchsorted(np.cumsum(p), 0.9) + 1),
                mean_energy_share=mean_energy / (energy.sum() + mean_energy),
                clipped_negative_eigenvalues=int((raw < 0).sum()))
        recorded.append((step, data["loops"], parts))
    assert recorded[-1][0] == through
    return recorded


def plot_spectra(records, output):
    final_step, passes, last = records[-1]
    fig, axes = plt.subplots(2, 3, figsize=(12.9, 6.95), gridspec_kw={"width_ratios": [1.15, 1, 0.73]})
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.075, right=0.96, wspace=0.38, hspace=0.47)
    header(fig, "Keys and values evolve differently across loop passes",
           "Native attention with tied weights, fresh K/V per pass  •  Same 32 held-out sequences at every checkpoint")
    handles = [Line2D([], [], color=ROUNDS[r - 1], lw=2, label=f"Pass {r}") for r in range(1, passes + 1)]
    fig.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(0.013, 0.894),
               ncol=passes, fontsize=9.5)
    for i, (kind, label) in enumerate((("key", "Keys"), ("val", "Values"))):
        trace, spectrum, heat = axes[i]
        for ax in (trace, spectrum):
            style(ax)
        for step in (17000, 30000, 41000):
            trace.axvline(step / 1000, color="#bac6ce", ls=":", lw=1)
        for r in range(1, passes + 1):
            name = (kind, r)
            curve = [(step / 1000, parts[name]["top1"]) for step, _, parts in records if name in parts]
            trace.plot(*zip(*curve), c=ROUNDS[r - 1], lw=1.8, marker="o", ms=2.2)
            p = last[name]["p"]
            available = p > 0
            spectrum.plot(np.arange(1, p.size + 1)[available], p[available], c=ROUNDS[r - 1], lw=1.7)
        trace.yaxis.set_major_formatter(PercentFormatter(1, decimals=0 if i == 0 else 1))
        trace.set_xlabel("Training updates (thousands)")
        trace.set_ylabel("Leading direction share")
        spectrum.set_xscale("log")
        spectrum.set_yscale("log")
        spectrum.set_xlabel("Eigenvalue index")
        spectrum.set_ylabel("Fraction of centered variance")
        spectrum.set_xlim(1, 1024)
        arr = np.array([[overlap(last[kind, a]["pc"], last[kind, b]["pc"], 32)
                         for b in range(1, passes + 1)] for a in range(1, passes + 1)])
        heat.imshow(arr, cmap="Blues", norm=Normalize(0, 1))
        heat.set_xticks(range(passes), [str(r) for r in range(1, passes + 1)])
        heat.set_yticks(range(passes), [str(r) for r in range(1, passes + 1)])
        heat.tick_params(length=0, labelsize=9, colors=MUTED)
        heat.spines[:].set_visible(False)
        heat.set_xlabel("Pass", color=MUTED)
        for a, b in np.ndindex(arr.shape):
            heat.text(b, a, f"{arr[a, b]:.2f}", ha="center", va="center", fontsize=10,
                      color="white" if arr[a, b] > 0.55 else INK)
        heading(trace, "ad"[i], f"{label} · concentration over training")
        heading(spectrum, "be"[i], f"{label} · spectrum at {final_step // 1000}k")
        heading(heat, "cf"[i], f"{label} · top-32 overlap")
    fig.text(0.018, 0.034, "Dotted lines mark pass additions. Covariances are centered. "
             "Top-32 overlap is 1 for identical subspaces and averages 0.031 for independent random subspaces.",
             fontsize=8.8, color=MUTED)
    write_figure(fig, output, "01_kv_geometry")


def geometry_tables(records, output):
    stats, adjacent, rotation = [], [], []
    previous = {}
    for step, _, blocks in records:
        for (kind, r), value in blocks.items():
            stats.append(dict(step=step, tensor=kind, pass_id=r,
                              **{k: v for k, v in value.items() if k not in ("p", "pc")}))
            for other in range(1, r):
                earlier = blocks[kind, other]["pc"]
                adjacent.append(dict(step=step, tensor=kind, pass_a=other, pass_b=r,
                                     top8=overlap(earlier, value["pc"], 8),
                                     top32=overlap(earlier, value["pc"], 32)))
            name = (kind, r)
            if name in previous:
                anchor, prior = previous[name]
                if step - anchor == 1000:
                    rotation.append(dict(step=step, prior_step=anchor, tensor=kind, pass_id=r,
                                         top8=overlap(prior, value["pc"], 8),
                                         top32=overlap(prior, value["pc"], 32)))
            previous[name] = (step, value["pc"])
    table(output / "kv_spectrum_summary.csv", stats)
    table(output / "kv_cross_pass_overlap.csv", adjacent)
    table(output / "kv_checkpoint_overlap.csv", rotation)


def plot_reuse(screen, confirm, output):
    fig, axes = plt.subplots(2 if confirm else 1, 3, figsize=(12.6, 6.85 if confirm else 4.55), squeeze=False)
    fig.subplots_adjust(top=0.805 if confirm else 0.75, bottom=0.14, left=0.087, right=0.97,
                        hspace=0.55, wspace=0.29)
    header(fig, "Keys can be reused at lower cost than values",
           f"Frozen R=4 at {screen['step']:,} updates  •  Same prompts and causal mask  •  Loss increase relative to native attention")
    fig.legend(handles=[Line2D([], [], color=color, marker="o", ls="none", label=f"Reuse {kind}")
                        for kind, color in MODES.items()], loc="upper left", bbox_to_anchor=(0.013, 0.889 if confirm else 0.85),
               frameon=False, ncol=3, fontsize=9.5)
    for row, results in enumerate([screen, confirm] if confirm else [screen]):
        for col, (group, title) in enumerate(GROUPS.items()):
            ax = axes[row, col]
            style(ax)
            points = [r for r in results["rows"] if r["group"] == group and r["source_pass"] != 0]
            sources = sorted({r["source_pass"] for r in points})
            ax.axhline(0, color="#899aa5", linewidth=0.85)
            for p in points:
                mode = p["reuse"]
                index = list(MODES).index(mode)
                x = sources.index(p["source_pass"]) + (index - 1) * (0.19 if row == 0 else 0.3)
                y = p["penalty"]
                ax.errorbar(x, y, yerr=[[max(0, y - p["bootstrap_lower"])],
                                        [max(0, p["bootstrap_upper"] - y)]],
                            color=MODES[mode], fmt="o", ms=4.8, lw=1.25, capsize=2.5)
            holds = results["sequences"]
            heading(ax, "abcdef"[row * 3 + col], title)
            ax.text(0.98, 0.97, f"{holds} sequences · {points[0]['positions']:,} targets",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
            ax.set_xlim(-0.5, len(sources) - 0.5)
            ax.margins(y=0.18)
            ax.set_xticks(range(len(sources)), [f"Pass {r}" for r in sources])
            if row == 1 or results.get("receiver_pass") == 4:
                ax.set_xlabel("Source reused on pass 4")
            else:
                ax.set_xlabel("Source reused on subsequent passes")
            if col == 0:
                ax.set_ylabel("Added NLL (nats/token)")
    note = "Whiskers show paired 95% sequence-bootstrap intervals."
    if confirm:
        note += " The second row uses separate sequences to check the pass-3-to-4 intervention."
    fig.text(0.018, 0.034, note,
             fontsize=8.8, color=MUTED)
    write_figure(fig, output, "02_frozen_cache_reuse")


def slope(values):
    return median((b[1] - a[1]) / (b[0] - a[0]) for a, b in combinations(values, 2))


def plot_paired(root, output):
    primary = read(root / "main/log.jsonl")
    baseline = next(r for r in primary if r["kind"] == "eval" and r["step"] == 41000 and r["loops"] == 3)
    reference = {r["tokens"]: r for r in primary if r["kind"] == "eval" and r["loops"] == 4
                 and 41000 < r["step"] <= 51000}
    fixed = {r["tokens"]: r for r in read(root / "fixed_r3_parallel/log.jsonl")
             if r["kind"] == "eval" and r["loops"] == 3 and 41000 <= r["step"] <= 51000}
    common = sorted(reference.keys() & fixed.keys())
    start = baseline["tokens"]

    def x(tokens):
        return (tokens - start) / 1e9

    def theme(ax, token_billion):
        style(ax)
        ax.set_xlim(-0.03, token_billion * 1.025)
        ax.set_xlabel("Additional training targets (billions)")

    fig, axes = plt.subplots(3, 2, figsize=(11.1, 9.0), gridspec_kw={"width_ratios": [1.28, 1]})
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.10, right=0.973, hspace=0.54, wspace=0.34)
    header(fig, "Fourth pass versus a fixed three-pass continuation",
           "Both arms start from the same 41,000-step weights and optimizer  •  10,000 matched updates through step 51,000")
    fig.legend(handles=[
        Line2D([], [], color=ROUNDS[2], ls="--", marker="s", label="Fixed R=3"),
        Line2D([], [], color=ROUNDS[3], marker="o", label="R=4"),
        Line2D([], [], color=INK, ls="none", marker="D", label="Common checkpoint, evaluated at R=3")],
        loc="upper left", bbox_to_anchor=(0.013, 0.91), frameon=False, ncol=3, fontsize=9)
    records, slopes = [], []
    for i, (name, metric) in enumerate(METRICS.items()):
        scores, gain = axes[i]
        for ax in (scores, gain):
            theme(ax, 10000 * 262144 / 1e9)
        scores.scatter([0], [baseline[metric]], c=INK, marker="D", s=23, zorder=4)
        for run, color, linestyle, marker in ((reference, ROUNDS[3], "-", "o"), (fixed, ROUNDS[2], "--", "s")):
            pts = [(x(t), row[metric]) for t, row in sorted(run.items()) if metric in row]
            if pts:
                scores.plot(*zip(*pts), c=color, ls=linestyle, marker=marker, lw=1.7, ms=4)
        scores.set_ylabel("NLL (nats/token)")
        heading(scores, "ace"[i], GROUPS[name])
        gain.axhline(0, color="#91a0aa", lw=0.9)
        matches = [t for t in common if metric in reference[t] and metric in fixed[t]]
        if matches:
            vals = [(x(t), fixed[t][metric] - reference[t][metric]) for t in matches]
            gain.plot(*zip(*vals), color=ROUNDS[3], marker="o", lw=1.7, ms=4)
            if len(vals) >= 3:
                change = slope(vals)
                fixed_decline = -slope([(x(t), fixed[t][metric]) for t in matches])
                loop_decline = -slope([(x(t), reference[t][metric]) for t in matches])
                slopes.append(dict(metric=metric, points=len(vals), start_step=fixed[matches[0]]["step"],
                                   end_step=fixed[matches[-1]]["step"], fixed_r3_decline_per_billion=fixed_decline,
                                   r4_decline_per_billion=loop_decline, gap_slope_per_billion=change))
                scores.text(0.025, 0.90, f"Decline / 1B: R=3 {fixed_decline:+.3f}, R=4 {loop_decline:+.3f}",
                            transform=scores.transAxes, color=MUTED, va="top", fontsize=8.5)
                gain.text(0.025, 0.90, f"Gap slope {change:+.3f} / 1B", transform=gain.transAxes,
                          color=MUTED, va="top", fontsize=8.5)
            for t in matches:
                records.append(dict(step=fixed[t]["step"], tokens=t, metric=metric, fixed_r3=fixed[t][metric],
                                    adaptive_r4=reference[t][metric], gain=fixed[t][metric] - reference[t][metric]))
        else:
            gain.set_ylim(-1, 1)
            gain.set_yticks([])
            gain.text(0.5, 0.58, "Awaiting paired observations", transform=gain.transAxes,
                      color=MUTED, ha="center", fontsize=10)
        gain.set_ylabel("Fixed R=3 − R=4")
        heading(gain, "bdf"[i], "Paired loss gap")
    fig.text(0.018, 0.025, "The immediately-after-add evaluation and the 500-update LR ramp are outside the fitted gap. "
             "Positive gap favors R=4.", fontsize=8.8, color=MUTED)
    write_figure(fig, output, "03_r3_r4_continuation")
    table(output / "r3_r4_paired_gaps.csv", records)
    table(output / "r3_r4_paired_slopes.csv", slopes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--through", type=int, default=48000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spectrum = spectra_rows(args.run / "main/svd", args.through)
    plot_spectra(spectrum, args.output)
    geometry_tables(spectrum, args.output)
    same_receiver = args.output / "reuse_final_pass_only/cache_reuse_probe.json"
    probe = same_receiver if same_receiver.exists() else args.output / "cache_reuse_probe.json"
    if probe.exists():
        remainder = args.output / "reuse_heldout_remainder/cache_reuse_probe.json"
        plot_reuse(json.loads(probe.read_text()), json.loads(remainder.read_text()) if remainder.exists() else None,
                   args.output)
    plot_paired(args.run, args.output)


if __name__ == "__main__":
    main()
