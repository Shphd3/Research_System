"""Plot logged language loss and per-head expert loads for this training branch."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


LAYERS = (4, 5, 6, 7)
LAYER_COLORS = ("#007c85", "#3659ab", "#a35016", "#8c458c")
A0_COLOR, BRANCH_COLOR, COMMON_COLOR = "#566580", "#007c85", "#bb5e2c"
LOSS_WINDOW, ROUTE_WINDOW, LOAD_WINDOW = 100, 20, 100


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def align(base_file, branch):
    wanted = {row["optimizer_step"]: row for row in branch}
    if len(wanted) != len(branch):
        raise ValueError("Duplicate optimizer step in branch history")
    baseline = {}
    last_step = max(wanted)
    with base_file.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["optimizer_step"]
            if step > last_step:
                break
            if step in wanted:
                baseline[step] = row
    if baseline.keys() != wanted.keys():
        raise ValueError("Some branch updates are missing from A0")
    reference = [baseline[row["optimizer_step"]] for row in branch]
    for row, anchor in zip(branch, reference):
        ours = (row["tokens_seen"], row["effective_tokens_per_update"], row["sample_mask_sha256"])
        theirs = (anchor["tokens_seen"], anchor["effective_tokens_per_update"],
                  anchor["global_sample_mask_sha256"])
        if ours != theirs:
            raise ValueError(f"Unmatched training targets at step {row['optimizer_step']}")
    return reference


def rolling_total(array, window):
    prefix = np.concatenate((np.zeros_like(array[:1]), np.cumsum(array, axis=0)))
    return prefix[window:] - prefix[:-window]


def load_array(records):
    counts = np.array([row["head_expert_loads"] for row in records], dtype=np.int64)
    expected = np.array([row["effective_tokens_per_update"] for row in records])
    if counts.shape[1:] != (4, 14, 8) or not (counts.sum(-1) == expected[:, None, None]).all():
        raise ValueError("Expected one selected leaf per valid token, layer and Q head")
    return counts


def pooled_shares(records):
    counts = load_array(records).sum(0)
    return counts / counts.sum(-1, keepdims=True)


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#bdc9d5")
    axis.grid(axis="y", color="#e6edf4", linewidth=0.85)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6)


def moving_loss(branch, baseline, window):
    x = np.array([r["tokens_seen"] for r in branch]) / 1e9
    counts = np.array([r["effective_tokens_per_update"] for r in branch])
    ours = np.array([r["train_lm_loss"] for r in branch])
    a0 = np.array([r["lm_loss"] for r in baseline])
    denominator = rolling_total(counts, window)
    return (x[window - 1:], rolling_total(ours * counts, window) / denominator,
            rolling_total(a0 * counts, window) / denominator)


def plot_loss(path, branch, baseline, first_extraction, parent_step, new_rows):
    cut = len(branch) - len(new_rows)
    parent_x = branch[cut - 1]["tokens_seen"] / 1e9
    if branch[cut - 1]["optimizer_step"] != parent_step:
        raise ValueError("The original route does not end at the Common parent step")
    last_x = branch[-1]["tokens_seen"] / 1e9
    extract_x = next(r["tokens_seen"] / 1e9 for r in branch if r["optimizer_step"] == first_extraction)
    phases = [(branch[:cut], baseline[:cut], BRANCH_COLOR, "Original route, no load balance")]
    if new_rows:
        phases.append((branch[cut:], baseline[cut:], COMMON_COLOR, "Common discount, no load balance"))
    curves = [(*moving_loss(a, b, LOSS_WINDOW), color, label) for a, b, color, label in phases]
    a0_x, _, a0_full = moving_loss(branch, baseline, LOSS_WINDOW)
    zoom_left = max(a0_x[0], last_x - 0.080)

    fig = plt.figure(figsize=(13.4, 8.5), facecolor="white")
    fig.suptitle("Training loss before and after Common discount", x=0.083, y=0.975,
                 ha="left", fontsize=25, weight="bold")
    fig.text(0.085, 0.904,
             f"{len(branch):,} batches matched to A0  •  Language-model NLL  •  Windows stay within each branch phase",
             color="#566580", fontsize=11.5, va="top")
    grid = fig.add_gridspec(2, 2, left=0.083, right=0.965, top=0.781, bottom=0.125,
                            width_ratios=(1.52, 1), height_ratios=(1.42, 1), hspace=0.43, wspace=0.21)
    main, zoom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    gap, near = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for axis in (main, zoom, gap, near):
        style(axis)
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.yaxis.set_major_locator(MaxNLocator(5))
        if new_rows:
            axis.axvline(parent_x, lw=1.25, ls=":", color="#826055", zorder=0)
    for axis in (main, zoom):
        axis.plot(a0_x, a0_full, color=A0_COLOR, lw=2.0, label="A0")
        for x, ours, _, color, label in curves:
            axis.plot(x, ours, color=color, lw=2.15, label=label)
    handles, labels = main.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.076, 0.867),
               ncols=len(handles), frameon=False, handlelength=2.6, fontsize=10.5)
    main.set_title("From the 1B branch point  ·  100-update mean", loc="left", pad=10, fontsize=12.3, weight="bold")
    main.set_xlim(1.00, last_x + 0.006)
    main.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    main.set_ylabel("Training NLL (nat)")
    main.axvline(extract_x, lw=1, ls="--", color="#a3afbf", zorder=0)
    zoom.set_title("Latest interval  ·  100-update mean", loc="left", pad=10, fontsize=12.3, weight="bold")
    zoom.set_xlim(zoom_left, last_x + 0.002)
    tail = np.concatenate([a0_full[a0_x >= zoom_left]] + [ours[x >= zoom_left] for x, ours, _, _, _ in curves])
    pad = max(float(np.ptp(tail)) * 0.12, 0.002)
    zoom.set_ylim(tail.min() - pad, tail.max() + pad)
    if curves[-1][0].size:
        last_gap = (curves[-1][1][-1] - curves[-1][2][-1]) * 1_000
        zoom.text(0.98, 0.95, f"Last 100 updates  ·  {last_gap:+.2f} milli-nat vs A0",
                  ha="right", va="top", transform=zoom.transAxes, fontsize=9.3,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=2.5))
    for axis, window in ((gap, LOSS_WINDOW), (near, 20)):
        axis.axhline(0, color="#778498", lw=0.9, ls="--")
        for a, b, color, _ in phases:
            x, ours, a0 = moving_loss(a, b, window)
            delta = (ours - a0) * 1_000
            axis.fill_between(x, 0, delta, color=color, alpha=0.11)
            axis.plot(x, delta, color=color, lw=1.65)
    gap.set_xlim(main.get_xlim())
    gap.set_title("Paired loss gap  ·  100-update mean", loc="left", pad=10, fontsize=12.3, weight="bold")
    gap.set_ylabel("Branch minus A0 (milli-nat)")
    gap.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    near.set_title("Around the switch  ·  20-update mean", loc="left", pad=10, fontsize=12.3, weight="bold")
    limits = (parent_x - 0.032, parent_x + 0.032) if new_rows else (parent_x - 0.064, parent_x + 0.002)
    near.set_xlim(*limits)
    local = []
    for a, b, _, _ in phases:
        x, ours, a0 = moving_loss(a, b, 20)
        local.extend(((ours - a0) * 1_000)[(x >= limits[0]) & (x <= limits[1])])
    if local:
        near.set_ylim(min(0, min(local)) - 0.6, max(local) + 1.2)
    if new_rows:
        near.text(parent_x + 0.0008, 0.94, f"Switch at {parent_x:.3f}B", color="#826055", va="top",
                  transform=near.get_xaxis_transform(), fontsize=9)
    fig.text(0.523, 0.066, "Cumulative valid training tokens (billions)", ha="center", fontsize=10.3)
    fig.text(0.083, 0.026, f"First RankOne extraction at {extract_x:.3f}B  ·  "
             f"Last observed step {branch[-1]['optimizer_step']:,} at {last_x:.3f}B",
             color="#566580", fontsize=9.5)
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)


def plot_routes(path, all_routes, latest, first_extraction, newest_label):
    counts = rolling_total(load_array(all_routes), ROUTE_WINDOW)
    shares = counts / counts.sum(-1, keepdims=True)
    top = shares.max(-1).mean(-1)
    x = np.array([r["optimizer_step"] for r in all_routes])[ROUTE_WINDOW - 1:]
    heat = pooled_shares(latest)
    fig = plt.figure(figsize=(13.1, 9.3), facecolor="white")
    fig.suptitle("How each Q head distributes tokens", x=0.074, y=0.975, ha="left", fontsize=25, weight="bold")
    fig.text(0.074, 0.914, f"{newest_label}  •  Heatmaps pool steps {latest[0]['optimizer_step']:,}–"
             f"{latest[-1]['optimizer_step']:,}  •  One expert per token per head",
             color="#566580", fontsize=11.4, va="top")
    grid = fig.add_gridspec(2, 5, left=0.073, right=0.945, top=0.832, bottom=0.10,
                            height_ratios=(1, 2), width_ratios=(1, 1, 1, 1, 0.10), hspace=0.44, wspace=0.25)
    axis = fig.add_subplot(grid[0, :4])
    style(axis)
    for i, (layer, color) in enumerate(zip(LAYERS, LAYER_COLORS)):
        axis.plot(x, top[:, i] * 100, label=f"L{layer}", lw=2, color=color)
    axis.axvline(first_extraction + 0.5, color="#718096", lw=1, ls="--")
    axis.text(first_extraction + 12, 97, "First RankOne extraction", color="#536480", fontsize=9.5, va="top")
    axis.set_ylim(15, 100)
    axis.set_xlim(x[0], x[-1] + 15)
    axis.set_title(f"Mean share of each head’s busiest expert  ·  {ROUTE_WINDOW}-update windows",
                   loc="left", fontsize=13, weight="bold", pad=12)
    axis.set_xlabel("Optimizer step")
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    axis.legend(loc="upper left", ncols=4, frameon=False, fontsize=9.6, handlelength=2)
    palette = LinearSegmentedColormap.from_list("expert share", ("#f3f8fc", "#9bd3df", "#2686a3", "#132f62"))
    for i, layer in enumerate(LAYERS):
        ax = fig.add_subplot(grid[1, i])
        im = ax.imshow(heat[i] * 100, cmap=palette, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
        ax.set_title(f"L{layer}   {heat[i].max(-1).mean():.1%} mean top share", loc="left", pad=9,
                     color=LAYER_COLORS[i], fontsize=10.7, weight="bold")
        ax.set_xticks(range(8), [f"E{j}" for j in range(8)], fontsize=8.1)
        ax.set_yticks(range(14), [f"H{j}" for j in range(14)] if i == 0 else [""] * 14, fontsize=8.4)
        ax.tick_params(length=0, pad=3)
        ax.spines[:].set_visible(False)
        for head, expert in enumerate(heat[i].argmax(-1)):
            v = heat[i, head, expert] * 100
            ax.text(expert, head, f"{v:.0f}", ha="center", va="center", fontsize=7.5, weight="bold",
                    color="#f8fbff" if v >= 57 else "#102c47")
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[1, 4]), ticks=np.arange(0, 101, 25))
    bar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    bar.ax.tick_params(length=0, labelsize=8.8)
    bar.outline.set_visible(False)
    fig.text(0.074, 0.035, "Each row sums to 100%. The printed number is the top expert’s percentage. "
             "Heads choose independently from the layer’s expert IDs.", color="#566580", fontsize=9.6)
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)


def loss_record(branch, baseline, lo, hi):
    pairs = [(a, b) for a, b in zip(branch, baseline) if lo <= a["optimizer_step"] <= hi]
    ours, reference = zip(*pairs)
    w = [a["effective_tokens_per_update"] for a in ours]
    a = np.average([r["train_lm_loss"] for r in ours], weights=w)
    b = np.average([r["lm_loss"] for r in reference], weights=w)
    return dict(first_step=ours[0]["optimizer_step"], last_step=ours[-1]["optimizer_step"],
                updates=len(w), valid_tokens=sum(w), branch_nll=float(a), a0_nll=float(b), delta_nll=float(a-b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "out", "platform"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--loss-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    config = read_json(root / "release_03/config.json")
    platform = read_json(args.platform)
    base_file = Path(config["a0_root"]) / "runs/formal/metrics.jsonl"
    fade_file = root / "formal/fade/history.jsonl"
    detail_file = root / "formal/detail/history.jsonl"
    common_file = root / "formal_common/detail/history.jsonl"
    fade, detail, common = map(rows, (fade_file, detail_file, common_file))
    branch = fade + detail + common
    reference = align(base_file, branch)
    extraction = min(e["global_step"] for e in rows(root / "formal/detail/rankone.jsonl")
                     if e.get("event") == "rankone_extraction")
    parent_step = read_json(root / "router_common_policy/common_policy.json")["parent_step"]
    plot_loss(args.out / "a0_training_loss.png", branch, reference, extraction, parent_step, common)

    spike, spike_a0 = max(zip(branch, reference), key=lambda pair: pair[1]["lm_loss"] - pair[0]["train_lm_loss"])
    report = dict(platform=platform, exact_pairs=len(branch), common_updates=len(common),
                  endpoints=dict(last_step=branch[-1]["optimizer_step"], last_tokens=branch[-1]["tokens_seen"],
                                 first_extraction=extraction, formal_parent_step=parent_step),
                  aligned_files=[str(p) for p in (base_file, fade_file, detail_file, common_file) if p.is_file()],
                  loss={"all": loss_record(branch, reference, branch[0]["optimizer_step"],
                                           branch[-1]["optimizer_step"]),
                        **{f"last_{n}": loss_record(branch, reference, branch[-n]["optimizer_step"],
                                                   branch[-1]["optimizer_step"]) for n in (50, 100, 200, 300)}},
                  largest_a0_loss_excess=dict(step=spike["optimizer_step"], tokens=spike["tokens_seen"],
                                              branch_nll=spike["train_lm_loss"], a0_nll=spike_a0["lm_loss"]))
    if common:
        end = common[-1]["optimizer_step"]
        n = min(LOSS_WINDOW, len(common), len(detail))
        report["switch_windows"] = dict(
            original_final=loss_record(branch, reference, parent_step - n + 1, parent_step),
            common_first=loss_record(branch, reference, parent_step + 1, parent_step + n),
            common_latest=loss_record(branch, reference, end - n + 1, end),
        )
    if not args.loss_only:
        chosen = (common or detail)[-LOAD_WINDOW:]
        newest_label = "Frequency-discounted scoring" if common else "Original expert scoring"
        plot_routes(args.out / "head_expert_distribution.png", detail + common, chosen, extraction, newest_label)
        heat = pooled_shares(chosen)
        max_share = heat.max(-1)
        effective = np.exp(-(heat * np.log(heat.clip(1e-300))).sum(-1))
        report["route"] = dict(source=newest_label, first_step=chosen[0]["optimizer_step"],
                               last_step=chosen[-1]["optimizer_step"], updates=len(chosen),
                               heads_over_95=int((max_share > .95).sum()), heads_over_75=int((max_share > .75).sum()),
                               layer_mean_top_share=max_share.mean(-1).tolist(),
                               layer_mean_effective_experts=effective.mean(-1).tolist(),
                               picks=heat.argmax(-1).tolist(), top_shares=max_share.tolist(), shares=heat.tolist())
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.3,
                         "text.color": "#182c44", "axes.labelcolor": "#233a51",
                         "xtick.color": "#475d75", "ytick.color": "#475d75"})
    main()
