"""Plot current Narrow896/A0 training and complete paired SAE-frequency EVAL.

Run with Python, NumPy and Matplotlib. The default paths locate the live candidate
and historical A0 JSONL, and the frozen held-out assets on MoE_Router.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
CANDIDATE_RUN = EXPERIMENTS / "1129_narrow896_shared_fine/runs/formal"
A0_RUN = EXPERIMENTS / "20261031_dense_order_aligned_moe_baseline/runs/formal"
EVAL_ROOT = EXPERIMENTS / "20261109_atom_concentration_regularizer"
EVAL_TOKENS = EVAL_ROOT / "data/EVAL_tokens.npy"
EVAL_WEIGHTS = EXPERIMENTS / "20261110_a5_gain_checks/data/EVAL_bin_weights.npy"
EVAL_SHA = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"
WEIGHTS_SHA = "3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99"
SEQUENCES = 1024
POSITIONS_PER_SEQUENCE = 2048
WINDOW = 50 * 262_144
BOOTSTRAP_REPLICATES = 2000
BLUE = "#147486"
GRAY = "#576577"
PURPLE = "#7b468c"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def training_rows(path):
    keys = ("optimizer_step", "tokens_seen", "global_sample_id_sha256",
            "global_sample_mask_sha256", "learning_rate", "lm_loss")
    # The candidate can append while this process reads; use a fixed byte snapshot.
    end = path.stat().st_size
    with path.open("rb") as source:
        while source.tell() < end:
            line = source.readline(end - source.tell())
            if not line.endswith(b"\n") or not line.strip(b"\0\n\r "):
                break
            row = json.loads(line)
            yield tuple(row[key] for key in keys)


def training_snapshot(candidate, a0):
    current = list(training_rows(candidate / "metrics.jsonl"))
    baseline = list(islice(training_rows(a0 / "metrics.jsonl"), len(current)))
    if len(baseline) != len(current) or not current:
        raise ValueError("A0 and candidate do not have a nonempty common prefix")
    for a, b in zip(current, baseline):
        if a[:-1] != b[:-1]:
            raise ValueError(f"Training stream mismatch at candidate step/tokens {a[:2]}, A0 {b[:2]}")
    steps = np.array([row[0] for row in current])
    tokens = np.array([row[1] for row in current])
    np.testing.assert_array_equal(steps, np.arange(1, len(steps) + 1))
    batch_tokens = np.diff(tokens, prepend=0)
    if np.any(batch_tokens <= 0):
        raise ValueError("Training effective tokens must increase at every update")
    loss = np.array([[row[-1] for row in baseline], [row[-1] for row in current]])
    if not np.isfinite(loss).all():
        raise ValueError("Training loss contains nonfinite values")
    starts = np.maximum(0, tokens - WINDOW)
    ends = np.r_[0, tokens]
    for_window = tokens - starts
    moving = []
    for values in loss:
        integral = np.r_[0.0, np.cumsum(values * batch_tokens)]
        moving.append((integral[1:] - np.interp(starts, ends, integral)) / for_window)
    digest = hashlib.sha256(json.dumps([row[:-1] for row in current], separators=(",", ":")).encode()).hexdigest()
    return steps, tokens, loss, np.array(moving), for_window, digest


def load_position_losses(path, expected):
    verify(path, expected)
    with np.load(path) as source:
        if "seq_ids" in source:
            np.testing.assert_array_equal(source["seq_ids"], np.arange(SEQUENCES))
        loss = source["loss"].reshape(SEQUENCES, POSITIONS_PER_SEQUENCE)
    if not np.isfinite(loss).all():
        raise ValueError(f"Nonfinite per-position losses in {path}")
    return loss.astype(np.float64)


def eval_snapshots(candidate):
    eval_files = sorted(candidate.glob("eval_*.json"))
    if not eval_files:
        raise ValueError(f"No held-out evaluation receipts in {candidate}")
    verify(EVAL_TOKENS, EVAL_SHA)
    verify(EVAL_WEIGHTS, WEIGHTS_SHA)
    weights = np.load(EVAL_WEIGHTS, mmap_mode="r").reshape(SEQUENCES, POSITIONS_PER_SEQUENCE, 10)
    denominator = weights.sum(axis=1, dtype=np.int64)
    draws = np.random.default_rng(17).multinomial(
        SEQUENCES, np.full(SEQUENCES, 1 / SEQUENCES), size=BOOTSTRAP_REPLICATES
    )
    boot_denominator = draws @ denominator.astype(np.float64)
    snapshots = []
    for receipt in (json.loads(path.read_text()) for path in eval_files):
        paired = receipt["paired_a0"]
        if paired["status"] != "PAIRED":
            continue
        reference = json.loads(Path(paired["reference"]).read_text())
        if (receipt["eval_token_sha256"] != EVAL_SHA or reference["eval_token_sha256"] != EVAL_SHA
                or receipt["eval_weights_sha256"] != WEIGHTS_SHA or reference["tokens"] != receipt["tokens"]
                or receipt["positions"] != SEQUENCES * POSITIONS_PER_SEQUENCE):
            raise ValueError(f"Unmatched held-out inputs at {receipt['tokens']} training tokens")
        a0 = load_position_losses(Path(paired["position_file"]), paired["position_sha256"])
        narrow = load_position_losses(Path(receipt["position_file"]), receipt["position_sha256"])
        a0_sum = np.einsum("ij,ijk->ik", a0, weights, dtype=np.float64)
        narrow_sum = np.einsum("ij,ijk->ik", narrow, weights, dtype=np.float64)
        delta = narrow_sum - a0_sum
        band_counts = denominator.sum(axis=0)
        band_a0 = a0_sum.sum(axis=0) / band_counts
        band_narrow = narrow_sum.sum(axis=0) / band_counts
        band_delta = delta.sum(axis=0) / band_counts
        ci = np.quantile((draws @ delta) / boot_denominator, [.025, .975], axis=0)

        bands = receipt["bands"]
        np.testing.assert_array_equal(band_counts, [bands[str(band)]["weight"] for band in range(10)])
        np.testing.assert_allclose(band_narrow, [bands[str(band)]["nll"] for band in range(10)], atol=1e-10)
        low_slice = slice(0, 3)
        low_den = denominator[:, low_slice].sum(axis=1)
        low_delta = delta[:, low_slice].sum(axis=1)
        low_boot = (draws @ low_delta) / (draws @ low_den.astype(np.float64))
        official = paired["comparisons"]["sae_low"]
        np.testing.assert_allclose(
            [low_delta.sum() / low_den.sum(), *np.quantile(low_boot, [.025, .975])],
            [official[key] for key in ("delta_nll", "ci_low", "ci_high")],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            [a0.mean(), narrow.mean()], [paired["comparisons"]["overall"][f"{arm}_nll"] for arm in ("a0", "candidate")],
            atol=1e-10,
        )
        snapshots.append((receipt["tokens"], band_counts, band_a0, band_narrow, band_delta, ci, paired["comparisons"]))
    if not snapshots:
        raise ValueError("No exact-token matched full EVAL receipts")
    return sorted(snapshots, key=lambda row: row[0])


def write_csv(path, header, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)


def save(fig, path):
    temporary = path.with_suffix(".png.tmp")
    fig.savefig(temporary, dpi=200, format="png", facecolor=fig.get_facecolor())
    temporary.replace(path)
    plt.close(fig)


def axes_style(axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b8c3cc")
        ax.tick_params(colors="#334155")
        ax.grid(axis="y", color="#e4eaef", zorder=0)
        ax.set_axisbelow(True)


def training_figure(path, tokens, moving, stamp):
    fig, (main, diff) = plt.subplots(
        2, 1, sharex=True, figsize=(10.5, 6.5), gridspec_kw={"height_ratios": [2.3, 1]}
    )
    fig.subplots_adjust(left=.11, right=.97, top=.84, bottom=.15, hspace=.20)
    x = tokens / 1e9
    main.plot(x, moving[0], color=GRAY, label="A0", lw=2.2)
    main.plot(x, moving[1], color=BLUE, label="Narrow896-SharedFine", lw=1.8)
    main.set_ylabel("Training NLL (nats/token)")
    main.legend(loc="upper right", frameon=False, ncol=2)
    diff.axhline(0, color=GRAY, linewidth=.9, linestyle="--")
    delta = moving[1] - moving[0]
    diff.plot(x, delta, color=BLUE, lw=1.25)
    diff.set(ylabel="Candidate − A0", xlabel="Effective training tokens (billions)")
    axes_style((main, diff))
    fig.text(.11, .945, "Training loss on the matched token stream", fontsize=19, weight="bold", color="#192b3c")
    fig.text(.11, .898, f"Through {tokens[-1]:,} effective tokens  •  {len(tokens):,} matched updates", fontsize=10, color="#334155")
    fig.text(.11, .045, f"Trailing {WINDOW:,}-token, token-weighted mean  •  snapshot {stamp}", fontsize=9, color="#495d70")
    save(fig, path)


def heldout_figure(path, snapshots):
    color = [BLUE, PURPLE, "#9a5a16"]
    fig, (main, delta_ax) = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=.09, right=.98, top=.77, bottom=.22, wspace=.27)
    bands = np.arange(10)
    for index, (tokens, _, a0, narrow, delta, ci, _) in enumerate(snapshots):
        paint = color[index % len(color)]
        main.plot(bands, a0, marker="o", markersize=3, color=paint, ls="--", alpha=.73, lw=1.45)
        main.plot(bands, narrow, marker="o", markersize=3, color=paint, lw=1.8)
        offset = .16 * (index - (len(snapshots) - 1) / 2)
        shown = bands + offset
        delta_ax.vlines(shown, ci[0], ci[1], color=paint, lw=1.35, alpha=.85)
        delta_ax.plot(shown, delta, "o-", markersize=4.5, color=paint, lw=1.45, label=f"{tokens / 1e9:g}B")
    delta_ax.axhline(0, color=GRAY, lw=.9, ls="--")
    main.set(ylabel="Held-out NLL (nats/token)", title="NLL by frequency band")
    delta_ax.set(ylabel="Candidate − A0 NLL", title="Paired NLL difference")
    for ax in (main, delta_ax):
        ax.set(xticks=bands, xlim=(-.33, 9.33), xlabel="Frozen SAE frequency band (low → high)")
    axes_style((main, delta_ax))
    delta_ax.legend(frameon=False, ncol=len(snapshots))
    fig.text(.09, .936, "Held-out loss by SAE activation frequency", fontsize=19, weight="bold", color="#192b3c")
    fig.text(.09, .880, "Solid = Narrow896-SharedFine   •   Dashed = A0   •   Colors indicate matched training-token milestones",
             fontsize=10, color="#334155")
    fig.text(.09, .087, "1,024 held-out sequences × 2,048 predicted positions  •  SAE activation-count weights  •  95% paired sequence-bootstrap intervals",
             fontsize=9, color="#495d70")
    fig.text(.09, .044, "Bands use deciles of log activation frequency among SAE features active in DEV. A position can contribute several events.",
             fontsize=9, color="#495d70")
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-run", type=Path, default=CANDIDATE_RUN)
    parser.add_argument("--a0-run", type=Path, default=A0_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[3] / "daily_research_reports/1129/meeting_report")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    steps, tokens, loss, moving, windows, digest = training_snapshot(args.candidate_run, args.a0_run)
    snapshots = eval_snapshots(args.candidate_run)
    train_fields = ["optimizer_step", "effective_tokens", "a0_nll", "candidate_nll", "window_tokens",
                    "a0_smoothed_nll", "candidate_smoothed_nll", "delta_smoothed_nll"]
    write_csv(args.out_dir / "narrow896_training_loss.csv", train_fields,
              zip(steps, tokens, *loss, windows, *moving, moving[1] - moving[0]))
    write_csv(
        args.out_dir / "narrow896_sae_frequency_nll.csv",
        ["effective_tokens", "sae_frequency_bin", "activation_events", "a0_nll", "candidate_nll",
         "delta_nll", "ci_low", "ci_high", "sequences", "positions_per_sequence", "bootstrap_replicates"],
        ((token, band, count[band], a0[band], candidate[band], delta[band], ci[0, band], ci[1, band],
          SEQUENCES, POSITIONS_PER_SEQUENCE, BOOTSTRAP_REPLICATES)
         for token, count, a0, candidate, delta, ci, _ in snapshots for band in range(10)),
    )
    aggregate_fields = ["a0_nll", "candidate_nll", "delta_nll", "ci_low", "ci_high", "weight"]
    write_csv(args.out_dir / "narrow896_heldout_summary.csv", ["effective_tokens", "metric", *aggregate_fields],
              ((row[0], metric, *(values[key] for key in aggregate_fields))
               for row in snapshots for metric, values in row[-1].items()))
    training_figure(args.out_dir / "narrow896_training_loss.png", tokens, moving, stamp)
    heldout_figure(args.out_dir / "narrow896_sae_frequency_nll.png", snapshots)
    print(f"Matched updates: {len(steps)}, tokens: {tokens[-1]:,}, snapshot: {stamp}, stream SHA-256: {digest}")
    print(f"Smoothed end NLL: A0 {moving[0, -1]:.6f}, Narrow896 {moving[1, -1]:.6f}, delta {moving[1, -1] - moving[0, -1]:+.6f}")
    for token, _, _, _, delta, _, metrics in snapshots:
        print(f"{token:,} tokens, ten deltas: " + ", ".join(f"{value:+.5f}" for value in delta))
        for metric, values in metrics.items():
            print(f"{metric}: {values['delta_nll']:+.6f} [{values['ci_low']:+.6f}, {values['ci_high']:+.6f}]")


if __name__ == "__main__":
    main()
