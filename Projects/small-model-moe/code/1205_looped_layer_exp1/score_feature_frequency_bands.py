"""Compare fixed and added loops in 16 frozen teacher-SAE frequency bands."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

from experiment1 import TokenSequences
from plot_kv_loop_review import INK, MUTED, header, style, table
from plot_run import write_figure
from replay_pairwise_checkpoints import CONTEXT, FORKS
from score_pairwise_features import center_by_target, feature_occurrences, load_loss, per_sequence_sums

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator


BANDS = 16
VOCAB = 50257
FAMILY_CUTOFF = NormalDist().inv_cdf(1 - 0.05 / (2 * BANDS * len(FORKS)))


def split_frequency(counts, sequence_counts):
    eligible = np.flatnonzero((counts >= 32) & (sequence_counts >= 8))
    eligible = eligible[np.lexsort((eligible, counts[eligible]))]
    edges = np.flatnonzero(np.diff(counts[eligible])) + 1
    cuts = [int(edges[np.argmin(np.abs(edges - size * len(eligible) / BANDS))])
            for size in range(1, BANDS)]
    assert len(set(cuts)) == BANDS - 1 and cuts == sorted(cuts)
    groups = np.split(eligible, cuts)
    return eligible, groups


def target_weights(hits, bands, support, weights, targets, target_count):
    load = np.zeros((BANDS, VOCAB))
    positions = np.zeros(BANDS, dtype=np.int64)
    offsets = np.arange(BANDS)[:, None] * VOCAB
    for (token, labels), ids in zip(hits, targets):
        keep = support[labels]
        token, labels = token[keep], labels[keep]
        weighted = np.bincount(bands[labels] * CONTEXT + token, weights=weights[labels],
                               minlength=BANDS * CONTEXT).reshape(BANDS, CONTEXT)
        positions += np.count_nonzero(weighted, axis=1)
        load += np.bincount((offsets + ids).ravel(), weights=weighted.ravel(),
                            minlength=BANDS * VOCAB).reshape(BANDS, VOCAB)
    np.testing.assert_allclose(load.sum(axis=1), 1.0, atol=1e-10)
    return np.divide(load, target_count, out=np.zeros_like(load), where=target_count > 0), positions


def confidence(influence):
    sequences = len(influence)
    return np.sqrt(np.square(influence).sum(axis=0) * sequences / (sequences - 1))


def score_gain(diff, counts, hits, weights, totals):
    sums = per_sequence_sums(diff, hits, len(totals))
    total_loss = sums.sum(axis=0)
    means = total_loss / totals.clip(min=1)
    estimate = total_loss @ weights
    influence = sums @ weights - counts @ (means[:, None] * weights)
    return estimate, influence, means


def plot_results(records, output):
    primary = [[row for row in records if row["stage"] == f"R={r} vs R={r + 1}"] for r, *_ in FORKS]
    band_ticks = range(1, BANDS + 1)
    nll_fig, nll_axes = plt.subplots(1, 3, figsize=(13.8, 4.3), sharey=True)
    nll_fig.subplots_adjust(top=0.71, bottom=0.23, left=0.076, right=0.98, wspace=0.21)
    header(nll_fig, "Teacher feature frequency and next-token loss",
           "Equal weight per supported feature  •  Training-calibration frequency increases left to right")
    styles = (("fork_nll", "Shared fork", "#8396a6", ":"),
              ("fixed_nll", "Fixed loop count", "#b05435", "--"),
              ("added_nll", "One more loop", "#216886", "-"))
    nll_fig.legend(handles=[Line2D([], [], color=c, ls=ls, marker="o", ms=3, label=label)
                            for _, label, c, ls in styles], loc="upper left", bbox_to_anchor=(0.016, 0.86),
                   ncol=3, frameon=False)
    gain_fig, gain_axes = plt.subplots(2, 3, figsize=(13.8, 6.8), sharex=True)
    gain_fig.subplots_adjust(top=0.80, bottom=0.14, left=0.081, right=0.98, hspace=0.47, wspace=0.28)
    header(gain_fig, "Where does an added loop improve prediction?",
           "95% simultaneous intervals across 48 estimates per metric")
    for col, (rows, nll_ax) in enumerate(zip(primary, nll_axes)):
        x = [row["band"] for row in rows]
        start, end = rows[0]["start_step"] // 1000, rows[0]["end_step"] // 1000
        stage = f"{rows[0]['stage']}  ·  {start}k–{end}k"
        style(nll_ax)
        nll_ax.set_title(stage, loc="left", weight="bold", color=INK, fontsize=11)
        nll_ax.set(xlim=(0.6, 16.4), xlabel="Frequency band")
        nll_ax.xaxis.set_major_locator(FixedLocator(band_ticks))
        for key, _, color, ls in styles:
            nll_ax.plot(x, [row[key] for row in rows], c=color, ls=ls, lw=1.6, marker="o", ms=3)
        if col == 0:
            nll_ax.set_ylabel("Held-out NLL (nats/token)")
        for index, (prefix, title, color) in enumerate((
                ("raw", "Raw NLL gain", "#216886"),
                ("adjusted", "Gain after target-ID centering", "#995032"))):
            ax = gain_axes[index, col]
            style(ax)
            if index == 0:
                ax.set_title(stage, loc="left", weight="bold", color=INK, fontsize=11)
            ax.axhline(0, color="#9babb7", lw=0.9, ls="--")
            y = np.array([row[f"{prefix}_gain"] for row in rows])
            half = np.array([row[f"{prefix}_sim95_hi"] for row in rows]) - y
            ax.errorbar(x, y, yerr=half, c=color, lw=1.25, marker="o", ms=3, capsize=2)
            if col == 0:
                ax.set_ylabel(f"{title}\n(nats/token)")
            if index == 1:
                ax.set_xlabel("Frequency band")
            ax.set_xlim(0.6, 16.4)
            ax.xaxis.set_major_locator(FixedLocator(band_ticks))
    nll_fig.text(0.018, 0.049, "Bands 1 and 16 are the least and most frequent eligible SAE features.",
                 fontsize=9, color=MUTED)
    gain_fig.text(0.018, 0.035, "The stages use separate vertical scales. Centering removes each target ID’s mean gain "
                  "over aligned positions.", fontsize=9, color=MUTED)
    write_figure(nll_fig, output, "frequency_band_loss")
    write_figure(gain_fig, output, "frequency_band_gain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.replay / "teacher_frequency_annotation_receipt.json").read_text())["teacher_metadata"]
    previous = json.loads((args.replay / "teacher_feature_pairwise_summary.json").read_text())
    data = args.run / "input/bins"
    heldout = TokenSequences(str(data), "heldout", CONTEXT, limit=meta["heldout_sequences"])
    targets = heldout.get(range(len(heldout))).numpy()[:, 1:]
    manifest_hash = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    with np.load(args.run / "teacher_sae/heldout_labels.npz", allow_pickle=False) as original:
        sequence_counts = original["calibration_sequences_per_feature"]
        assert original["data_manifest_sha256"].item() == manifest_hash
    with np.load(args.replay / "teacher_frequency_annotations.npz", allow_pickle=False) as annotation:
        assert annotation["data_manifest_sha256"].item() == manifest_hash == meta["data_manifest_sha256"]
        frequency = annotation["calibration_counts"]
        eligible, groups = split_frequency(frequency, sequence_counts)
        low, high = annotation["low_ids"], annotation["high_ids"]
        assert np.array_equal(eligible[:len(low)], low) and np.array_equal(eligible[-len(high):], high)
        aligned = annotation["aligned"]
        counts, hits = feature_occurrences(annotation["features"], eligible)
    totals = counts.sum(axis=0)
    sequence_support = np.count_nonzero(counts, axis=0)
    support = (totals >= 32) & (sequence_support >= 8)
    bands = np.repeat(np.arange(BANDS), [len(group) for group in groups])
    band_counts = np.bincount(bands[support], minlength=BANDS)
    assert np.all(band_counts > 0)
    weights = np.zeros((len(eligible), BANDS))
    weights[np.flatnonzero(support), bands[support]] = 1 / (totals[support] * band_counts[bands[support]])
    target_count = np.bincount(targets[aligned], minlength=VOCAB)
    token_coefficients, covered = target_weights(hits, bands, support, weights.sum(axis=1), targets, target_count)
    band_rows = []
    for index, group in enumerate(groups):
        kept = (bands == index) & support
        band_rows.append(dict(band=index + 1, calibration_count_min=int(frequency[group].min()),
                              calibration_count_max=int(frequency[group].max()),
                              calibration_positions=meta["calibration_aligned_positions"], frozen_features=len(group),
                              features=int(band_counts[index]), activation_events=int(totals[kept].sum()),
                              unique_heldout_positions=int(covered[index]),
                              median_positions_per_feature=float(np.median(totals[kept]))))

    receipts = {}

    @lru_cache(maxsize=None)
    def checkpoint_loss(step, native, depth):
        values = load_loss(args.replay, step, native, depth)
        key = f"{step}_r{native}_eval{depth}"
        receipt = json.loads((args.replay / "replay" / key / "receipt.json").read_text())
        assert values is not None and values.shape == targets.shape and np.isfinite(values).all()
        np.testing.assert_allclose(values.mean(dtype=np.float64), receipt["replay_nll"], atol=1e-7)
        receipts[key] = receipt["checkpoint_sha256"]
        return values

    @lru_cache(maxsize=None)
    def mean_nll(step, native, depth):
        arr = checkpoint_loss(step, native, depth)
        return per_sequence_sums(arr, hits, len(eligible)).sum(axis=0) @ weights

    records, contrasts = [], []
    windows = [(r, start, end, f"{r}-{r+1}") for r, start, end, _, _ in FORKS]
    windows.append((3, 41000, 50000, "3-4_at_50000"))
    for r, start, end, label in windows:
        stage = f"R={r} vs R={r + 1}" + (" at 50k" if end == 50000 else "")
        fixed, added = checkpoint_loss(end, r, r), checkpoint_loss(end, r + 1, r + 1)
        diff = fixed - added
        centered = center_by_target(diff, targets, aligned, target_count)
        raw, raw_influence, raw_features = score_gain(diff, counts, hits, weights, totals)
        adjusted, adjusted_influence, adjusted_features = score_gain(centered, counts, hits, weights, totals)
        for seq, (ids, residual) in enumerate(zip(targets, centered)):
            # Account for estimating each target mean on the same held-out panel.
            adjusted_influence[seq] -= token_coefficients[:, ids] @ (residual * aligned[seq])
        mean_values = [mean_nll(s, k, d) for s, k, d in
                       ((start, r, r), (start, r, r + 1), (end, r, r), (end, r + 1, r + 1))]
        np.testing.assert_allclose(raw, mean_values[2] - mean_values[3], atol=2e-7)
        for name, which in (("low", (np.arange(len(eligible)) < len(low)) & support),
                            ("high", (np.arange(len(eligible)) >= len(eligible) - len(high)) & support)):
            legacy = previous[label]["macro_features"][name]
            np.testing.assert_allclose((raw_features[which].mean(), adjusted_features[which].mean()),
                                       (legacy["gain"], legacy["same_target_centered_gain"]), atol=2e-7)
        raw_se, adjusted_se = confidence(raw_influence), confidence(adjusted_influence)
        for i, band in enumerate(band_rows):
            row = dict(stage=stage, start_step=start, end_step=end, **band,
                       fork_nll=mean_values[0][i], instant_added_nll=mean_values[1][i],
                       fixed_nll=mean_values[2][i], added_nll=mean_values[3][i])
            for prefix, values, se in (("raw", raw, raw_se), ("adjusted", adjusted, adjusted_se)):
                row.update({f"{prefix}_gain": values[i], f"{prefix}_ci95_lo": values[i] - 1.96 * se[i],
                            f"{prefix}_ci95_hi": values[i] + 1.96 * se[i],
                            f"{prefix}_sim95_lo": values[i] - FAMILY_CUTOFF * se[i],
                            f"{prefix}_sim95_hi": values[i] + FAMILY_CUTOFF * se[i]})
            records.append(row)
        raw_gap, adjusted_gap = raw[0] - raw[-1], adjusted[0] - adjusted[-1]
        se = confidence(adjusted_influence[:, 0] - adjusted_influence[:, -1])
        contrasts.append(dict(stage=stage, lowest_minus_highest_raw_gain=raw_gap,
                              lowest_minus_highest_adjusted_gain=adjusted_gap,
                              adjusted_ci95=[adjusted_gap - 1.96 * se, adjusted_gap + 1.96 * se]))
        print(f"{stage} at {end}: scored {BANDS} bands", flush=True)

    table(args.output / "frequency_bands.csv", band_rows)
    table(args.output / "frequency_band_losses.csv", records)
    table(args.output / "feature_frequency_membership.csv", [
        dict(feature_id=int(feature), band=int(band)+1, calibration_activations=int(frequency[feature]),
             heldout_activations=int(occurrences), heldout_sequences=int(seqs), supported=bool(keep))
        for feature, band, occurrences, seqs, keep in zip(eligible, bands, totals, sequence_support, support)
    ])
    (args.output / "frequency_band_summary.json").write_text(json.dumps(
        dict(aligned_positions=int(aligned.sum()), heldout_sequences=len(heldout), supported_features=int(support.sum()),
             simultaneous_cutoff=FAMILY_CUTOFF, contrasts=contrasts, replay_checkpoint_sha256=receipts,
             data_manifest_sha256=manifest_hash), indent=2) + "\n")
    plot_results(records, args.output)


if __name__ == "__main__":
    main()
