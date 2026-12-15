"""Measure paired losses at positions where the frozen teacher SAE feature fires."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from experiment1 import TokenSequences
from replay_pairwise_checkpoints import CONTEXT, FORKS


def load_loss(output, step, native, depth=None):
    folder = output / "replay" / f"{step}_r{native}_eval{depth or native}"
    if (folder / "receipt.json").is_file():
        return np.load(folder / "nll.npy", mmap_mode="r")
    return None


def feature_occurrences(features, feature_ids):
    column = np.full(30001, -1, dtype=np.int16)
    column[feature_ids] = np.arange(len(feature_ids))
    counts = np.empty((len(features), len(feature_ids)), dtype=np.float64)
    hits = []
    for seq, activated in enumerate(features):
        mapped = column[activated]
        token, slot = np.nonzero(mapped >= 0)
        labels = mapped[token, slot]
        hits.append((token.astype(np.int16), labels))
        counts[seq] = np.bincount(labels, minlength=len(feature_ids))
    return counts, hits


def per_sequence_sums(loss, hits, width):
    return np.stack([np.bincount(labels, weights=row[tokens], minlength=width)
                     for row, (tokens, labels) in zip(loss, hits)])


def cluster_interval(estimate, influence):
    # Each row describes one packed held-out sequence.
    seqs = len(influence)
    error = 1.96 * np.sqrt(np.square(influence).sum() * seqs / (seqs - 1))
    return [float(estimate - error), float(estimate + error)]


def normalized_sums(losses, counts):
    totals = counts.sum(axis=0)
    return np.divide(losses.sum(axis=0), totals,
                     out=np.zeros_like(totals, dtype=np.float64), where=totals > 0)


def center_by_target(values, targets, aligned, target_count):
    means = np.bincount(targets[aligned], weights=values[aligned], minlength=len(target_count))
    np.divide(means, target_count, out=means, where=target_count > 0)
    return values - means[targets]


def summarize_positions(mask, start, fixed, added):
    counts = mask.sum(axis=1)
    total = int(counts.sum())
    if not total:
        return None
    sums = [(nll * mask).sum(axis=1, dtype=np.float64) for nll in (start, fixed, added)]
    loss = [value.sum() / total for value in sums]
    diff = loss[1] - loss[2]
    influence = (sums[1] - sums[2] - diff * counts) / total
    result = dict(positions=total, sequences=int(np.count_nonzero(counts)),
                  fork_nll=loss[0], fixed_nll=loss[1], added_nll=loss[2],
                  gain=diff, gain_ci95=cluster_interval(diff, influence))
    return result, influence


def example_positions(feature_column, hits, residual):
    positions = [(r, int(t)) for r, (token, columns) in enumerate(hits) for t in token[columns == feature_column]]
    gains = np.array([residual[r, t] for r, t in positions])
    central = np.argsort(np.abs(gains - np.median(gains)), kind="stable")
    return [positions[index] for index in central]


def extract_examples(source, indices, ids, hits, losses, residual, values, totals, present_in):
    tokens, tokenizer = source
    start, fixed, added = losses
    examples = []
    for idx in indices:
        chosen_targets = set()
        snippets = []
        for seq, position in example_positions(idx, hits, residual):
            target = int(tokens[seq, position + 1])
            if target in chosen_targets:
                continue
            prefix = tokens[seq, max(0, position - 27):position + 1]
            breaks = np.flatnonzero(prefix == 50256)
            if len(breaks):
                prefix = prefix[breaks[-1] + 1:]
            if len(prefix) < 5:
                continue
            snippets.append(dict(
                heldout_sequence=seq, position=position, prefix=tokenizer.decode(prefix.tolist()),
                target=tokenizer.decode([target]), target_id=target, fork_nll=float(start[seq, position]),
                fixed_nll=float(fixed[seq, position]), added_nll=float(added[seq, position]),
                same_target_centered_gain=float(residual[seq, position]),
            ))
            chosen_targets.add(target)
            if len(snippets) == 2:
                break
        examples.append(dict(feature_id=int(ids[idx]), heldout_positions=int(totals[idx]),
                             heldout_sequences=int(present_in[idx]), fixed_nll=float(values[1][idx]),
                             added_nll=float(values[2][idx]), same_target_centered_gain=float(values[3][idx]),
                             excerpts=snippets))
    return examples


def by_feature(source, masks, losses, feature_ids, frequency, low_size, counts, hits, feature_table):
    targets = source[0][:, 1:]
    start, fixed, added = losses
    aligned = masks["aligned"]
    target_count = np.bincount(targets[aligned], minlength=50257)
    difference = fixed - added
    residual_gain = center_by_target(difference, targets, aligned, target_count)
    added_residual = center_by_target(added, targets, aligned, target_count)
    measurements = [per_sequence_sums(loss, hits, len(feature_ids))
                    for loss in (start, fixed, added, residual_gain, added_residual)]
    raw_gain_sums = measurements[1] - measurements[2]
    values = [normalized_sums(sums, counts) for sums in measurements]
    means = values[1] - values[2]
    totals = counts.sum(0)
    present_in = np.count_nonzero(counts, axis=0)
    support = (totals >= 32) & (present_in >= 8)
    half_support = [(counts[half::2].sum(0) >= 16) & (np.count_nonzero(counts[half::2], axis=0) >= 4)
                    for half in range(2)]
    half_gain = [normalized_sums(raw_gain_sums[half::2], counts[half::2]) for half in range(2)]
    half_adjusted, half_added_residual = [], []
    for half in range(2):
        positions = slice(half, None, 2)
        subset_targets, subset_aligned = targets[positions], aligned[positions]
        subset_counts = np.bincount(subset_targets[subset_aligned], minlength=50257)
        for data, output in ((difference, half_adjusted), (added, half_added_residual)):
            residual = center_by_target(data[positions], subset_targets, subset_aligned, subset_counts)
            output.append(normalized_sums(per_sequence_sums(residual, hits[positions], len(feature_ids)),
                                          counts[positions]))
    with feature_table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("feature_id", "frequency_bucket", "calibration_positions", "heldout_positions",
                         "heldout_sequences", "supported", "fork_nll", "fixed_nll", "added_nll", "gain",
                         "same_target_centered_gain", "same_target_fixed_nll", "same_target_added_nll",
                         "gain_even_sequences", "gain_odd_sequences", "centered_gain_even_sequences",
                         "centered_gain_odd_sequences", "centered_added_nll_even_sequences",
                         "centered_added_nll_odd_sequences"))
        for idx, feature in enumerate(feature_ids):
            writer.writerow((feature, "low" if idx < low_size else "high", frequency[feature],
                             int(totals[idx]), present_in[idx], bool(support[idx]),
                             *[round(series[idx], 7) if totals[idx] else "" for series in
                               (*values[:3], means, values[3], values[3] + values[4], values[4])],
                             *[round(gain[idx], 7) if eligible[idx] else ""
                               for gain, eligible in zip(half_gain, half_support)],
                             *[round(gain[idx], 7) if eligible[idx] else ""
                               for gain, eligible in zip(half_adjusted, half_support)],
                             *[round(nll[idx], 7) if eligible[idx] else ""
                               for nll, eligible in zip(half_added_residual, half_support)]))

    summary, raw_influences, adjusted_influences, examples = {}, {}, {}, {}
    for bucket, select in (("low", np.arange(len(feature_ids)) < low_size),
                           ("high", np.arange(len(feature_ids)) >= low_size)):
        indices = select & support
        n_features = int(indices.sum())
        assert n_features
        raw = means[indices]
        adjusted = values[3][indices]
        adjusted_quantiles = np.quantile(adjusted, [0.1, 0.5, 0.9])
        raw_influence = ((raw_gain_sums[:, indices] - counts[:, indices] * raw) / totals[indices]).mean(1)
        adjusted_influence = ((measurements[3][:, indices] - counts[:, indices] * adjusted)
                              / totals[indices]).mean(1)
        # The same held-out panel estimates the target-ID means. Include that
        # estimation in the influence of each sequence on the adjusted contrast.
        feature_weight = np.zeros_like(totals)
        feature_weight[indices] = 1 / (n_features * totals[indices])
        position_weight = np.stack([np.bincount(tokens, weights=feature_weight[labels], minlength=CONTEXT)
                                    for tokens, labels in hits])
        target_weight = np.bincount(targets[aligned], weights=position_weight[aligned], minlength=50257)
        np.divide(target_weight, target_count, out=target_weight, where=target_count > 0)
        adjusted_influence -= (target_weight[targets] * residual_gain * aligned).sum(1)
        raw_influences[bucket] = raw_influence
        adjusted_influences[bucket] = adjusted_influence
        group_means = [float(value[indices].mean()) for value in values[:3]]
        stable = indices & half_support[0] & half_support[1]
        well_observed = stable & (totals >= 128) & (present_in >= 24)
        illustrative = []
        for sign in (1, -1):
            predicted = well_observed & (sign * half_adjusted[0] > 0) & (sign * half_adjusted[1] > 0)
            candidates = np.flatnonzero(predicted)
            if len(candidates):
                illustrative.append(candidates[np.argmax(sign * values[3][candidates])])
        examples[bucket] = extract_examples(source, illustrative, feature_ids, hits, losses,
                                            residual_gain, values, totals, present_in)
        quantiles = np.quantile(raw, [0.1, 0.5, 0.9])
        summary[bucket] = dict(
            features=n_features, frozen_features=int(select.sum()), activation_events=int(totals[indices].sum()),
            median_positions_per_feature=float(np.median(totals[indices])),
            fork_nll=group_means[0], fixed_nll=group_means[1], added_nll=group_means[2],
            gain=float(raw.mean()), gain_ci95=cluster_interval(raw.mean(), raw_influence),
            same_target_centered_gain=float(adjusted.mean()),
            centered_gain_ci95=cluster_interval(adjusted.mean(), adjusted_influence),
            gain_p10=float(quantiles[0]), gain_median=float(quantiles[1]), gain_p90=float(quantiles[2]),
            centered_gain_quantiles=adjusted_quantiles.tolist(),
            centered_added_nll_quantiles=np.quantile(values[4][indices], [0.1, 0.5, 0.9]).tolist(),
            improving_in_both_halves=int((stable & (half_gain[0] > 0) & (half_gain[1] > 0)).sum()),
            improving_beyond_target_in_both_halves=int(
                (stable & (half_adjusted[0] > 0) & (half_adjusted[1] > 0)).sum()),
            supported_in_both_halves=int(stable.sum()),
        )
    diff = summary["low"]["gain"] - summary["high"]["gain"]
    diff_adjusted = summary["low"]["same_target_centered_gain"] - summary["high"]["same_target_centered_gain"]
    summary["low_minus_high"] = dict(
        gain=diff, gain_ci95=cluster_interval(diff, raw_influences["low"] - raw_influences["high"]),
        same_target_centered_gain=diff_adjusted,
        centered_gain_ci95=cluster_interval(
            diff_adjusted, adjusted_influences["low"] - adjusted_influences["high"]),
    )
    feature_table.with_name(feature_table.name.replace("feature_nll", "feature_examples")).with_suffix(".json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n")
    return summary


def matched_specificity(stats, hit, comparison):
    gain = stats[hit][0]["gain"] - stats[comparison][0]["gain"]
    return dict(gain=gain, ci95=cluster_interval(gain, stats[hit][1] - stats[comparison][1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    inputs = args.run / "input/bins"
    tokens = TokenSequences(str(inputs), "heldout", CONTEXT, limit=1024).get(range(1024)).numpy()
    tokenizer = Tokenizer.from_file(json.loads((inputs / "manifest.json").read_text())["tokenizer_path"])
    targets = tokens[:, 1:]
    with np.load(output / "teacher_frequency_annotations.npz", allow_pickle=False) as annotation:
        assert annotation["data_manifest_sha256"].item() == hashlib.sha256((inputs / "manifest.json").read_bytes()).hexdigest()
        ids = np.concatenate([annotation["low_ids"], annotation["high_ids"]])
        low_size = len(annotation["low_ids"])
        frequency = annotation["calibration_counts"]
        counts, hits = feature_occurrences(annotation["features"], ids)
        masks = {key: annotation[key] for key in ("aligned", "sae_low", "sae_high",
                                                    "low_hit_matched", "low_control_matched")}
    assert np.array_equal(np.bincount(targets[masks["low_hit_matched"]], minlength=50257),
                          np.bincount(targets[masks["low_control_matched"]], minlength=50257))
    token_groups = np.load(inputs / "target_groups.npy")[targets]
    masks.update(all=np.ones(targets.shape, dtype=bool), low_token=token_groups == 0)
    assert int(masks["low_token"].sum()) == 80176
    summary = {}
    windows = [(r, first, last, f"{r}-{r + 1}", "") for r, first, last, _, _ in FORKS]
    windows.append((3, 41000, 50000, "3-4_at_50000", "_at_50000"))
    for r, first, last, label, suffix in windows:
        losses = (load_loss(output, first, r), load_loss(output, last, r), load_loss(output, last, r + 1))
        if any(loss is None for loss in losses):
            continue
        groups = {key: summarize_positions(mask, *losses) for key, mask in masks.items()}
        table = output / f"feature_nll_r{r}_vs_r{r + 1}{suffix}.csv"
        features = by_feature((tokens, tokenizer), masks, losses, ids, frequency, low_size, counts, hits, table)
        summary[label] = dict(
            fork_step=first, paired_end_step=last,
            groups={key: value[0] for key, value in groups.items() if value is not None},
            matched_low_specificity=matched_specificity(groups, "low_hit_matched", "low_control_matched"),
            macro_features=features,
            feature_nll_csv=table.name,
        )
        print(json.dumps({"pair": label, "macro": features,
                          "matched_low_specificity": summary[label]["matched_low_specificity"]}), flush=True)
    temporary = output / "teacher_feature_pairwise_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(output / "teacher_feature_pairwise_summary.json")


if __name__ == "__main__":
    main()
