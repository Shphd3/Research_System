"""Score saved Loop predictions on previously frozen teacher SAE clusters."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from experiment1 import TokenSequences
from plot_kv_loop_review import INK, MUTED, header, style, table
from plot_run import write_figure
from replay_pairwise_checkpoints import CONTEXT, FORKS
from score_feature_frequency_bands import confidence
from score_pairwise_features import center_by_target, load_loss
from teacher_sae_loop_eval import VOCAB, match_targets


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 21), b""):
            digest.update(block)
    return digest.hexdigest()


def rank_table(path, layer, definition, size):
    with path.open() as f:
        records = list(csv.DictReader(f))
    if layer == "qwen3_l27":
        selected = [r for r in records if r["model"] == "qwen3" and r["method"] == "token_ppmi"
                    and r["label_fit_round"] == path.parent.name]
        ordered = [(int(r["build_rank"]), int(r["group"]), float(r["build_rate"])) for r in selected]
    else:
        old_definition = "or" if definition == "any" else definition
        selected = [r for r in records if int(r["groups"]) == size and r["definition"] == old_definition]
        ordered = [(int(r["rank"]), int(r["group_id"]), int(r["build_hits"]) / (16384 * 64)) for r in selected]
    ordered.sort()
    assert [x[0] for x in ordered] == list(range(1, size + 1))
    return ordered


def pack_qwen3(features, labels, rare_ids):
    # Map sentinel -1 to bitmask zero. Unassigned and shared dictionary entries are also zero.
    bit_lookup = np.zeros(len(labels) + 1, dtype=np.uint32)
    grouped = labels >= 0
    bit_lookup[:-1][grouped] = np.uint32(1) << labels[grouped].astype(np.uint32)
    rare_lookup = np.zeros_like(bit_lookup)
    rare_lookup[rare_ids] = bit_lookup[rare_ids]
    masks = np.empty(features.shape[:2], dtype=np.uint32)
    rare_masks = np.empty_like(masks)
    for i, ids in enumerate(features):
        masks[i] = np.bitwise_or.reduce(bit_lookup[ids], axis=-1)
        rare_masks[i] = np.bitwise_or.reduce(rare_lookup[ids], axis=-1)
    return masks, rare_masks


def estimate_groups(layer, size, definition, ranked_groups, masks, rare_masks, aligned, targets, windows):
    sequence_count = len(targets)
    counts_by_target = np.bincount(targets[aligned], minlength=VOCAB)
    centered = [center_by_target(diff, targets, aligned, counts_by_target) for _, _, _, _, _, _, diff in windows]
    for_values = [(r, start, end, fork, fixed, added, diff, adjusted)
                  for (r, start, end, fork, fixed, added, diff), adjusted in zip(windows, centered)]
    target_by_sequence = [(t[a], a) for t, a in zip(targets, aligned)]
    cutoff = NormalDist().inv_cdf(1 - .05 / (2 * len(FORKS) * size))
    rows, matched, summary = [], [], []
    adjusted_influences, raw_influences = [], []
    for rank, group, build_rate in ranked_groups:
        bit = np.uint32(1) << np.uint32(group)
        hit = (masks & bit) != 0
        assert not np.any(hit & ~aligned)
        hit_count = hit.sum(axis=1)
        support = int(hit_count.sum())
        assert support and np.count_nonzero(hit_count) > 1
        row, col = np.nonzero(hit)
        group_counts = np.bincount(targets[row, col], minlength=VOCAB)
        target_weights = np.divide(group_counts, counts_by_target * float(support),
                                   out=np.zeros(VOCAB), where=counts_by_target > 0)
        group_meta = dict(layer=layer, groups=size, definition=definition, rank=rank, group=group,
                          build_hit_rate=build_rate, eval_hit_rate=support / int(counts_by_target.sum()),
                          tokens=support, sequences=int(np.count_nonzero(hit_count)))
        if rare_masks is not None:
            rare = (rare_masks & bit) != 0
            assert not np.any(rare & ~hit)
            rare_ids, ordinary_ids = match_targets(targets, rare, hit & ~rare)
            assert np.array_equal(targets.flat[rare_ids], targets.flat[ordinary_ids])
            rr, rc = np.unravel_index(rare_ids, hit.shape)
            nr, nc = np.unravel_index(ordinary_ids, hit.shape)
            matched_counts_a = np.bincount(rr, minlength=sequence_count)
            matched_counts_b = np.bincount(nr, minlength=sequence_count)
            group_meta["rare_within_tokens"] = int(rare.sum())
            group_meta["rare_within_rate"] = float(rare.sum() / support)
        raw_columns, adjusted_columns = [], []
        for r, start, end, fork, fixed, added, diff, adjusted in for_values:
            nll = [float(z[row, col].mean(dtype=np.float64)) for z in (fork, fixed, added)]
            raw_total = np.bincount(row, weights=diff[row, col], minlength=sequence_count)
            adj_total = np.bincount(row, weights=adjusted[row, col], minlength=sequence_count)
            raw, adj = raw_total.sum() / support, adj_total.sum() / support
            assert np.isclose(raw, nll[1] - nll[2], atol=2e-8)
            raw_if = (raw_total - raw * hit_count) / support
            adj_if = (adj_total - adj * hit_count) / support
            # Recompute the effect of estimating the shared target means in the same sample.
            adj_if -= [np.dot(target_weights[t], z[a]) for (t, a), z in zip(target_by_sequence, adjusted)]
            raw_columns.append(raw_if)
            adjusted_columns.append(adj_if)
            stage = dict(fixed_loops=r, added_loops=r + 1, start_step=start, end_step=end)
            raw_se, adj_se = confidence(raw_if), confidence(adj_if)
            rows.append(dict(**group_meta, **stage, fork_nll=nll[0], fixed_nll=nll[1], added_nll=nll[2],
                             gain=raw, gain_low=raw-cutoff*raw_se, gain_high=raw+cutoff*raw_se,
                             adjusted_gain=adj, adjusted_low=adj-cutoff*adj_se, adjusted_high=adj+cutoff*adj_se))
            if rare_masks is not None and len(rr):
                a = np.bincount(rr, weights=diff[rr, rc], minlength=sequence_count)
                b = np.bincount(nr, weights=diff[nr, nc], minlength=sequence_count)
                rare_gain, ordinary_gain = a.sum() / len(rr), b.sum() / len(nr)
                gap = rare_gain - ordinary_gain
                influence = (a-b-rare_gain*matched_counts_a+ordinary_gain*matched_counts_b) / len(rr)
                se = confidence(influence)
                matched.append(dict(**group_meta, **stage, matched_tokens_per_group=len(rr),
                                    rare_member_gain=rare_gain, ordinary_member_gain=ordinary_gain,
                                    difference=gap, difference_low=gap-cutoff*se, difference_high=gap+cutoff*se))
        raw_influences.append(np.stack(raw_columns))
        adjusted_influences.append(np.stack(adjusted_columns))
    quartile = size // 4
    for i, (r, start, end, *_) in enumerate(windows):
        stage_rows = [row for row in rows if row["fixed_loops"] == r]
        for key, influences in (("gain", raw_influences), ("adjusted_gain", adjusted_influences)):
            top = np.mean([row[key] for row in stage_rows[:quartile]])
            bottom = np.mean([row[key] for row in stage_rows[-quartile:]])
            influence = np.mean(influences[-quartile:], axis=0)[i] - np.mean(influences[:quartile], axis=0)[i]
            width = 1.96 * confidence(influence)
            summary.append(dict(layer=layer, groups=size, definition=definition, metric=key, fixed_loops=r,
                                start_step=start, end_step=end, high_quartile_mean=float(top),
                                low_quartile_mean=float(bottom), low_minus_high=float(bottom-top),
                                ci95_low=float(bottom-top-width), ci95_high=float(bottom-top+width)))
    return rows, matched, summary


def plot(rows, output):
    first = rows[0]
    size = first["groups"]
    label = "Qwen3-0.6B L27" if first["layer"] == "qwen3_l27" else "Qwen3.5-2B L14"
    definition = "any cluster member fires" if first["definition"] == "any" else "≥10% of assigned non-Common SAE energy"
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharex=True)
    fig.subplots_adjust(top=.80, bottom=.155, left=.085, right=.983, hspace=.41, wspace=.31)
    header(fig, f"Loop gains across {size} frozen clusters  ·  {label}",
           f"Ranked by discovery hit rate, high → low   •   Cluster hit: {definition}")
    for col, (r, start, end, *_) in enumerate(FORKS):
        group = [row for row in rows if row["fixed_loops"] == r]
        ranks = [row["rank"] for row in group]
        for index, (key, low, high, ylabel, color) in enumerate((
                ("gain", "gain_low", "gain_high", "Raw NLL gain", "#216886"),
                ("adjusted_gain", "adjusted_low", "adjusted_high", "Gain after target-ID centering", "#995032"))):
            ax = axes[index, col]
            style(ax)
            ax.axhline(0, lw=.8, ls="--", c="#9babb7")
            values = np.array([row[key] for row in group])
            half = np.array([row[high] for row in group]) - values
            ax.errorbar(ranks, values, yerr=half, c=color, marker="o", ms=3, lw=1.15, capsize=1.6)
            if index == 0:
                ax.set_title(f"R={r} vs R={r+1}  ·  {start//1000}k–{end//1000}k", loc="left",
                             weight="bold", color=INK, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{ylabel}\n(nats/token)")
            if index == 1:
                ticks = ranks if size == 8 else [1, 4, 8, 12, 16, 20, 24, 28, 32]
                ax.set_xticks(ticks, [f"{rank}\nC{group[rank - 1]['group']}" if size == 8 else str(rank)
                                     for rank in ticks])
                ax.set_xlabel("Cluster frequency rank")
    fig.text(.018, .027, "Each cluster is averaged over its hit positions. Bars show 95% simultaneous intervals "
                         "within each row. Stages use separate scales.", fontsize=9, color=MUTED)
    write_figure(fig, output, f"{first['layer']}_{size}clusters_{first['definition']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("qwen3", type=Path)
    parser.add_argument("qwen35_frequency_csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", choices=("qwen3_l27", "qwen35_l14"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    replay = args.run / "artifacts/pairwise_review_20261207"
    layer = args.layer
    data = args.run / "input/bins"
    manifest_hash = fingerprint(data / "manifest.json")
    filename = (replay / "teacher_frequency_annotations.npz" if layer == "qwen3_l27"
                else args.output / "qwen35_l14_cluster_hits.npz")
    receipt = json.loads(((replay / "teacher_frequency_annotation_receipt.json") if layer == "qwen3_l27"
                          else (args.output / "qwen35_l14_annotation_receipt.json")).read_text())
    window_rows, matched_rows, summaries, source_hashes, checkpoint_hashes = [], [], [], {}, {}
    windows = []
    with np.load(filename, allow_pickle=False) as annotation:
        aligned = annotation["aligned"]
        assert annotation["data_manifest_sha256"].item() == manifest_hash
        heldout = TokenSequences(str(data), "heldout", CONTEXT, limit=len(aligned))
        targets = heldout.get(range(len(heldout))).numpy()[:, 1:]
        assert targets.shape == aligned.shape
        for r, start, end, *_ in FORKS:
            values = []
            for step, depth in ((start, r), (end, r), (end, r + 1)):
                loss = load_loss(replay, step, depth, depth)
                key = f"{step}_r{depth}_eval{depth}"
                checkpoint_receipt = json.loads((replay / "replay" / key / "receipt.json").read_text())
                np.testing.assert_allclose(loss.mean(dtype=np.float64), checkpoint_receipt["replay_nll"], atol=1e-7)
                checkpoint_hashes[key] = checkpoint_receipt["checkpoint_sha256"]
                values.append(loss[:len(aligned)])
            fork, fixed, added = values
            windows.append((r, start, end, fork, fixed, added, fixed.astype(np.float64)-added))
        if layer == "qwen3_l27":
            metadata = receipt["teacher_metadata"]
            source = (args.qwen3 / "extraction_weights_sha256.txt").read_text()
            assert all(metadata[k] in source for k in ("sae_sha256", "teacher_weights_sha256"))
            features, rare_ids = annotation["features"], annotation["low_ids"]
        for size in (8, 32):
            rare_masks = None
            if layer == "qwen3_l27":
                split = "scale_8192" if size == 8 else "scale_8192_k32"
                labels_path = args.qwen3 / "routing" / split / "qwen3_labels.npz"
                frequencies = args.qwen3 / "frequency" / split / "rank_frequency.csv"
                with np.load(labels_path, allow_pickle=False) as group:
                    labels = group["token_ppmi"]
                    assert (labels[group["shared"]] < 0).all() and len(labels) == metadata["sae_width"]
                source_hashes[f"labels_{size}"] = fingerprint(labels_path)
                masks, rare_masks = pack_qwen3(features, labels, rare_ids)
                definitions = {"any": masks}
            else:
                frequencies = args.qwen35_frequency_csv
                definitions = {key: annotation[f"{key}_{size}"] for key in ("energy10", "any")}
            source_hashes[f"frequencies_{size}"] = fingerprint(frequencies)
            for definition, masks in definitions.items():
                ordered = rank_table(frequencies, layer, definition, size)
                rows, matched, summary = estimate_groups(layer, size, definition, ordered, masks, rare_masks,
                                                         aligned, targets, windows)
                window_rows.extend(rows)
                matched_rows.extend(matched)
                summaries.extend(summary)
                if layer == "qwen3_l27" or definition == "energy10":
                    plot(rows, args.output)
                print(f"{layer} {size} clusters, {definition}: scored {len(rows)} cluster-window estimates", flush=True)
    table(args.output / f"{layer}_losses.csv", window_rows)
    table(args.output / f"{layer}_rare_members.csv", matched_rows)
    table(args.output / f"{layer}_quartiles.csv", summaries)
    (args.output / f"{layer}_receipt.json").write_text(json.dumps(
        dict(aligned_positions=int(aligned.sum()), heldout_sequences=len(aligned), data_manifest_sha256=manifest_hash,
             source_hashes=source_hashes, checkpoint_hashes=checkpoint_hashes), indent=2) + "\n")


if __name__ == "__main__":
    main()
