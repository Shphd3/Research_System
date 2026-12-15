"""Replay eight frozen SAE leaves and bootstrap paired document coverage."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
ROOT = EXPERIMENTS / "1126_sae_feature_clusters"
DATA = EXPERIMENTS / "1126_qwen_dclm_last_scaling"
SOURCE_ASSETS = ["analysis_qwen35_2b_l23_sae_feature_clusters_20261126",
                 "analysis_qwen35_2b_l23_overlap_alignment_20261127"]
POSITIONS, LEAVES = 64, 8


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_documents():
    corpus = np.load(DATA / "tokens.npy", mmap_mode="r")
    with np.load(DATA / "split.npz") as split, np.load(ROOT / "qwen_test.npz") as previous:
        earlier = np.r_[split["build"], previous["doc"]]

    def key(index):
        return hashlib.blake2b(corpus[index, :32].tobytes(), digest_size=16).digest()

    taken = {key(i) for i in earlier}
    with np.load(ROOT / "qwen_fresh.npz") as fresh:
        keep = []
        for i in fresh["doc"]:
            prefix = key(i)
            keep.append(prefix not in taken)
            taken.add(prefix)
        assert sum(keep) == 1009
        return fresh["doc"][keep], fresh["j"][keep].reshape(-1, 50), fresh["v"][keep].reshape(-1, 50)


def masses(labels, features, energy):
    leaf = labels[features]
    position = np.broadcast_to(np.arange(len(leaf))[:, None], leaf.shape)
    valid = leaf >= 0
    return np.bincount(position[valid] * LEAVES + leaf[valid], weights=energy[valid],
                       minlength=len(leaf) * LEAVES).reshape(-1, LEAVES)


def select(vote):
    order = np.argsort(-vote, axis=1, kind="stable")[:, :2]
    return np.where(np.take_along_axis(vote, order, axis=1) > 0, order, -1)


def coverage(target, selection, denominator, eligible, tokens_per_sequence=POSITIONS):
    recovered = (np.take_along_axis(target, np.clip(selection, 0, None), axis=1) * (selection >= 0)).sum(1)
    fraction = np.divide(recovered, denominator, out=np.zeros_like(denominator), where=eligible)
    by_doc = eligible.reshape(-1, tokens_per_sequence).sum(1)
    return fraction.reshape(-1, tokens_per_sequence).sum(1)[by_doc > 0] / by_doc[by_doc > 0]


def both_positive_sensitivity(target, policies, denominator, tokens_per_sequence, seed):
    initially_scoreable = denominator > 0
    positive_calls = [(p >= 0).sum(1) for p in policies]
    retained = initially_scoreable & (positive_calls[0] == 2) & (positive_calls[1] == 2)
    sequence_count = int(retained.reshape(-1, tokens_per_sequence).any(1).sum())
    rng = np.random.default_rng(seed)
    positions = np.flatnonzero(retained)
    offsets = [positions[positions % tokens_per_sequence == offset] for offset in range(tokens_per_sequence)]
    actual = [coverage(target, selected, denominator, retained, tokens_per_sequence) for selected in policies]
    shuffled = [np.zeros(sequence_count), np.zeros(sequence_count)]
    for _ in range(64):
        permutation = np.arange(len(retained))
        for same_offset in offsets:
            permutation[same_offset] = rng.permutation(same_offset)
        for index, selected in enumerate(policies):
            shuffled[index] += coverage(target, selected[permutation], denominator, retained, tokens_per_sequence) / 64
    draws = rng.integers(sequence_count, size=(6000, sequence_count))

    def bootstrap(values):
        ci = np.quantile(values[draws].mean(1), [.025, .975])
        return dict(mean=float(values.mean()), ci_low=float(ci[0]), ci_high=float(ci[1]))

    names = ("one_parent", "free")
    observed = actual[1] - actual[0]
    null_gap = shuffled[1] - shuffled[0]
    return dict(
        analysis="sensitivity after the overall readout; both strategies must select two positive-vote leaves at the same position",
        original_target_scoreable_positions=int(initially_scoreable.sum()),
        original_call_counts={name: np.bincount(count[initially_scoreable], minlength=3).tolist()
                              for name, count in zip(names, positive_calls)},
        original_call_fraction={name: (np.bincount(count[initially_scoreable], minlength=3) / initially_scoreable.sum()).tolist()
                                for name, count in zip(names, positive_calls)},
        retained_positions=int(retained.sum()), retained_sequences=sequence_count,
        one_parent=bootstrap(actual[0]), free=bootstrap(actual[1]), actual_gap=bootstrap(observed),
        matched_call_and_load_null_gap=bootstrap(null_gap), gap_above_null=bootstrap(observed - null_gap),
        shuffle="64 separate draws of whole route tuples at the same within-sequence offset on the common retained positions",
        bootstrap="6,000 paired draws of retained sequences",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    documents, indices, values = clean_documents()
    energy = values.astype(np.float64)**2
    feature_path = ROOT / "qwen_feature_stats.csv.gz"
    with gzip.open(feature_path, "rt") as stream:
        rows = list(csv.DictReader(stream))
    frequency = np.array([int(row["events"]) for row in rows])
    doc_presence = np.array([float(row["p_doc"]) for row in rows])
    supported = (doc_presence <= .2) & (frequency >= 50)
    cutoff = np.median(frequency[supported])
    tail = supported & (frequency <= cutoff)
    label_path = ROOT / "qwen_labels.npz"
    with np.load(label_path) as labels:
        tree = labels["tree_4_8"]
    extended_path = ROOT / "night_overlap/hier_target_ids.npy"
    extended = np.load(extended_path)
    is_tail = tail[indices]
    visible = masses(tree, indices, energy * ~is_tail)
    hidden = masses(extended, indices, energy * is_tail)
    denominator = (energy * is_tail).sum(1)
    eligible = denominator > 0
    assert eligible.sum() == 15_309
    parent_scores = visible.reshape(-1, 4, 2).sum(2)
    best_parent = parent_scores.argmax(1)
    free = select(visible)
    one_parent = select(np.where(np.arange(LEAVES)[None, :] // 2 == best_parent[:, None], visible, 0))
    scores = [coverage(hidden, selected, denominator, eligible) for selected in (one_parent, free)]
    np.testing.assert_allclose([score.mean() for score in scores], [.3601194619913138, .44685363394893474], atol=1e-10)
    rng = np.random.default_rng(112903)
    position = np.arange(len(eligible)).reshape(-1, POSITIONS)
    null_scores = [np.zeros_like(score) for score in scores]
    for _ in range(64):
        permutation = np.arange(len(eligible))
        for column in position.T:
            chosen = column[eligible[column]]
            permutation[chosen] = rng.permutation(chosen)
        for index, selected in enumerate((one_parent, free)):
            null_scores[index] += coverage(hidden, selected[permutation], denominator, eligible) / 64
    document_eligible = eligible.reshape(-1, POSITIONS).sum(1) > 0
    picked = rng.integers(document_eligible.sum(), size=(6000, document_eligible.sum()))

    def summary(sample):
        ci = np.quantile(sample[picked].mean(1), [.025, .975])
        return {"mean": sample.mean(), "ci_low": ci[0], "ci_high": ci[1]}

    score_diff = scores[1] - scores[0]
    null_diff = null_scores[1] - null_scores[0]
    both_selected = (free >= 0).all(1)
    crosses = both_selected & (free[:, 0] // 2 != free[:, 1] // 2)
    changed = (np.sort(free, axis=1) != np.sort(one_parent, axis=1)).any(1)
    two_visible_parents = ((parent_scores > 0).sum(1) >= 2)
    result = dict(source_assets=SOURCE_ASSETS, teacher="Qwen3.5-2B L23 resid_post Top-50 SAE",
                  documents_after_deduplication=len(documents), eligible_documents=int(document_eligible.sum()),
                  positions=len(eligible), eligible_positions=int(eligible.sum()), median_support_cutoff=cutoff,
                  one_parent=summary(scores[0]), free=summary(scores[1]), paired_free_minus_one_parent=summary(score_diff),
                  load_matched_null_one_parent=summary(null_scores[0]), load_matched_null_free=summary(null_scores[1]),
                  load_matched_null_difference=summary(null_diff), difference_above_load_null=summary(score_diff - null_diff),
                  cross_parent_top2_fraction=float(crosses[eligible].mean()),
                  changed_top2_set_fraction=float(changed[eligible].mean()),
                  two_visible_parents_fraction=float(two_visible_parents[eligible].mean()),
                  nonempty_leaf_ids=np.unique(tree[tree >= 0]).tolist(),
                  randomization="whole selected tuple within eligible positions at same prefix offset; 64 shuffles",
                  bootstrap="6000 paired document draws over documents with at least one tail-positive position",
                  source_sha256={str(path): fingerprint(path) for path in
                                 [feature_path, label_path, extended_path, ROOT / "qwen_fresh.npz", DATA / "split.npz"]})
    np.savez_compressed(args.out / "routing_paired_documents.npz", document_ids=documents[document_eligible],
                        one_parent=scores[0], free=scores[1], null_one_parent=null_scores[0], null_free=null_scores[1])
    (args.out / "frozen_routing.json").write_text(json.dumps(result, indent=2) + "\n")
    sensitivity = both_positive_sensitivity(hidden, (one_parent, free), denominator, POSITIONS, seed=112959)
    (args.out / "frozen_routing_both_positive.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(json.dumps(sensitivity, indent=2))


if __name__ == "__main__":
    main()
