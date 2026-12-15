"""Measure hidden E16 tail energy under single-parent and free selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_capacity_e16 import DATA, DICTIONARY, SEQ, TREE, data, digest, leaf_masses
from conditional_capacity_frozen_routing import both_positive_sensitivity, select


def score(target, choices, total, valid, counts):
    amount = (np.take_along_axis(target, choices.clip(0), axis=1) * (choices >= 0)).sum(1)
    fraction = np.divide(amount, total, out=np.zeros_like(total), where=valid)
    return fraction.reshape(-1, SEQ).sum(1)[counts > 0] / counts[counts > 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    assert digest(TREE / "e16_tree.pt") == manifest["sha256"]
    assert digest(DATA / "EVAL_tokens.npy") == manifest["eval_tokens_sha256"]
    leaf = torch.load(TREE / "e16_tree.pt", map_location="cpu", weights_only=True)["leaf"].numpy()
    support = np.zeros(DICTIONARY, dtype=np.int64)
    for index in range(8):
        indices, values = data("DEV", index)
        support += np.bincount(indices[values > 0], minlength=DICTIONARY)
    cutoff = np.median(support[support >= 20])
    tail = (support >= 20) & (support <= cutoff)
    visible_features = support > cutoff
    targets, votes, totals = [], [], []
    for index in range(8):
        indices, values = data("EVAL", index)
        energy = values.astype(np.float64)**2
        hidden = tail[indices]
        targets.append(leaf_masses(leaf, indices, energy * hidden))
        votes.append(leaf_masses(leaf, indices, energy * visible_features[indices]))
        totals.append((energy * hidden).sum(1))
    hidden, visible, denominator = np.concatenate(targets), np.concatenate(votes), np.concatenate(totals)
    eligible = denominator > 0
    counts = eligible.reshape(-1, SEQ).sum(1)
    parent = visible.reshape(-1, 4, 4).sum(2).argmax(1)
    picked = [select(np.where(np.arange(16)[None, :] // 4 == parent[:, None], visible, 0)), select(visible)]
    actual = [score(hidden, choices, denominator, eligible, counts) for choices in picked]
    rng = np.random.default_rng(112953)
    null = [np.zeros_like(item) for item in actual]
    position = np.arange(len(eligible)).reshape(-1, SEQ)
    by_offset = [column[eligible[column]] for column in position.T]
    for _ in range(48):
        shuffled = np.arange(len(eligible))
        for matching in by_offset:
            shuffled[matching] = rng.permutation(matching)
        for k, chosen in enumerate(picked):
            null[k] += score(hidden, chosen[shuffled], denominator, eligible, counts) / 48
    n = int((counts > 0).sum())
    pairs = rng.integers(n, size=(6000, n))

    def measure(values):
        lo, hi = np.quantile(values[pairs].mean(1), [.025, .975])
        return dict(mean=float(values.mean()), ci_low=float(lo), ci_high=float(hi))

    changed = (np.sort(picked[0], axis=1) != np.sort(picked[1], axis=1)).any(1)
    cross = (picked[1] >= 0).all(1) & (picked[1][:, 0] // 4 != picked[1][:, 1] // 4)
    result = dict(teacher=manifest["teacher"], cohort="E16 frozen EVAL shards 00–07, 256 sequences on native current token positions",
                  source_asset="analysis_hd4_e16_tree_20261113", routing="16 frozen leaves, four groups of four leaves, select ≤2 positive votes",
                  visible="squared positive activations with DEV frequency above tail cutoff",
                  lowfreq_definition=dict(dev_shards="00–07", minimum=20, cutoff=float(cutoff), features=int(tail.sum())),
                  heldout_sequences=int(len(counts)), eligible_sequences=n, eligible_positions=int(eligible.sum()),
                  one_parent=measure(actual[0]), free=measure(actual[1]), actual_gap=measure(actual[1] - actual[0]),
                  one_parent_null=measure(null[0]), free_null=measure(null[1]), matched_null_gap=measure(null[1] - null[0]),
                  gap_above_matched_null=measure((actual[1] - actual[0]) - (null[1] - null[0])),
                  free_cross_parent_fraction=float(cross[eligible].mean()), changed_fraction=float(changed[eligible].mean()),
                  randomization="48 shuffles of whole selection tuples across eligible sequences at each token offset and within each strategy",
                  bootstrap="6,000 paired sequence resamples with at least one hidden-tail-positive position")
    (args.out / "e16_frozen_routing.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.out / "e16_routing_paired_sequences.npz", ids=np.flatnonzero(counts),
                        restricted=actual[0], free=actual[1], restricted_null=null[0], free_null=null[1])
    sensitivity = both_positive_sensitivity(hidden, picked, denominator, SEQ, seed=112954)
    (args.out / "e16_frozen_routing_both_positive.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(json.dumps(sensitivity, indent=2))


if __name__ == "__main__":
    main()
