"""Extend the frozen teacher labels with per-position SAE IDs and a high-frequency bucket."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from teacher_sae_loop_eval import CONTEXT, TEACHER, Teacher, align, byte_vocabulary, match_targets, write_arrays
from experiment1 import TokenSequences


def masks_for_frequency(features, aligned, low, high, old_mask, targets):
    selected = np.zeros((2, 30000), dtype=bool)
    selected[0, low] = True
    selected[1, high] = True
    groups = {"aligned": aligned, "sae_low": (old_mask & 1) > 0,
              "low_hit_matched": (old_mask & 2) > 0, "low_control_matched": (old_mask & 4) > 0}
    old_hits = ((features >= 0) & selected[0, np.maximum(features, 0)]).any(axis=-1)
    if not np.array_equal(old_hits, groups["sae_low"]):
        raise RuntimeError(f"Low-frequency label replay differs at {np.count_nonzero(old_hits != groups['sae_low'])} positions")
    high_hits = ((features >= 0) & selected[1, np.maximum(features, 0)]).any(axis=-1)
    groups["sae_high"] = high_hits
    groups["low_only"] = old_hits & ~high_hits
    groups["high_only"] = high_hits & ~old_hits
    groups["both"] = old_hits & high_hits
    for key, first, second in (
        ("high", high_hits, aligned & ~high_hits),
        ("exclusive", groups["low_only"], groups["high_only"]),
    ):
        hit, control = match_targets(targets, first, second)
        labels = ("high_hit_matched", "high_control_matched") if key == "high" else (
            "low_only_matched", "high_only_matched")
        for label, positions in zip(labels, (hit, control)):
            mask = np.zeros_like(aligned)
            mask.flat[positions] = True
            groups[label] = mask
        assert np.array_equal(np.bincount(targets.flat[hit], minlength=50257),
                              np.bincount(targets.flat[control], minlength=50257))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.run / "input/bins"
    manifest_bytes = (data / "manifest.json").read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    old = args.run / "teacher_sae/heldout_labels.npz"
    with np.load(old, allow_pickle=False) as private:
        assert private["data_manifest_sha256"].item() == digest
        counts = private["calibration_counts"]
        support = private["calibration_sequences_per_feature"]
        old_mask = private["masks"]
        low = private["rare_feature_ids"]
    eligible = np.flatnonzero((counts >= 32) & (support >= 8))
    eligible = eligible[np.lexsort((eligible, counts[eligible]))]
    assert np.array_equal(low, eligible[:len(eligible) // 5])
    high = eligible[-len(low):]

    corpus = TokenSequences(str(data), "heldout", CONTEXT, limit=1024)
    tokens = corpus.get(range(len(corpus))).numpy()
    student = Tokenizer.from_file(manifest["tokenizer_path"])
    qwen = Tokenizer.from_file(str(TEACHER / "tokenizer.json"))
    fragments, aligned, excluded = align(tokens, qwen, byte_vocabulary(student), byte_vocabulary(qwen))
    features = np.full((*aligned.shape, 32), -1, dtype=np.int16)
    teacher = Teacher()
    for chunk, codes in teacher.features(fragments, "Teacher feature replay"):
        features[chunk.sequence, chunk.student_positions] = codes.astype(np.int16, copy=False)
    masks = masks_for_frequency(features, aligned, low, high, old_mask, tokens[:, 1:])
    args.output.mkdir(exist_ok=True, parents=True)
    write_arrays(args.output / "teacher_frequency_annotations.npz", features=features, low_ids=low, high_ids=high,
                 calibration_counts=counts, data_manifest_sha256=digest, **masks)
    summary = dict(
        data_manifest_sha256=digest, previous_label_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
        teacher_metadata=json.loads((old.parent / "labels.json").read_text()),
        calibration_low_count_range=[int(counts[low].min()), int(counts[low].max())],
        calibration_high_count_range=[int(counts[high].min()), int(counts[high].max())],
        low_features=len(low), high_features=len(high), excluded=excluded,
        positions={name: int(mask.sum()) for name, mask in masks.items()},
    )
    (args.output / "teacher_frequency_annotation_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
