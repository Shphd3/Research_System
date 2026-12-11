"""Fixed natural and paired-prefix panels for the frozen diagnostics."""

import hashlib
import json
from pathlib import Path

import numpy as np


def unique_document_rows(data, ids, n):
    """Choose deterministic anchors whose documents are not shared across rows."""
    taken, used = [], set()
    for i, row in enumerate(data):
        sources = set(map(int, np.unique(ids[i]))) if ids is not None else {hashlib.sha256(row.tobytes()).hexdigest()}
        if sources.isdisjoint(used):
            used.update(sources)
            taken.append(i)
        if len(taken) == n:
            break
    return np.asarray(taken, dtype=np.int64)


def prefix_pairs(natural, document_ids, n_pairs, suffix=96):
    """Each pair has one original row and the same suffix after a different prefix."""
    row_ids = unique_document_rows(natural, document_ids, 2 * n_pairs)
    row_ids = row_ids[:len(row_ids) // 2 * 2]
    kept = len(row_ids) // 2
    length = natural.shape[1]
    if suffix < 2 or length - suffix < 16 or kept == 0:
        raise ValueError("Need independent validation rows and a valid suffix span")
    panel = np.asarray(natural[row_ids], dtype=np.int64).copy()
    panel[1::2, -suffix:] = panel[::2, -suffix:]
    if not np.all(panel[1::2, -suffix:] == panel[::2, -suffix:]):
        raise AssertionError("Pair suffix is not fixed")
    return panel, {
        "n_pairs": kept, "row_ids": row_ids.tolist(), "prefix_changes_before": length - suffix,
        "suffix_length": suffix, "anchor_position": length - 2,
        "label": "shared literal suffix after different natural prefixes",
        "document_ids_checked": bool(document_ids is not None),
    }


def load_encoder(data_dir):
    meta = json.loads((data_dir / "meta.json").read_text())
    remap_path = data_dir / "token_remap.npy"
    tokenizer_path = meta.get("tokenizer_path")
    if tokenizer_path is None or not remap_path.exists():
        return None, None
    tokenizer_path = Path(tokenizer_path)
    if not tokenizer_path.is_absolute():
        tokenizer_path = data_dir / tokenizer_path
    if not tokenizer_path.exists():
        # Replayed jobs can keep an exact local copy of the same tokenizer.
        tokenizer_path = data_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        return None, None
    expected = meta.get("tokenizer_sha256")
    actual = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if expected is not None and expected != actual:
        raise ValueError("Diagnostic tokenizer differs from the training-tokenizer checksum")
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tokenizer_path)), np.load(remap_path)


SUFFIXES = {
    "fit": ("\n\nThe archive entry was reviewed by Jordan.", "\n\nThe index card was signed by Taylor."),
    "test": ("\n\nThe record was checked again by Casey.", "\n\nThe reading note was kept by Morgan."),
}


def topic_panels(n8, data_dir, per_category=16, length=128, seed=12110):
    """Use labeled source windows, plus a same-suffix variant with an independent far prefix."""
    if n8 is None:
        return {}, {"status": "unavailable", "reason": "requires registered source-category topic data"}
    tokenizer, remap = load_encoder(data_dir)
    if tokenizer is None:
        return {}, {"status": "unavailable", "reason": "requires the mapped training tokenizer"}
    rng = np.random.default_rng(seed)
    found = {}
    source_manifest = json.loads((Path(n8) / "manifest.json").read_text())
    meta = {"status": "measured", "length": length, "label": "published source category",
            "document_isolation": source_manifest.get("source_group_boundary", "source group IDs"),
            "near_duplicate_screen": source_manifest.get("near_duplicate_screen"), "splits": {}}
    disjoint = set()
    disjoint_text = set()
    label_map = None
    for split in ("fit", "test"):
        by_category = {}
        with (Path(n8) / f"{split}.jsonl").open() as source:
            for line in source:
                record = json.loads(line)
                by_category.setdefault(record["category"], []).append(record)
        label_map = sorted(by_category) if label_map is None else label_map
        if set(label_map) != set(by_category):
            raise ValueError("Published categories do not match across partitions")
        rows, labels, source_ids, sample_ids = [], [], [], []
        for category in label_map:
            labels_seen = 0
            records = by_category[category]
            for i in rng.permutation(len(records)):
                record = records[i]
                source_group = record["source_group_id"]
                content_hash = hashlib.sha256(record["text"].encode()).hexdigest()
                if source_group in disjoint or content_hash in disjoint_text:
                    continue
                ids = tokenizer.encode(record["text"], add_special_tokens=True).ids[:length]
                if len(ids) < length:
                    continue
                rows.append(remap[np.asarray(ids, dtype=np.int64)])
                labels.append(label_map.index(category))
                source_ids.append(source_group)
                sample_ids.append(record["sample_id"])
                disjoint.add(source_group)
                disjoint_text.add(content_hash)
                labels_seen += 1
                if labels_seen == per_category:
                    break
        if len(set(labels)) < 2:
            return {}, {"status":"unavailable","reason":f"insufficient source-category coverage in {split}"}
        rows = np.stack(rows)
        labels = np.asarray(labels, dtype=np.int64)
        # Assign identical suffix to a pair of distinct source categories. Each
        # source record is used once. Split-specific suffixes name disjoint people.
        split_rows = {"natural": [], "matched": [], "natural_label": [], "matched_label": [], "matched_ids": []}
        shuffled = rng.permutation(len(rows))
        split_rows["natural"] = rows[shuffled]
        split_rows["natural_label"] = labels[shuffled]
        categories = {int(category): shuffled[labels[shuffled] == category].tolist()
                      for category in np.unique(labels)}
        suffixes = [remap[tokenizer.encode(t, add_special_tokens=False).ids] for t in SUFFIXES[split]]
        pair_no = 0
        while sum(len(group) > 0 for group in categories.values()) >= 2:
            first, second = sorted(categories, key=lambda k: -len(categories[k]))[:2]
            pair = (categories[first].pop(), categories[second].pop())
            tail = suffixes[pair_no % len(suffixes)]
            if len(tail) < 4 or len(tail) >= length // 2:
                raise ValueError("Invalid fixed local suffix in category panel")
            for i in pair:
                split_rows["matched"].append(np.concatenate((rows[i, :-len(tail)], tail)))
                split_rows["matched_label"].append(labels[i])
                split_rows["matched_ids"].append(sample_ids[i])
            pair_no += 1
        found[split] = {k: np.asarray(v) for k, v in split_rows.items()}
        meta["splits"][split] = {
            "natural_records": int(len(rows)), "paired_records": 2 * pair_no,
            "source_groups": source_ids, "sample_ids": sample_ids, "matched_ids": split_rows["matched_ids"],
            "natural_unk_fraction": float((rows == 0).mean()),
            "label_counts": np.bincount(labels, minlength=len(label_map)).tolist(),
            "suffixes": list(SUFFIXES[split]),
        }
    meta["categories"] = label_map
    return found, meta
