from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

import data_story as ds
import util


def _parse_records(tokens: list[str]) -> tuple[int, list[str], list[str], list[int], list[int]]:
    """Parse opening and the 4 fixed-format records from a decoded token list."""
    assert tokens[0] == ds.BOS_TOKEN
    matched_open = None
    for op in ds.OPENINGS:
        if tuple(tokens[1 : 1 + len(op)]) == op:
            matched_open = op
            break
    assert matched_open is not None, f"unrecognized opening in {tokens[:8]}"

    rec_offset = 1 + len(matched_open)
    names: list[str] = []
    items: list[str] = []
    name_positions: list[int] = []
    item_positions: list[int] = []
    for r in range(4):
        base = rec_offset + 5 * r
        name, verb, det, item, dot = tokens[base : base + 5]
        assert name in ds._NAME_TO_IDX
        assert verb in ds.RECORD_VERBS
        assert det == "the"
        assert item in ds._ITEM_TO_IDX
        assert dot == "."
        names.append(name)
        items.append(item)
        name_positions.append(base)
        item_positions.append(base + 3)
        assert (base + 3) - base == 3
    assert len(set(names)) == 4
    assert len(set(items)) == 4
    return rec_offset + 20, names, items, name_positions, item_positions


def test_vocab_tables_and_disjointness() -> None:
    assert len(ds.NAMES) >= 64 and len(set(ds.NAMES)) == len(ds.NAMES)
    assert len(ds.ITEMS) >= 64 and len(set(ds.ITEMS)) == len(ds.ITEMS)
    assert len(ds.PROFESSIONS) == 16
    assert len(ds.OPENINGS) >= 2
    assert len(ds.RECORD_VERBS) >= 2
    assert len(ds.TASK0_TEMPLATES) >= 2
    assert len(ds.TASK1_TEMPLATES) >= 2
    assert len(ds.TASK2_TEMPLATES) >= 2

    profs = {p for p, _ in ds.PROFESSIONS}
    defaults = {item for _, item in ds.PROFESSIONS}
    assert len(profs) == 16 and len(defaults) == 16
    assert defaults.issubset(set(ds.ITEMS))
    assert set(ds.NAMES).isdisjoint(set(ds.ITEMS))
    assert set(ds.NAMES).isdisjoint(profs)
    assert set(ds.ITEMS).isdisjoint(profs)
    assert all(n[0].isupper() and n[1:].islower() for n in ds.NAMES)
    assert all(it.islower() for it in ds.ITEMS)

    vocab, vocab_map = ds.build_vocab()
    assert vocab[0] == "<pad>" and vocab[1] == "<bos>"
    assert len(vocab) == len(vocab_map)


def test_small_build_files_manifest_no_overwrite_and_counts(tmp_path: Path) -> None:
    out = tmp_path / "story_small"
    ds.build(out, n_train=1024, n_dev=64, n_eval=64)

    # Existing output directory must not be overwritten.
    with pytest.raises(FileExistsError):
        ds.build(out, n_train=64, n_dev=8, n_eval=8)

    expected_files = {
        "train.npy",
        "dev.npy",
        "eval.npy",
        "train_meta.npy",
        "dev_meta.npy",
        "eval_meta.npy",
        "vocab.json",
        "counts.npy",
        "groups.npy",
        "data_story.py",
        "util.py",
        "manifest.json",
    }
    assert expected_files.issubset({p.name for p in out.iterdir()})

    vocab: list[str] = json.loads((out / "vocab.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    train = np.load(out / "train.npy")
    dev = np.load(out / "dev.npy")
    eval_arr = np.load(out / "eval.npy")

    assert train.dtype == np.uint16 and dev.dtype == np.uint16 and eval_arr.dtype == np.uint16
    assert train.shape[0] == 1024 and dev.shape[0] == 64 and eval_arr.shape[0] == 64
    assert train.shape[1] == dev.shape[1] == eval_arr.shape[1]
    span = train.shape[1] - 1

    assert manifest["vocab"] == len(vocab)
    assert manifest["kind"] == "story"
    assert manifest["span"] == span
    assert manifest["train"] == 1024 and manifest["dev"] == 64 and manifest["eval"] == 64
    for rel, digest in manifest["files"].items():
        assert util.sha(out / rel) == digest

    # <bos>=1 at index 0; <pad>=0 only appears on the right.
    for arr in (train, dev, eval_arr):
        assert np.all(arr[:, 0] == ds.BOS_ID)
        for row in arr:
            zeros = np.flatnonzero(row == ds.PAD_ID)
            if zeros.size > 0:
                first_pad = int(zeros[0])
                assert np.all(row[first_pad:] == ds.PAD_ID)

    # Cross-split uniqueness.
    train_set = {r.tobytes() for r in train}
    dev_set = {r.tobytes() for r in dev}
    eval_set = {r.tobytes() for r in eval_arr}
    assert train_set.isdisjoint(dev_set)
    assert train_set.isdisjoint(eval_set)
    assert dev_set.isdisjoint(eval_set)

    # Verify counts.npy & groups.npy against independent formula; all real words seen in train.
    counts = np.load(out / "counts.npy")
    groups = np.load(out / "groups.npy")
    assert counts.shape == (len(vocab),) and groups.shape == (len(vocab),)
    assert counts[0] == 0 and counts[1] == 0
    assert np.all(counts[2:] > 0)

    targets = train[:, 1:]
    ref_counts = np.bincount(targets[targets != 0].astype(np.int64), minlength=len(vocab))
    assert np.array_equal(counts, ref_counts)

    order = sorted(range(len(vocab)), key=lambda i: (-int(ref_counts[i]), i))
    cum = np.cumsum([ref_counts[i] for i in order], dtype=np.float64) / float(ref_counts.sum())
    ref_sorted_groups = np.searchsorted([0.5, 0.8, 0.95, 0.99], cum, side="left")
    ref_groups = np.empty((len(vocab),), dtype=np.int64)
    for pos, tok_id in enumerate(order):
        ref_groups[tok_id] = ref_sorted_groups[pos]
    assert np.array_equal(groups, ref_groups)


def test_semantics_holdout_and_counterfactual_pairs(tmp_path: Path) -> None:
    out = tmp_path / "story_check"
    ds.build(out, n_train=1024, n_dev=60, n_eval=60)
    vocab: list[str] = json.loads((out / "vocab.json").read_text())
    prof_to_default = dict(ds.PROFESSIONS)

    for split_name in ("train", "dev", "eval"):
        arr = np.load(out / f"{split_name}.npy")
        meta = np.load(out / f"{split_name}_meta.npy")
        assert meta.dtype == np.int64 and meta.shape == (arr.shape[0], 4)
        assert set(meta[:, 0].tolist()) == {0, 1, 2}

        for i in range(arr.shape[0]):
            row = arr[i]
            task, ans_pos, q_row, p_row = [int(v) for v in meta[i]]
            assert task in (0, 1, 2)
            assert 0 <= q_row < 4 and 0 <= p_row < 4 and q_row != p_row

            toks = [vocab[int(t)] for t in row]
            qa_start, names, items, _, _ = _parse_records(toks)
            assert toks[ans_pos + 1] == "."
            assert all(t == ds.PAD_TOKEN for t in toks[ans_pos + 2 :])

            name_idxs = [ds._NAME_TO_IDX[n] for n in names]
            item_idxs = [ds._ITEM_TO_IDX[it] for it in items]
            if split_name == "train":
                # Zero holdout pairs in train.
                for r in range(4):
                    assert not ds.is_holdout(name_idxs[r], item_idxs[r])
            else:
                # 2x2 block {q_row, p_row} all holdout; other 2 rows non-holdout.
                for nr in (q_row, p_row):
                    for ir in (q_row, p_row):
                        assert ds.is_holdout(name_idxs[nr], item_idxs[ir])
                for r in range(4):
                    if r not in (q_row, p_row):
                        assert not ds.is_holdout(name_idxs[r], item_idxs[r])

            qa_tokens = toks[qa_start : ans_pos + 2]
            ans_tok = toks[ans_pos]
            if task == 0:
                matched_profs = [t for t in qa_tokens if t in prof_to_default]
                assert len(matched_profs) == 2 and matched_profs[0] == matched_profs[1]
                assert ans_tok == prof_to_default[matched_profs[0]]
                assert ans_tok not in items
            elif task == 1:
                assert names[q_row] in qa_tokens
                assert ans_tok == items[q_row]
            else:
                # Reverse lookup: query item matches owner at answer token.
                q_items_in_qa = [t for t in qa_tokens if t in ds._ITEM_TO_IDX]
                assert len(q_items_in_qa) == 1
                owner_row = items.index(q_items_in_qa[0])
                assert ans_tok == names[owner_row]

        # Counterfactual pair checks for dev and eval.
        if split_name in ("dev", "eval"):
            for pair in range(arr.shape[0] // 2):
                a, b = arr[2 * pair], arr[2 * pair + 1]
                ma, mb = meta[2 * pair], meta[2 * pair + 1]
                assert np.array_equal(ma, mb)
                task, ans_pos, q_row, p_row = [int(v) for v in ma]

                toks_a = [vocab[int(t)] for t in a]
                toks_b = [vocab[int(t)] for t in b]
                qa_start_a, names_a, items_a, _, item_pos_a = _parse_records(toks_a)
                qa_start_b, names_b, items_b, _, item_pos_b = _parse_records(toks_b)
                assert qa_start_a == qa_start_b
                assert names_a == names_b
                assert item_pos_a == item_pos_b

                # Prefix before answer differs at exactly 2 indices: the swapped item positions.
                prefix_diffs = np.flatnonzero(a[:ans_pos] != b[:ans_pos]).tolist()
                assert prefix_diffs == sorted([item_pos_a[q_row], item_pos_a[p_row]])
                assert a[item_pos_a[q_row]] == b[item_pos_a[p_row]]
                assert a[item_pos_a[p_row]] == b[item_pos_a[q_row]]
                # Query text is completely identical.
                assert np.array_equal(a[qa_start_a:ans_pos], b[qa_start_b:ans_pos])
                # Suffix after answer is identical.
                assert np.array_equal(a[ans_pos + 1 :], b[ans_pos + 1 :])

                if task == 0:
                    assert a[ans_pos] == b[ans_pos]
                elif task == 1:
                    assert toks_a[ans_pos] == items_a[q_row]
                    assert toks_b[ans_pos] == items_a[p_row]
                else:
                    assert toks_a[ans_pos] == names_a[q_row]
                    assert toks_b[ans_pos] == names_a[p_row]


def test_invalid_build_args(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ds.build(tmp_path / "odd_dev", n_train=16, n_dev=3, n_eval=2)
    with pytest.raises(ValueError):
        ds.build(tmp_path / "odd_eval", n_train=16, n_dev=2, n_eval=5)
    with pytest.raises(ValueError):
        ds.build(tmp_path / "zero_train", n_train=0, n_dev=2, n_eval=2)
