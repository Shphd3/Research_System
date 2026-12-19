from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

import data_depot as dd
import util


def test_full_world_build_rules_pairs_holdout_and_counts(tmp_path: Path) -> None:
    out = tmp_path / "corpus_depot1"
    dd.build(out, world=1)

    # Must not overwrite an existing output directory.
    with pytest.raises(FileExistsError):
        dd.build(out, world=1)

    required = {
        "train.npy",
        "dev.npy",
        "eval.npy",
        "train_meta.npy",
        "dev_meta.npy",
        "eval_meta.npy",
        "vocab.json",
        "counts.npy",
        "groups.npy",
        "truth.json",
        "data_depot.py",
        "data_story.py",
        "util.py",
        "manifest.json",
    }
    assert required.issubset({p.name for p in out.iterdir()})

    vocab: list[str] = json.loads((out / "vocab.json").read_text())
    vocab_map = {tok: idx for idx, tok in enumerate(vocab)}
    truth = json.loads((out / "truth.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())

    train = np.load(out / "train.npy")
    dev = np.load(out / "dev.npy")
    eval_arr = np.load(out / "eval.npy")
    train_meta = np.load(out / "train_meta.npy")
    dev_meta = np.load(out / "dev_meta.npy")
    eval_meta = np.load(out / "eval_meta.npy")

    assert train.dtype == np.uint16 and dev.dtype == np.uint16 and eval_arr.dtype == np.uint16
    assert train.shape[0] == 65536 and dev.shape[0] == 7680 and eval_arr.shape[0] == 7680
    assert train.shape[1] == dev.shape[1] == eval_arr.shape[1]
    assert train_meta.shape == (65536, 7) and train_meta.dtype == np.int64
    assert dev_meta.shape == (7680, 7) and dev_meta.dtype == np.int64
    assert eval_meta.shape == (7680, 7) and eval_meta.dtype == np.int64

    span = train.shape[1] - 1
    assert manifest["vocab"] == len(vocab)
    assert manifest["kind"] == "depot"
    assert manifest["span"] == span
    assert manifest["train"] == 65536 and manifest["dev"] == 7680 and manifest["eval"] == 7680
    assert manifest["world"] == 1
    for rel, digest in manifest["files"].items():
        assert util.sha(out / rel) == digest

    # 1. Depot names, items, colors, and group color permutations.
    depots: list[str] = truth["depots"]
    items: list[str] = truth["items"]
    colors: list[str] = truth["colors"]
    assert len(depots) == 168 and len(set(depots)) == 168
    assert all(d.isalpha() and d[0].isupper() and d[1:].islower() for d in depots)
    assert len(items) == 64 and len(set(items)) == 64
    assert len(colors) == 8 and len(set(colors)) == 8
    assert set(depots).isdisjoint(set(items))
    assert set(depots).isdisjoint(set(colors))
    assert set(items).isdisjoint(set(colors))

    item_def = np.array(truth["item_default_color"], dtype=np.int64)
    assert item_def.shape == (64,)
    assert np.array_equal(np.bincount(item_def, minlength=8), np.full(8, 8))

    color_map = np.array(truth["group_color_map"], dtype=np.int64)
    assert color_map.shape == (5, 8)
    assert np.array_equal(color_map[0], np.arange(8))
    for g in range(5):
        assert set(color_map[g].tolist()) == set(range(8))
    for c in range(8):
        assert len(set(color_map[:, c].tolist())) == 5  # all 5 group outcomes distinct

    hard_dev = np.array(truth["hard_dev_items"], dtype=np.int64)
    hard_eval = np.array(truth["hard_eval_items"], dtype=np.int64)
    hard_all = set(truth["hard_items"])
    reg_all = set(truth["regular_items"])
    assert len(hard_dev) == 8 and len(hard_eval) == 8
    assert set(hard_dev.tolist()).isdisjoint(set(hard_eval.tolist()))
    assert set(hard_dev.tolist()) | set(hard_eval.tolist()) == hard_all
    assert len(hard_all) == 16 and len(reg_all) == 48 and hard_all.isdisjoint(reg_all)
    assert np.array_equal(np.bincount(item_def[hard_dev], minlength=8), np.ones(8, dtype=np.int64))
    assert np.array_equal(np.bincount(item_def[hard_eval], minlength=8), np.ones(8, dtype=np.int64))

    color_vids = np.array(truth["color_vocab_ids"], dtype=np.int64)
    color_vid_set = set(color_vids.tolist())
    dot_vid = vocab_map["."]
    depot_groups = np.array(truth["depot_groups"], dtype=np.int64)

    # 2. Check <bos>, right-only <pad>, answer position, non-copyable color, and exact label rule.
    for arr, meta in ((train, train_meta), (dev, dev_meta), (eval_arr, eval_meta)):
        assert np.all(arr[:, 0] == dd.BOS_ID)
        ans_pos = meta[:, 1]
        rows = np.arange(arr.shape[0], dtype=np.int64)
        # Color token is at ans_pos, followed by ".", and only <pad>=0 after that.
        expected_c = color_map[meta[:, 4], item_def[meta[:, 3]]]
        assert np.array_equal(arr[rows, ans_pos], color_vids[expected_c])
        assert np.array_equal(meta[:, 5], color_vids[item_def[meta[:, 3]]])
        assert np.all(arr[rows, ans_pos + 1] == dot_vid)

        # Color never appears before ans_pos (cannot be copied from prefix).
        for col_idx in range(arr.shape[1]):
            before_mask = col_idx < ans_pos
            if before_mask.any():
                vals = arr[before_mask, col_idx]
                assert not np.isin(vals, color_vids).any()
            after_mask = col_idx > ans_pos + 1
            if after_mask.any():
                assert np.all(arr[after_mask, col_idx] == dd.PAD_ID)
            non_pad_mask = col_idx <= ans_pos + 1
            if non_pad_mask.any():
                assert np.all(arr[non_pad_mask, col_idx] != dd.PAD_ID)

    # 3. Verify exact train frequencies, holdout absence, and per-group 48-item coverage.
    tr_d = train_meta[:, 2]
    tr_i = train_meta[:, 3]
    tr_g = train_meta[:, 4]
    tr_t = train_meta[:, 0]
    tr_tmpl = train_meta[:, 6]
    assert set(tr_tmpl.tolist()) == set(range(len(dd.TEMPLATES)))

    # 8 high-freq depots: 5632 each, 88 per item.
    hf_mask = tr_d < 8
    assert int(hf_mask.sum()) == 45056
    assert np.all(tr_t[hf_mask] == 0)
    assert np.all(tr_g[hf_mask] == 0)
    for d in range(8):
        d_items = tr_i[tr_d == d]
        assert d_items.shape[0] == 5632
        assert np.array_equal(np.bincount(d_items, minlength=64), np.full(64, 88))

    # 160 rare depots: 128 each, 16 distinct regular items x 8 reps, 2 per base color, 0 hard items.
    rare_mask = tr_d >= 8
    assert int(rare_mask.sum()) == 20480
    assert set(tr_i[rare_mask].tolist()).isdisjoint(hard_all)
    for d in range(8, 168):
        mask_d = tr_d == d
        d_items = tr_i[mask_d]
        assert d_items.shape[0] == 128
        uniq, cnts = np.unique(d_items, return_counts=True)
        assert uniq.shape[0] == 16 and np.all(cnts == 8)
        assert np.array_equal(np.bincount(item_def[uniq], minlength=8), np.full(8, 2))
        expected_task = 1 if depot_groups[d] == 0 else 2
        assert np.all(tr_t[mask_d] == expected_task)

    # Each group of 32 rare depots covers all 48 regular items in train.
    for g in range(5):
        g_items = set(tr_i[rare_mask & (tr_g == g)].tolist())
        assert g_items == reg_all

    # 4. Verify dev and eval counterfactual pairs and strict rare (depot, item) disjointness.
    rare_tr_pairs = set(zip(tr_d[rare_mask].tolist(), tr_i[rare_mask].tolist()))
    rare_split_pairs: dict[str, set[tuple[int, int]]] = {}

    for split_name, arr, meta, expected_hard in (
        ("dev", dev, dev_meta, set(hard_dev.tolist())),
        ("eval", eval_arr, eval_meta, set(hard_eval.tolist())),
    ):
        even_a, odd_b = arr[0::2], arr[1::2]
        m_a, m_b = meta[0::2], meta[1::2]

        # Even = rare depot, Odd = high-freq counterpart; same item, template, ans_pos, default color.
        assert np.all(m_a[:, 2] >= 8) and np.all(m_b[:, 2] < 8)
        assert np.all(m_b[:, 0] == 0) and np.all(m_b[:, 4] == 0)
        assert np.array_equal(m_a[:, 1], m_b[:, 1])  # ans_pos
        assert np.array_equal(m_a[:, 3], m_b[:, 3])  # item
        assert np.array_equal(m_a[:, 5], m_b[:, 5])  # default color vid
        assert np.array_equal(m_a[:, 6], m_b[:, 6])  # template

        # Counterfactual diff: prefix differs ONLY at depot slot (col 2); suffix identical.
        diff_mask = even_a != odd_b
        ans_positions = m_a[:, 1]
        for k in range(even_a.shape[0]):
            ap = int(ans_positions[k])
            pre_diffs = np.flatnonzero(diff_mask[k, :ap]).tolist()
            assert pre_diffs == [2]
            assert not diff_mask[k, ap + 1 :].any()
            if m_a[k, 4] == 0:
                assert even_a[k, ap] == odd_b[k, ap] == m_a[k, 5]
            else:
                assert even_a[k, ap] != odd_b[k, ap]
                assert odd_b[k, ap] == m_a[k, 5]

        # Each rare depot has 16 reg (2/color) + 8 hard (1/color) = 24 items, matching tasks 1..4.
        pairs_set = set(zip(m_a[:, 2].tolist(), m_a[:, 3].tolist()))
        assert len(pairs_set) == 3840
        rare_split_pairs[split_name] = pairs_set
        for d in range(8, 168):
            d_items = set(m_a[m_a[:, 2] == d, 3].tolist())
            assert len(d_items) == 24
            d_hard = d_items & hard_all
            d_reg = d_items & reg_all
            assert d_hard == expected_hard
            assert len(d_reg) == 16
            assert np.array_equal(
                np.bincount(item_def[list(d_reg)], minlength=8), np.full(8, 2)
            )
        is_hard_row = np.isin(m_a[:, 3], list(expected_hard))
        exp_tasks = np.where(is_hard_row, np.where(m_a[:, 4] == 0, 3, 4), np.where(m_a[:, 4] == 0, 1, 2))
        assert np.array_equal(m_a[:, 0], exp_tasks)

    assert rare_tr_pairs.isdisjoint(rare_split_pairs["dev"])
    assert rare_tr_pairs.isdisjoint(rare_split_pairs["eval"])
    assert rare_split_pairs["dev"].isdisjoint(rare_split_pairs["eval"])

    # 5. Verify counts.npy & groups.npy against independent formula (matching data_story.py).
    counts = np.load(out / "counts.npy")
    groups = np.load(out / "groups.npy")
    assert counts.shape == (len(vocab),) and groups.shape == (len(vocab),)
    assert counts[0] == 0 and counts[1] == 0 and np.all(counts[2:] > 0)

    targets = train[:, 1:]
    ref_counts = np.bincount(targets[targets != 0].astype(np.int64), minlength=len(vocab))
    assert np.array_equal(counts, ref_counts)

    order = sorted(range(len(vocab)), key=lambda idx: (-int(ref_counts[idx]), idx))
    cum = np.cumsum([ref_counts[idx] for idx in order], dtype=np.float64) / float(ref_counts.sum())
    ref_sorted = np.searchsorted([0.5, 0.8, 0.95, 0.99], cum, side="left")
    ref_groups = np.empty((len(vocab),), dtype=np.int64)
    for pos, tid in enumerate(order):
        ref_groups[tid] = ref_sorted[pos]
    assert np.array_equal(groups, ref_groups)


def test_world_determinism_independence_and_validation(tmp_path: Path) -> None:
    w1_a = dd.build(tmp_path / "w1_a", world=1)
    w1_b = dd.build(tmp_path / "w1_b", world=1)
    w2 = dd.build(tmp_path / "w2", world=2)

    assert np.array_equal(np.load(w1_a / "train.npy"), np.load(w1_b / "train.npy"))
    assert np.array_equal(np.load(w1_a / "dev.npy"), np.load(w1_b / "dev.npy"))
    assert json.loads((w1_a / "truth.json").read_text()) == json.loads((w1_b / "truth.json").read_text())

    t1 = json.loads((w1_a / "truth.json").read_text())
    t2 = json.loads((w2 / "truth.json").read_text())
    assert t1["depots"] != t2["depots"]
    assert t1["item_default_color"] != t2["item_default_color"]
    assert t1["group_color_map"] != t2["group_color_map"]

    with pytest.raises(ValueError):
        dd.build(tmp_path / "bad_world", world=-1)
    with pytest.raises(ValueError):
        dd.build(tmp_path / "bool_world", world=True)  # type: ignore[arg-type]
