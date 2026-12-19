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
import data_partial as dp
import util


def test_partial_world_rules_disjoint_coverage_unseen_labels_and_pairs(tmp_path: Path) -> None:
    out = tmp_path / "partial1"
    ret = dp.build(out, world=1)
    assert ret == out

    # Must refuse to overwrite existing directory.
    with pytest.raises(FileExistsError):
        dp.build(out, world=1)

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
        "truth.json",
        "data_partial.py",
        "data_depot.py",
        "data_story.py",
        "util.py",
        "manifest.json",
    }
    assert expected_files.issubset({p.name for p in out.iterdir()})

    vocab: list[str] = json.loads((out / "vocab.json").read_text())
    truth = json.loads((out / "truth.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())

    train = np.load(out / "train.npy")
    dev = np.load(out / "dev.npy")
    eval_arr = np.load(out / "eval.npy")
    train_meta = np.load(out / "train_meta.npy")
    dev_meta = np.load(out / "dev_meta.npy")
    eval_meta = np.load(out / "eval_meta.npy")

    # Fixed length, exact sizes and dtypes, sealed manifest hashes.
    assert train.dtype == np.uint16 and dev.dtype == np.uint16 and eval_arr.dtype == np.uint16
    assert train.shape[0] == 65536 and dev.shape[0] == 7680 and eval_arr.shape[0] == 7680
    assert train.shape[1] == dev.shape[1] == eval_arr.shape[1]
    assert train_meta.shape == (65536, 7) and train_meta.dtype == np.int64
    assert dev_meta.shape == (7680, 7) and dev_meta.dtype == np.int64
    assert eval_meta.shape == (7680, 7) and eval_meta.dtype == np.int64

    assert manifest["vocab"] == len(vocab)
    assert manifest["span"] == train.shape[1] - 1
    assert manifest["train"] == 65536 and manifest["dev"] == 7680 and manifest["eval"] == 7680
    assert manifest["world"] == 1
    for rel, digest in manifest["files"].items():
        assert util.sha(out / rel) == digest

    # 1. Latin-rectangle color permutations + at least one non-commuting pair.
    color_map = np.array(truth["group_color_map"], dtype=np.int64)
    assert color_map.shape == (5, 8)
    assert np.array_equal(color_map[0], np.arange(8))
    for g in range(5):
        assert set(color_map[g].tolist()) == set(range(8))
    for c in range(8):
        assert len(set(color_map[:, c].tolist())) == 5
    non_commuting = any(
        not np.array_equal(color_map[a][color_map[b]], color_map[b][color_map[a]])
        for a in range(1, 5)
        for b in range(a + 1, 5)
    )
    assert non_commuting

    # 2. train_colors: 160 rare depots x 4 colors; every group has exactly 16 depots per color.
    train_colors: list[list[int]] = truth["train_colors"]
    assert len(train_colors) == 160
    for cols in train_colors:
        assert len(cols) == 4 and len(set(cols)) == 4 and all(0 <= c < 8 for c in cols)
    for g in range(5):
        color_counts = np.zeros(8, dtype=np.int64)
        for local_d in range(32):
            for c in train_colors[g * 32 + local_d]:
                color_counts[c] += 1
        assert np.array_equal(color_counts, np.full(8, 16))

    item_def = np.array(truth["item_default_color"], dtype=np.int64)
    hard_dev = set(truth["hard_dev_items"])
    hard_eval = set(truth["hard_eval_items"])
    hard_all = set(truth["hard_items"])
    reg_all = set(truth["regular_items"])
    assert len(hard_dev) == 8 and len(hard_eval) == 8 and hard_dev.isdisjoint(hard_eval)
    assert hard_dev | hard_eval == hard_all and len(reg_all) == 48

    # 3. Verify train split: exact counts, per-depot 4 seen colors x 4 items, per-group full 48 coverage.
    tr_d = train_meta[:, 2]
    tr_i = train_meta[:, 3]
    tr_g = train_meta[:, 4]
    tr_pos = train_meta[:, 1]
    tr_rows = np.arange(train.shape[0], dtype=np.int64)
    tr_ans = train[tr_rows, tr_pos]

    assert int((tr_d < 8).sum()) == 45056
    for hf in range(8):
        assert np.array_equal(np.bincount(tr_i[tr_d == hf], minlength=64), np.full(64, 88))

    rare_train_items_by_d: dict[int, set[int]] = {}
    rare_train_ans_by_d: dict[int, set[int]] = {}
    for dep in range(8, 168):
        mask = tr_d == dep
        d_items = tr_i[mask]
        assert d_items.shape[0] == 128
        uniq, cnts = np.unique(d_items, return_counts=True)
        assert uniq.shape[0] == 16 and np.all(cnts == 8)
        assert set(uniq.tolist()).isdisjoint(hard_all)

        seen_cols = set(train_colors[dep - 8])
        assert set(item_def[uniq].tolist()) == seen_cols
        for c in seen_cols:
            assert int((item_def[uniq] == c).sum()) == 4

        rare_train_items_by_d[dep] = set(uniq.tolist())
        ans_vids = set(int(v) for v in tr_ans[mask])
        assert len(ans_vids) == 4  # depot saw only 4 distinct output color labels in training
        rare_train_ans_by_d[dep] = ans_vids

    # Every group covers all 6 regular items of every color (all 48 regular items) in training.
    for g in range(5):
        g_items = set(tr_i[(tr_d >= 8) & (tr_g == g)].tolist())
        assert g_items == reg_all

    # 4. Verify dev and eval: pairing, disjointness, unseen-color labels never trained, and 512 hardest.
    rare_items_by_split: dict[str, dict[int, set[int]]] = {}
    for split_name, arr, meta, exp_hard in (
        ("dev", dev, dev_meta, hard_dev),
        ("eval", eval_arr, eval_meta, hard_eval),
    ):
        assert np.all(arr[:, 0] == dd.BOS_ID)
        even_a, odd_b = arr[0::2], arr[1::2]
        m_a, m_b = meta[0::2], meta[1::2]

        # Even = rare, Odd = high-freq control with identical item, template, ans_pos, default color.
        assert np.all(m_a[:, 2] >= 8) and np.all(m_b[:, 2] < 8)
        assert np.all(m_b[:, 0] == 0) and np.all(m_b[:, 4] == 0)
        assert np.array_equal(m_a[:, 1], m_b[:, 1])
        assert np.array_equal(m_a[:, 3], m_b[:, 3])
        assert np.array_equal(m_a[:, 5], m_b[:, 5])
        assert np.array_equal(m_a[:, 6], m_b[:, 6])

        # Exact task counts: 128 default unseen-hard (task 3), 512 special unseen-hard (task 4).
        assert int((m_a[:, 0] == 3).sum()) == 128
        assert int((m_a[:, 0] == 4).sum()) == 512
        assert int((m_a[:, 0] == 1).sum()) == 640
        assert int((m_a[:, 0] == 2).sum()) == 2560

        diff_mask = even_a != odd_b
        per_d_items: dict[int, set[int]] = {dep: set() for dep in range(8, 168)}

        for k in range(even_a.shape[0]):
            task, ap, dep, it, grp, def_vid, _ = [int(v) for v in m_a[k]]
            per_d_items[dep].add(it)

            # Prefix differs ONLY at depot slot (index 2); suffix identical; pad only on right.
            assert np.flatnonzero(diff_mask[k, :ap]).tolist() == [2]
            assert not diff_mask[k, ap + 1 :].any()
            if ap + 2 < even_a.shape[1]:
                assert np.all(even_a[k, ap + 2 :] == dd.PAD_ID)

            ans_rare = int(even_a[k, ap])
            ans_hf = int(odd_b[k, ap])
            assert ans_hf == def_vid
            if grp == 0:
                assert ans_rare == ans_hf
            else:
                assert ans_rare != ans_hf

            is_unseen_col = int(item_def[it]) not in train_colors[dep - 8]
            is_hard_item = it in exp_hard
            if is_unseen_col:
                # Target output color for an unseen default color was NEVER trained on this depot!
                assert ans_rare not in rare_train_ans_by_d[dep]
            else:
                assert ans_rare in rare_train_ans_by_d[dep]

            if is_hard_item and is_unseen_col:
                assert task == (3 if grp == 0 else 4)
            else:
                assert task == (1 if grp == 0 else 2)

        # Per depot: 4 seen-color reg (1 each) + 12 unseen-color reg (3 each) + 8 hard = 24.
        for dep in range(8, 168):
            d_set = per_d_items[dep]
            assert len(d_set) == 24
            assert d_set & hard_all == exp_hard
            d_reg = list(d_set & reg_all)
            assert len(d_reg) == 16
            seen_cols = set(train_colors[dep - 8])
            for c in range(8):
                expected_reg_cnt = 1 if c in seen_cols else 3
                assert int((item_def[d_reg] == c).sum()) == expected_reg_cnt

        rare_items_by_split[split_name] = per_d_items

    # Per rare depot, train (16) / dev (24) / eval (24) partition all 64 items with zero overlap.
    all_64 = set(range(64))
    for dep in range(8, 168):
        s_tr = rare_train_items_by_d[dep]
        s_dv = rare_items_by_split["dev"][dep]
        s_ev = rare_items_by_split["eval"][dep]
        assert s_tr.isdisjoint(s_dv) and s_tr.isdisjoint(s_ev) and s_dv.isdisjoint(s_ev)
        assert s_tr | s_dv | s_ev == all_64

    # Counts & groups match data_depot / data_story formula; all real words seen in train.
    counts = np.load(out / "counts.npy")
    groups = np.load(out / "groups.npy")
    ref_counts, ref_groups = dd.compute_counts_and_groups(train, len(vocab))
    assert np.array_equal(counts, ref_counts)
    assert np.array_equal(groups, ref_groups)
    assert counts[0] == 0 and counts[1] == 0 and np.all(counts[2:] > 0)


def test_reproducibility_world_independence_and_depot_separation(tmp_path: Path) -> None:
    p1_a = dp.build(tmp_path / "p1_a", world=1)
    p1_b = dp.build(tmp_path / "p1_b", world=1)
    p2 = dp.build(tmp_path / "p2", world=2)
    base1 = dd.build(tmp_path / "base1", world=1)

    # Exact reproducibility for same world.
    for fname in ("train.npy", "dev.npy", "eval.npy", "train_meta.npy", "dev_meta.npy", "eval_meta.npy"):
        assert np.array_equal(np.load(p1_a / fname), np.load(p1_b / fname))
    assert json.loads((p1_a / "truth.json").read_text()) == json.loads((p1_b / "truth.json").read_text())

    # Different world produces independent tables.
    t1 = json.loads((p1_a / "truth.json").read_text())
    t2 = json.loads((p2 / "truth.json").read_text())
    assert t1["depots"] != t2["depots"]
    assert t1["group_color_map"] != t2["group_color_map"]
    assert t1["train_colors"] != t2["train_colors"]

    # Same vocab & sequence length as data_depot, but independent RNG seed.
    assert json.loads((p1_a / "vocab.json").read_text()) == json.loads((base1 / "vocab.json").read_text())
    assert np.load(p1_a / "train.npy").shape == np.load(base1 / "train.npy").shape
    assert t1["depots"] != json.loads((base1 / "truth.json").read_text())["depots"]

    with pytest.raises(ValueError):
        dp.build(tmp_path / "bad_neg", world=-1)
    with pytest.raises(ValueError):
        dp.build(tmp_path / "bad_bool", world=True)  # type: ignore[arg-type]
