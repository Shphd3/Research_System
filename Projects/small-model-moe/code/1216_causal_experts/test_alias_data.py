"""Unit tests for the multi-alias transfer corpus (cluster / nested / single)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import alias_data
import data_badge
from util import sha


def _load_bundle(folder: Path) -> dict:
    return {
        "train": np.load(folder / "train.npy"),
        "dev": np.load(folder / "dev.npy"),
        "eval": np.load(folder / "eval.npy"),
        "train_meta": np.load(folder / "train_meta.npy"),
        "dev_meta": np.load(folder / "dev_meta.npy"),
        "eval_meta": np.load(folder / "eval_meta.npy"),
        "counts": np.load(folder / "counts.npy"),
        "groups": np.load(folder / "groups.npy"),
        "vocab": json.loads((folder / "vocab.json").read_text()),
        "truth": json.loads((folder / "truth.json").read_text()),
        "manifest": json.loads((folder / "manifest.json").read_text()),
    }


def _prof_idx_map() -> dict[int, int]:
    return {alias_data.VOCAB_ID[p]: idx for idx, p in enumerate(alias_data.PROFESSIONS)}


def _tool_idx_map() -> dict[int, int]:
    return {tid: idx for idx, tid in enumerate(alias_data._TOOL_IDS)}


def _verify_split_semantics(
    seqs: np.ndarray,
    metas: np.ndarray,
    truth: dict,
    expected_deltas: tuple[int, ...],
) -> None:
    prof_by_id = _prof_idx_map()
    tool_by_id = _tool_idx_map()
    alias_to_group: dict[int, int] = {}
    alias_is_head: dict[int, bool] = {}
    for g, grp in enumerate(truth["groups"]):
        for pos, aid in enumerate(grp):
            alias_to_group[aid] = g
            alias_is_head[aid] = pos == 0

    maps = truth["maps"]
    robin_id = alias_data.DEFAULT_ANIMAL_ID
    delta_set = set(expected_deltas)

    for row, meta in zip(seqs, metas):
        task, ans_pos, anom_row, donor_row = [int(v) for v in meta]
        assert ans_pos == alias_data.ANS_POS
        q_id = int(row[alias_data.QUERY_POS])
        ans_id = int(row[alias_data.ANS_POS])
        assert q_id in alias_to_group
        g = alias_to_group[q_id]
        is_head = alias_is_head[q_id]

        profs = [prof_by_id[int(row[p])] for p in alias_data.RECORD_PROF_POS]
        tools = [tool_by_id[int(row[p])] for p in alias_data.RECORD_TOOL_POS]
        assert len(set(profs)) == 4
        assert len(set(tools)) == 4

        mismatches = [r for r in range(4) if tools[r] // 2 != profs[r]]
        if task == 0:
            assert anom_row == -1 and donor_row == -1
            assert mismatches == []
            assert ans_id == robin_id
        else:
            assert task == (1 if is_head else 2)
            assert mismatches == [anom_row]
            assert 0 <= anom_row < 4 and 0 <= donor_row < 4 and anom_row != donor_row
            anom_tool = tools[anom_row]
            assert anom_tool // 2 == profs[donor_row]
            assert (profs[donor_row] - profs[anom_row]) % 16 in delta_set
            assert ans_id == maps[g][anom_tool]


def test_small_counts_manifest_rules_and_determinism(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        alias_data.build(tmp_path / "bad_kind", world=1, kind="invalid", small=True)
    with pytest.raises(ValueError):
        alias_data.build(tmp_path / "bad_world", world=True, kind="single", small=True)  # type: ignore[arg-type]

    bundles = {}
    for kind in ("cluster", "nested", "single"):
        out = alias_data.build(tmp_path / f"w7_{kind}", world=7, kind=kind, small=True)
        bundles[kind] = _load_bundle(out)
        b = bundles[kind]

        assert b["train"].shape == (4096, 36) and b["train"].dtype == np.uint16
        assert b["dev"].shape == (384, 36) and b["dev"].dtype == np.uint16
        assert b["eval"].shape == (768, 36) and b["eval"].dtype == np.uint16
        assert b["train_meta"].shape == (4096, 4) and b["train_meta"].dtype == np.int64
        assert b["dev_meta"].shape == (384, 4) and b["dev_meta"].dtype == np.int64
        assert b["eval_meta"].shape == (768, 4) and b["eval_meta"].dtype == np.int64

        assert len(b["vocab"]) == len(data_badge.VOCAB) + 14 == 116
        assert b["vocab"][: len(data_badge.VOCAB)] == data_badge.VOCAB
        assert b["counts"].shape == (116,) and b["groups"].shape == (116,)
        assert b["counts"][alias_data.PAD_ID] == 0
        assert int(b["counts"].sum()) == 4096 * 35

        m = b["manifest"]
        assert m["kind"] == "alias" and m["condition"] == kind and m["world"] == 7
        assert m["vocab"] == 116 and m["span"] == 35
        assert m["train"] == 4096 and m["dev"] == 384 and m["eval"] == 768
        for fname in (
            "train.npy",
            "dev.npy",
            "eval.npy",
            "train_meta.npy",
            "dev_meta.npy",
            "eval_meta.npy",
            "counts.npy",
            "groups.npy",
            "vocab.json",
            "truth.json",
            "util.py",
            "alias_data.py",
            "data_badge.py",
        ):
            assert fname in m["files"]
            assert m["files"][fname] == sha(out / fname)

        # Full semantic verification of every row across train/dev/eval.
        _verify_split_semantics(b["train"], b["train_meta"], b["truth"], alias_data.TRAIN_DELTAS)
        _verify_split_semantics(b["dev"], b["dev_meta"], b["truth"], alias_data.DEV_DELTAS)
        _verify_split_semantics(b["eval"], b["eval_meta"], b["truth"], alias_data.EVAL_DELTAS)

    # Determinism: rebuilding world=7, nested produces exact same arrays and truth.
    out_rep = alias_data.build(tmp_path / "w7_nested_rep", world=7, kind="nested", small=True)
    b_rep = _load_bundle(out_rep)
    for key in ("train", "dev", "eval", "train_meta", "dev_meta", "eval_meta", "counts", "groups"):
        assert np.array_equal(b_rep[key], bundles["nested"][key])
    assert b_rep["truth"] == bundles["nested"]["truth"]

    # Shared world structure & group-0 rule identity across cluster/nested/single.
    t_cl = bundles["cluster"]["truth"]
    t_ne = bundles["nested"]["truth"]
    t_si = bundles["single"]["truth"]
    for field in ("groups", "donors", "aliases", "tool_ids"):
        assert t_cl[field] == t_ne[field] == t_si[field]
    assert t_cl["maps"][0] == t_ne["maps"][0] == t_si["maps"][0]

    # Single: all 4 group maps identical.
    for g in range(1, 4):
        assert t_si["maps"][g] == t_si["maps"][0]

    # Cluster: 4 distinct answers per tool across the 4 groups, each a permutation of 32 animals.
    animal_set = set(alias_data._ANIMAL_IDS)
    for m in t_cl["maps"]:
        assert len(m) == 32 and set(m) == animal_set
    for t in range(32):
        assert len({t_cl["maps"][g][t] for g in range(4)}) == 4

    # Nested: disjoint parent pairs per profession, exact 1/4 within-donor flips on donors[0,4,8,12].
    donors = t_ne["donors"]
    flip_donors = {donors[pos] for pos in (0, 4, 8, 12)}
    m0, m1, m2, m3 = t_ne["maps"]
    for m in (m0, m1, m2, m3):
        assert len(m) == 32 and set(m) == animal_set
    for p in range(16):
        pair01 = {m0[2 * p], m0[2 * p + 1]}
        pair23 = {m2[2 * p], m2[2 * p + 1]}
        assert pair01.isdisjoint(pair23)
        if p in flip_donors:
            assert m1[2 * p] == m0[2 * p + 1] and m1[2 * p + 1] == m0[2 * p]
            assert m3[2 * p] == m2[2 * p + 1] and m3[2 * p + 1] == m2[2 * p]
        else:
            assert m1[2 * p] == m0[2 * p] and m1[2 * p + 1] == m0[2 * p + 1]
            assert m3[2 * p] == m2[2 * p] and m3[2 * p + 1] == m2[2 * p + 1]
    assert sum(a != b for a, b in zip(m0, m1)) == 8
    assert sum(a != b for a, b in zip(m2, m3)) == 8

    # Exact input isomorphism across cluster, nested, single: only non-group-0 anomalous answers differ.
    grp0_aliases = set(t_cl["groups"][0])
    for split, mkey in (("train", "train_meta"), ("dev", "dev_meta"), ("eval", "eval_meta")):
        a_cl, a_ne, a_si = bundles["cluster"][split], bundles["nested"][split], bundles["single"][split]
        m_cl, m_ne, m_si = bundles["cluster"][mkey], bundles["nested"][mkey], bundles["single"][mkey]
        assert np.array_equal(m_cl, m_ne) and np.array_equal(m_cl, m_si)
        assert np.array_equal(a_cl[:, : alias_data.ANS_POS], a_ne[:, : alias_data.ANS_POS])
        assert np.array_equal(a_cl[:, : alias_data.ANS_POS], a_si[:, : alias_data.ANS_POS])
        assert np.array_equal(a_cl[:, alias_data.ANS_POS + 1 :], a_ne[:, alias_data.ANS_POS + 1 :])
        assert np.array_equal(a_cl[:, alias_data.ANS_POS + 1 :], a_si[:, alias_data.ANS_POS + 1 :])

        norm_mask = m_cl[:, 0] == 0
        assert np.array_equal(a_cl[norm_mask, alias_data.ANS_POS], a_ne[norm_mask, alias_data.ANS_POS])
        assert np.array_equal(a_cl[norm_mask, alias_data.ANS_POS], a_si[norm_mask, alias_data.ANS_POS])

        grp0_mask = np.isin(a_cl[:, alias_data.QUERY_POS], list(grp0_aliases))
        assert np.array_equal(a_cl[grp0_mask, alias_data.ANS_POS], a_ne[grp0_mask, alias_data.ANS_POS])
        assert np.array_equal(a_cl[grp0_mask, alias_data.ANS_POS], a_si[grp0_mask, alias_data.ANS_POS])

        # Non-group-0 anomalous answers must actually change between conditions.
        non_g0_anom = (m_cl[:, 0] != 0) & (~grp0_mask)
        assert not np.array_equal(a_cl[non_g0_anom, alias_data.ANS_POS], a_si[non_g0_anom, alias_data.ANS_POS])
        assert not np.array_equal(a_ne[non_g0_anom, alias_data.ANS_POS], a_si[non_g0_anom, alias_data.ANS_POS])


def test_denominators_tool_visibility_pairing_and_prefix_uniqueness(tmp_path: Path) -> None:
    out = alias_data.build(tmp_path / "w13_nested", world=13, kind="nested", small=True)
    b = _load_bundle(out)
    truth = b["truth"]
    donors = truth["donors"]
    tail_train_donors = set(donors[:4])
    dev_donors = set(donors[4:8])
    eval_donors = set(donors[8:16])
    assert len(tail_train_donors | dev_donors | eval_donors) == 16

    heads = {grp[0] for grp in truth["groups"]}
    tails = {aid for grp in truth["groups"] for aid in grp[1:]}
    assert len(heads) == 4 and len(tails) == 12 and heads.isdisjoint(tails)

    prof_by_id = _prof_idx_map()
    tool_by_id = _tool_idx_map()

    # 1. Prefix uniqueness across train + dev + eval (34-token prefix without answer).
    all_prefixes = [
        tuple(row[: alias_data.ANS_POS].tolist())
        for arr in (b["train"], b["dev"], b["eval"])
        for row in arr
    ]
    assert len(all_prefixes) == 4096 + 384 + 768
    assert len(set(all_prefixes)) == len(all_prefixes)

    # 2. Train denominators and strict head/tail tool visibility.
    tr, tr_m = b["train"], b["train_meta"]
    norm_by_alias: Counter[int] = Counter()
    anom_tool_by_alias: dict[int, Counter[int]] = {aid: Counter() for aid in truth["aliases"]}
    for row, meta in zip(tr, tr_m):
        task, _, anom_row, _ = [int(v) for v in meta]
        aid = int(row[alias_data.QUERY_POS])
        if task == 0:
            norm_by_alias[aid] += 1
        else:
            tool_idx = tool_by_id[int(row[alias_data.RECORD_TOOL_POS[anom_row]])]
            anom_tool_by_alias[aid][tool_idx] += 1

    for h in heads:
        assert norm_by_alias[h] == 624
        assert sum(anom_tool_by_alias[h].values()) == 208
        assert set(anom_tool_by_alias[h].keys()) == set(range(32))
        assert all(c in (6, 7) for c in anom_tool_by_alias[h].values())
        donor_counts = Counter(t // 2 for t, c in anom_tool_by_alias[h].items() for _ in range(c))
        assert all(donor_counts[d] == 13 for d in range(16))

    tail_train_tools = {t for j in tail_train_donors for t in (2 * j, 2 * j + 1)}
    for tl in tails:
        assert norm_by_alias[tl] == 48
        assert sum(anom_tool_by_alias[tl].values()) == 16
        assert set(anom_tool_by_alias[tl].keys()) == tail_train_tools
        assert all(c == 2 for c in anom_tool_by_alias[tl].values())

    # 3. DEV & EVAL: paired counterfactuals, cross-alias event isomorphism, donor uniformity, first-64 coverage.
    for split, mkey, exp_norm_events, exp_anom_events, exp_donors in (
        ("dev", "dev_meta", 4, 8, dev_donors),
        ("eval", "eval_meta", 8, 16, eval_donors),
    ):
        arr, meta = b[split], b[mkey]
        # First 64 rows contain normal (0), anomalous head (1), and anomalous tail (2).
        first64_tasks = set(meta[:64, 0].tolist())
        assert first64_tasks == {0, 1, 2}

        n_events = len(arr) // 32
        assert n_events == exp_norm_events + exp_anom_events
        norm_ev = 0
        anom_ev_donors: Counter[int] = Counter()

        for ev in range(n_events):
            blk = arr[32 * ev : 32 * (ev + 1)]
            mblk = meta[32 * ev : 32 * (ev + 1)]
            # All 16 aliases appear once as adjacent pairs.
            ev_aliases = [int(blk[2 * k, alias_data.QUERY_POS]) for k in range(16)]
            assert ev_aliases == truth["aliases"]

            # Cross-alias isomorphism: every token except QUERY_POS (31) and ANS_POS (34) is identical.
            ref_a = np.delete(blk[0], [alias_data.QUERY_POS, alias_data.ANS_POS])
            ref_b = np.delete(blk[1], [alias_data.QUERY_POS, alias_data.ANS_POS])
            for k in range(16):
                row_a, row_b = blk[2 * k], blk[2 * k + 1]
                assert int(row_a[alias_data.QUERY_POS]) == int(row_b[alias_data.QUERY_POS])
                assert np.array_equal(mblk[2 * k], mblk[2 * k + 1])
                assert np.array_equal(np.delete(row_a, [alias_data.QUERY_POS, alias_data.ANS_POS]), ref_a)
                assert np.array_equal(np.delete(row_b, [alias_data.QUERY_POS, alias_data.ANS_POS]), ref_b)

                # Adjacent pair is exact bag-of-words-invariant swap on positions 0..33.
                assert Counter(row_a[: alias_data.ANS_POS].tolist()) == Counter(
                    row_b[: alias_data.ANS_POS].tolist()
                )
                assert not np.array_equal(row_a[: alias_data.ANS_POS], row_b[: alias_data.ANS_POS])

                task, _, anom_row, donor_row = [int(v) for v in mblk[2 * k]]
                if task == 0:
                    # Normal pair swaps exactly two complete (prof, tool) records.
                    diff_profs = [
                        r for r in range(4)
                        if row_a[alias_data.RECORD_PROF_POS[r]] != row_b[alias_data.RECORD_PROF_POS[r]]
                    ]
                    diff_tools = [
                        r for r in range(4)
                        if row_a[alias_data.RECORD_TOOL_POS[r]] != row_b[alias_data.RECORD_TOOL_POS[r]]
                    ]
                    assert len(diff_profs) == 2 and diff_profs == diff_tools
                    assert int(row_a[alias_data.ANS_POS]) == int(row_b[alias_data.ANS_POS])
                else:
                    # Anomalous pair keeps all professions fixed and swaps ONLY anom_row and donor_row tools.
                    for r in range(4):
                        assert row_a[alias_data.RECORD_PROF_POS[r]] == row_b[alias_data.RECORD_PROF_POS[r]]
                    diff_tools = [
                        r for r in range(4)
                        if row_a[alias_data.RECORD_TOOL_POS[r]] != row_b[alias_data.RECORD_TOOL_POS[r]]
                    ]
                    assert set(diff_tools) == {anom_row, donor_row}
                    assert row_a[alias_data.RECORD_TOOL_POS[anom_row]] == row_b[alias_data.RECORD_TOOL_POS[donor_row]]
                    assert row_a[alias_data.RECORD_TOOL_POS[donor_row]] == row_b[alias_data.RECORD_TOOL_POS[anom_row]]
                    assert int(row_a[alias_data.ANS_POS]) != int(row_b[alias_data.ANS_POS])

            if int(mblk[0, 0]) == 0:
                norm_ev += 1
            else:
                d_row = int(mblk[0, 3])
                donor_prof = prof_by_id[int(blk[0, alias_data.RECORD_PROF_POS[d_row]])]
                anom_ev_donors[donor_prof] += 1

        assert norm_ev == exp_norm_events
        assert set(anom_ev_donors.keys()) == exp_donors
        assert all(c == 2 for c in anom_ev_donors.values())

    # 4. Different worlds produce distinct alias groupings (no ID-order dependence).
    out_w2 = alias_data.build(tmp_path / "w14_single", world=14, kind="single", small=True)
    t_w2 = _load_bundle(out_w2)["truth"]
    assert t_w2["groups"] != truth["groups"]
    assert t_w2["donors"] != truth["donors"]
