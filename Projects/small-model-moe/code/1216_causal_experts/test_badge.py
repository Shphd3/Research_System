"""CPU unit tests for the bag-of-words-invariant swapped-tool badge/flag dataset."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import data_badge
from util import sha


def _decode_records_and_check_doc(
    seq: np.ndarray,
    meta: np.ndarray,
    vocab: list[str],
    truth: dict,
) -> tuple[int, str, tuple[int, int] | None]:
    """Independently decode a document from vocab+truth and verify all task invariants."""
    tokens = [vocab[int(i)] for i in seq]
    assert seq[0] == 1 and tokens[0] == "<bos>"
    assert 0 not in seq, "No <pad> token expected in fixed-length badge documents."
    assert tokens[-1] == "."

    prof_to_idx = {p: i for i, p in enumerate(truth["professions"])}
    prof_tools = {p: tuple(ts) for p, ts in truth["profession_tools"].items()}
    tool_owner = {t: p for p, ts in prof_tools.items() for t in ts}
    all_animals = set(truth["animals"]) | set(truth["default_animals"].values())

    ans_pos = int(meta[1])
    assert 0 < ans_pos < len(tokens) - 1
    assert tokens[ans_pos] in all_animals
    assert tokens[ans_pos + 1] == "."
    assert all(tok not in all_animals for tok in tokens[:ans_pos]), (
        "No animal word may appear before the answer position."
    )

    # Split body into sentences by standalone '.' tokens (excluding <bos>).
    body = tokens[1:]
    sentences: list[list[str]] = []
    cur: list[str] = []
    for tok in body:
        if tok == ".":
            assert cur, "Blank sentence detected."
            sentences.append(cur)
            cur = []
        else:
            cur.append(tok)
    assert not cur
    assert len(sentences) == 5, f"Expected 4 records + 1 query sentence, got {len(sentences)}."

    # Locate profession and tool in each of the 4 record sentences and check equal distance.
    records: list[tuple[str, str]] = []
    distances: list[int] = []
    for sent in sentences[:4]:
        p_pos = [idx for idx, w in enumerate(sent) if w in prof_to_idx]
        t_pos = [idx for idx, w in enumerate(sent) if w in tool_owner]
        assert len(p_pos) == 1 and len(t_pos) == 1
        distances.append(t_pos[0] - p_pos[0])
        records.append((sent[p_pos[0]], sent[t_pos[0]]))
    assert len(set(distances)) == 1 and distances[0] > 0

    profs = [p for p, _ in records]
    tools = [t for _, t in records]
    assert len(set(profs)) == 4
    assert len(set(tools)) == 4

    # Parse query word from the 5th sentence.
    q_sent = sentences[4]
    q_hits = [w for w in q_sent if w in ("badge", "flag")]
    assert len(q_hits) == 1
    query = q_hits[0]
    ans_word = tokens[ans_pos]

    mismatches = [
        row for row, (p, t) in enumerate(records) if t not in prof_tools[p]
    ]
    task = int(meta[0])
    anom_row = int(meta[2])
    donor_row = int(meta[3])

    if not mismatches:
        assert task == 0
        assert anom_row < 0 and donor_row < 0
        assert ans_word == truth["default_animals"][query]
        return task, query, None

    assert len(mismatches) == 1
    r_anom = mismatches[0]
    p_anom, anomalous_tool = records[r_anom]
    donor_prof = tool_owner[anomalous_tool]
    assert donor_prof in profs and donor_prof != p_anom
    r_donor = profs.index(donor_prof)
    donor_tool = records[r_donor][1]
    assert donor_tool in prof_tools[donor_prof] and donor_tool != anomalous_tool

    expected_task = 1 if query == "badge" else 2
    assert task == expected_task
    assert anom_row == r_anom and donor_row == r_donor
    expected_ans = truth[f"{query}_map"][anomalous_tool]
    assert ans_word == expected_ans
    return task, query, (prof_to_idx[p_anom], prof_to_idx[donor_prof])


def test_build_artifacts_vocab_manifest_and_counts(tmp_path: Path) -> None:
    out = tmp_path / "badge_w1"
    ret = data_badge.build(out, world=1, n_train=2048, n_dev=192, n_eval=192)
    assert ret == out

    # Must refuse overwriting an existing output folder.
    with pytest.raises(FileExistsError):
        data_badge.build(out, world=1, n_train=64, n_dev=12, n_eval=12)

    expected_files = {
        "train.npy", "dev.npy", "eval.npy",
        "train_meta.npy", "dev_meta.npy", "eval_meta.npy",
        "counts.npy", "groups.npy",
        "vocab.json", "truth.json",
        "data_badge.py", "util.py", "manifest.json",
    }
    assert expected_files.issubset({p.name for p in out.iterdir()})

    vocab = json.loads((out / "vocab.json").read_text())
    truth = json.loads((out / "truth.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())

    assert vocab[0] == "<pad>" and vocab[1] == "<bos>"
    assert len(vocab) == len(set(vocab))
    assert "." in vocab and "," in vocab
    assert len(truth["professions"]) == 16
    assert truth["profession_tools"]["painter"] == ["brush", "palette"]
    assert len(truth["tools"]) == 32 and len(set(truth["tools"])) == 32
    assert len(truth["animals"]) == 32 and len(set(truth["animals"])) == 32
    assert set(truth["default_animals"].values()).isdisjoint(truth["animals"])
    assert truth["default_animals"]["badge"] != truth["default_animals"]["flag"]

    train = np.load(out / "train.npy")
    dev = np.load(out / "dev.npy")
    eval_arr = np.load(out / "eval.npy")
    assert train.dtype == np.uint16 and dev.dtype == np.uint16 and eval_arr.dtype == np.uint16
    assert train.shape == (2048, data_badge.SEQ_LEN)
    assert dev.shape == (192, data_badge.SEQ_LEN)
    assert eval_arr.shape == (192, data_badge.SEQ_LEN)

    # Verify manifest metadata and file SHA-256 digests.
    assert manifest["vocab"] == len(vocab)
    assert manifest["span"] == train.shape[1] - 1
    assert manifest["train"] == 2048
    assert manifest["dev"] == 192
    assert manifest["eval"] == 192
    assert manifest["world"] == 1
    for rel, digest in manifest["files"].items():
        assert sha(out / rel) == digest

    # Independently recompute counts.npy and groups.npy from train targets.
    counts = np.load(out / "counts.npy")
    groups = np.load(out / "groups.npy")
    expected_counts = np.bincount(train[:, 1:].reshape(-1), minlength=len(vocab)).astype(np.int64)
    expected_counts[0] = 0
    order = np.lexsort((np.arange(len(vocab)), -expected_counts))
    cdf = np.cumsum(expected_counts[order], dtype=np.float64) / expected_counts.sum()
    expected_groups = np.empty(len(vocab), dtype=np.int64)
    expected_groups[order] = np.searchsorted([0.5, 0.8, 0.95, 0.99], cdf, side="left")

    assert np.array_equal(counts, expected_counts)
    assert np.array_equal(groups, expected_groups)
    assert counts[0] == 0 and counts[1] == 0
    assert np.all(counts[2:] > 0), "All non-special vocab tokens should appear in train targets."


def test_task_rules_holdout_deltas_and_cross_split_uniqueness(tmp_path: Path) -> None:
    out = data_badge.build(tmp_path / "rules", world=7, n_train=512, n_dev=192, n_eval=192)
    vocab = json.loads((out / "vocab.json").read_text())
    truth = json.loads((out / "truth.json").read_text())

    splits = {}
    all_docs: set[tuple[int, ...]] = set()
    for name in ("train", "dev", "eval"):
        arr = np.load(out / f"{name}.npy")
        meta = np.load(out / f"{name}_meta.npy")
        assert meta.dtype == np.int64 and meta.shape == (len(arr), 4)
        splits[name] = (arr, meta)
        for row in arr:
            all_docs.add(tuple(int(x) for x in row))

    assert len(all_docs) == 512 + 192 + 192, "Documents must be unique across and within splits."

    train_arr, train_meta = splits["train"]
    train_tasks = Counter()
    train_deltas = set()
    for seq, m in zip(train_arr, train_meta):
        task, _, ij = _decode_records_and_check_doc(seq, m, vocab, truth)
        train_tasks[task] += 1
        if ij is not None:
            i, j = ij
            delta = (j - i) % 16
            assert delta not in (1, 2, 3, 4)
            train_deltas.add(delta)
    assert train_tasks[0] == 384 and (train_tasks[1] + train_tasks[2]) == 128
    assert train_tasks[1] == 64 and train_tasks[2] == 64
    assert len(train_deltas) > 1

    for split_name, expected_deltas in (("dev", {1, 2}), ("eval", {3, 4})):
        arr, meta = splits[split_name]
        task_counts = Counter()
        seen_deltas = set()
        for seq, m in zip(arr, meta):
            task, _, ij = _decode_records_and_check_doc(seq, m, vocab, truth)
            task_counts[task] += 1
            if ij is not None:
                i, j = ij
                delta = (j - i) % 16
                assert delta in expected_deltas
                seen_deltas.add(delta)
        assert task_counts == Counter({0: 64, 1: 64, 2: 64})
        assert seen_deltas == expected_deltas


def test_counterfactual_pairs_swap_and_bow_invariance(tmp_path: Path) -> None:
    out = data_badge.build(tmp_path / "pairs", world=3, n_train=256, n_dev=120, n_eval=120)
    truth = json.loads((out / "truth.json").read_text())
    prof_pos = truth["record_prof_positions"]
    tool_pos = truth["record_tool_positions"]

    for split_name in ("dev", "eval"):
        arr = np.load(out / f"{split_name}.npy")
        meta = np.load(out / f"{split_name}_meta.npy")
        for idx in range(0, len(arr), 2):
            a, b = arr[idx], arr[idx + 1]
            ma, mb = meta[idx], meta[idx + 1]
            assert np.array_equal(ma, mb)
            task, ans_pos, anom_row, donor_row = [int(x) for x in ma]

            # Exact bag-of-words equality on the entire prefix before the answer.
            assert Counter(a[:ans_pos].tolist()) == Counter(b[:ans_pos].tolist())

            prefix_diffs = [pos for pos in range(ans_pos) if a[pos] != b[pos]]
            if task == 0:
                # Normal pair: two full records (profession + tool) swapped, answer unchanged.
                assert a[ans_pos] == b[ans_pos]
                assert len(prefix_diffs) == 4
                swapped_rows = [r for r in range(4) if prof_pos[r] in prefix_diffs]
                assert len(swapped_rows) == 2
                r1, r2 = swapped_rows
                assert set(prefix_diffs) == {
                    prof_pos[r1], tool_pos[r1], prof_pos[r2], tool_pos[r2]
                }
                assert a[prof_pos[r1]] == b[prof_pos[r2]] and a[prof_pos[r2]] == b[prof_pos[r1]]
                assert a[tool_pos[r1]] == b[tool_pos[r2]] and a[tool_pos[r2]] == b[tool_pos[r1]]
            else:
                # Anomalous pair: only i and j's tools swap, all else fixed, answer changes.
                assert a[ans_pos] != b[ans_pos]
                p_anom = tool_pos[anom_row]
                p_donor = tool_pos[donor_row]
                assert set(prefix_diffs) == {p_anom, p_donor}
                assert a[p_anom] == b[p_donor] and a[p_donor] == b[p_anom]


def test_derangement_reproducibility_and_world_variation(tmp_path: Path) -> None:
    out1a = data_badge.build(tmp_path / "w1a", world=1, n_train=128, n_dev=24, n_eval=24)
    out1b = data_badge.build(tmp_path / "w1b", world=1, n_train=128, n_dev=24, n_eval=24)
    out2 = data_badge.build(tmp_path / "w2", world=2, n_train=128, n_dev=24, n_eval=24)

    for fname in (
        "train.npy", "dev.npy", "eval.npy",
        "train_meta.npy", "dev_meta.npy", "eval_meta.npy",
        "counts.npy", "groups.npy",
        "vocab.json", "truth.json",
    ):
        assert (out1a / fname).read_bytes() == (out1b / fname).read_bytes()

    t1 = json.loads((out1a / "truth.json").read_text())
    t2 = json.loads((out2 / "truth.json").read_text())

    # Profession-tool rules stay fixed across worlds; tool->animal maps vary by world.
    assert t1["professions"] == t2["professions"]
    assert t1["profession_tools"] == t2["profession_tools"]
    assert t1["default_animals"] == t2["default_animals"]
    assert t1["badge_map"] != t2["badge_map"]
    assert t1["flag_map"] != t2["flag_map"]

    for truth in (t1, t2):
        bmap = truth["badge_map"]
        fmap = truth["flag_map"]
        assert set(bmap.keys()) == set(truth["tools"])
        assert set(fmap.keys()) == set(truth["tools"])
        assert set(bmap.values()) == set(truth["animals"])
        assert set(fmap.values()) == set(truth["animals"])
        assert all(bmap[tool] != fmap[tool] for tool in truth["tools"])


def test_invalid_arguments_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        data_badge.build(tmp_path / "bad_train", world=1, n_train=0, n_dev=6, n_eval=6)
    with pytest.raises(ValueError):
        data_badge.build(tmp_path / "bad_dev", world=1, n_train=16, n_dev=5, n_eval=6)
    with pytest.raises(ValueError):
        data_badge.build(tmp_path / "bad_eval", world=1, n_train=16, n_dev=6, n_eval=7)
    with pytest.raises(ValueError):
        data_badge.build(tmp_path / "bad_world", world=True, n_train=16, n_dev=6, n_eval=6)
