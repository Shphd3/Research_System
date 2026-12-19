from __future__ import annotations

import hashlib
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from real_data import evaluate, first_mask, schedule, tasks


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_npy(root: Path, name: str, arr: np.ndarray) -> str:
    p = root / name
    np.save(p, arr)
    return _sha256_file(p)


def _make_dataset(
    root: Path,
    *,
    train: np.ndarray,
    groups: np.ndarray,
    dev: np.ndarray | None = None,
    eval_arr: np.ndarray | None = None,
    plans: np.ndarray | None = None,
    rec_train: int | None = None,
) -> Dict:
    files: Dict[str, str] = {
        "train.npy": _save_npy(root, "train.npy", train),
        "groups.npy": _save_npy(root, "groups.npy", groups),
    }
    if dev is not None:
        files["dev.npy"] = _save_npy(root, "dev.npy", dev)
    if eval_arr is not None:
        files["eval.npy"] = _save_npy(root, "eval.npy", eval_arr)
    if plans is not None:
        files["plans.npy"] = _save_npy(root, "plans.npy", plans)
    return {
        "kind": "natural",
        "train": train.shape[0] if rec_train is None else rec_train,
        "span": train.shape[1] - 1,
        "vocab": int(groups.shape[0]),
        "files": files,
    }


def _ref_first_mask(rows: np.ndarray) -> np.ndarray:
    M, L = rows.shape
    T = L - 1
    out = np.zeros((M, T), dtype=np.bool_)
    for i in range(M):
        seen = set()
        for j in range(T):
            seen.add(int(rows[i, j]))
            out[i, j] = int(rows[i, j + 1]) not in seen
    return out


class _DummyLM(nn.Module):
    def __init__(self, vocab: int, *, out_dtype: torch.dtype = torch.float32, bad_value: float | None = None):
        super().__init__()
        self.vocab = vocab
        self.out_dtype = out_dtype
        self.bad_value = bad_value
        self.seen_batches: List[int] = []
        self.seen_last_flags: List[bool] = []
        self.saw_grad_enabled: List[bool] = []
        self.saw_cpu_autocast: List[bool] = []
        # Deterministic lookup table: token -> logits over vocab
        rng = np.random.default_rng(12345)
        table = rng.normal(0.0, 1.2, size=(vocab, vocab)).astype(np.float32)
        self.register_buffer("table", torch.from_numpy(table))

    def forward(self, x: torch.Tensor, last: bool = False) -> Dict[str, torch.Tensor]:
        self.seen_batches.append(int(x.shape[0]))
        self.seen_last_flags.append(bool(last))
        self.saw_grad_enabled.append(bool(torch.is_grad_enabled()))
        self.saw_cpu_autocast.append(bool(torch.is_autocast_cpu_enabled()))
        B, T = x.shape
        pos_bias = torch.arange(T, device=x.device, dtype=torch.float32).view(1, T, 1) * 0.15
        logits = self.table[x] + pos_bias
        if self.bad_value is not None:
            logits = logits.clone()
            logits[0, 0, 0] = self.bad_value
        if last:
            logits = logits[:, -1, :]
        return {"logits": logits.to(dtype=self.out_dtype)}


def test_base_and_plan_shuffle_slice_hashes_padding_and_zero_target(tmp_path: Path):
    vocab, span = 12, 4
    # Token 0 is marked as low-frequency (bucket 2) to verify 0 is a valid target & counted in tail
    groups = np.array([2, 0, 1, 2, 3, 0, 1, 2, 0, 1, 4, 0], dtype=np.int32)

    # 1) Ordinary corpus (dose='base'): N == rec['train'] == 7, no plans.npy
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    train_base = np.array(
        [
            [1, 0, 2, 0, 3],
            [0, 1, 0, 4, 5],
            [6, 7, 8, 9, 0],
            [2, 2, 0, 10, 11],
            [3, 4, 5, 6, 7],
            [8, 9, 10, 11, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint16,
    )
    dev_arr = np.array(
        [
            [1, 0, 1, 3, 0],
            [2, 2, 2, 2, 2],
            [4, 5, 4, 6, 7],
            [0, 3, 0, 3, 10],
        ],
        dtype=np.uint16,
    )
    rec_base = _make_dataset(base_dir, train=train_base, groups=groups, dev=dev_arr)

    c_full = {
        "dose": "base",
        "batch": 3,
        "seed": 17,
        "epochs": 1,
        "task_config": {"split": "dev", "rows": 0, "validation": 0, "curve_rows": 2},
    }
    d_full = tasks(c_full, base_dir, rec_base, device="cpu")

    perm_full = np.random.default_rng(700000 + 17).permutation(7)
    host_full = np.ascontiguousarray(train_base[perm_full], dtype=np.uint16)
    assert d_full["stream"] == hashlib.sha256(host_full.tobytes(order="C")).hexdigest()
    assert d_full["post"] == hashlib.sha256(dev_arr.tobytes(order="C")).hexdigest()
    assert d_full["steps"] == 3  # ceil(7/3)
    assert d_full["x"].shape == (3, 3, 4) and d_full["x"].dtype == torch.int64
    assert d_full["y"].shape == (3, 3, 4) and d_full["y"].dtype == torch.int64
    # Last batch has 1 real row and 2 padded rows
    assert np.array_equal(d_full["counts"], np.array([12, 12, 4], dtype=np.int64))
    assert torch.equal(d_full["x"][2, 1:], torch.zeros((2, 4), dtype=torch.int64))
    assert torch.equal(d_full["y"][2, 1:], torch.full((2, 4), -100, dtype=torch.int64))
    # Real target 0 is preserved as 0 (not -100)
    real_y = d_full["y"].reshape(-1, 4)[:7].numpy()
    assert np.array_equal(real_y, host_full[:, 1:].astype(np.int64))
    assert (real_y == 0).any()

    # Exact cumulative tail_count (groups >= 2)
    is_tail_v = groups >= 2
    step_tails = [
        int(is_tail_v[host_full[0:3, 1:]].sum()),
        int(is_tail_v[host_full[3:6, 1:]].sum()),
        int(is_tail_v[host_full[6:7, 1:]].sum()),
    ]
    assert np.array_equal(d_full["tail_count"], np.cumsum(step_tails, dtype=np.int64))

    # Validation & curve shapes
    assert d_full["tests"]["tail"][0].shape == (4, 4)
    assert d_full["tests"]["curve"][0].shape == (2, 4)

    # Slicing rows=5 takes strict prefix of the SAME permutation over rec['train']=7
    c_sub = {
        "dose": "base",
        "batch": 3,
        "seed": 17,
        "epochs": 1,
        "task_config": {"split": "dev", "rows": 5, "validation": 3, "curve_rows": 10},
    }
    d_sub = tasks(c_sub, base_dir, rec_base, device="cpu")
    host_sub = np.ascontiguousarray(train_base[perm_full[:5]], dtype=np.uint16)
    assert d_sub["stream"] == hashlib.sha256(host_sub.tobytes(order="C")).hexdigest()
    assert d_sub["post"] == hashlib.sha256(np.ascontiguousarray(dev_arr[:3]).tobytes(order="C")).hexdigest()
    assert d_sub["steps"] == 2
    assert np.array_equal(d_sub["counts"], np.array([12, 8], dtype=np.int64))
    # curve_rows=10 > validation=3 -> clamped to 3
    assert d_sub["tests"]["tail"][0].shape == (3, 4)
    assert d_sub["tests"]["curve"][0].shape == (3, 4)

    # 2) Topic-rotation corpus (dose='1'): N=10 > rec['train']=6, mapped via plans.npy
    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    rng = np.random.default_rng(99)
    train_bank = rng.integers(0, vocab, size=(10, span + 1), dtype=np.uint16)
    plans = np.array(
        [
            [0, 2, 4, 6, 8, 9],
            [9, 7, 5, 3, 1, 0],
        ],
        dtype=np.int32,
    )
    rec_plan = _make_dataset(
        plan_dir, train=train_bank, groups=groups, eval_arr=dev_arr, plans=plans, rec_train=6
    )

    c_plan = {
        "dose": "1",
        "batch": 2,
        "seed": 999,  # ignored because explicit data_seed is provided
        "epochs": 1,
        "task_config": {"split": "eval", "rows": 5, "validation": 2, "curve_rows": 1, "data_seed": 42},
    }
    d_plan = tasks(c_plan, plan_dir, rec_plan, device="cpu")
    perm_plan = np.random.default_rng(42).permutation(6)
    expected_ids = plans[1][perm_plan[:5]]
    expected_host = np.ascontiguousarray(train_bank[expected_ids], dtype=np.uint16)
    assert d_plan["stream"] == hashlib.sha256(expected_host.tobytes(order="C")).hexdigest()
    assert d_plan["post"] == hashlib.sha256(np.ascontiguousarray(dev_arr[:2]).tobytes(order="C")).hexdigest()
    assert d_plan["steps"] == 3
    assert np.array_equal(d_plan["counts"], np.array([8, 8, 4], dtype=np.int64))
    assert np.array_equal(
        d_plan["x"].reshape(-1, span)[:5].numpy(),
        expected_host[:, :-1].astype(np.int64),
    )
    assert np.array_equal(
        d_plan["y"].reshape(-1, span)[:5].numpy(),
        expected_host[:, 1:].astype(np.int64),
    )


def test_no_eval_split_leakage(tmp_path: Path):
    vocab, span = 8, 3
    train = np.arange(16, dtype=np.uint16).reshape(4, 4) % vocab
    groups = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8)
    dev = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.uint16)
    eval_arr = np.array([[7, 6, 5, 4], [3, 2, 1, 0]], dtype=np.uint16)

    # Split='dev' must NOT read eval.npy (even if eval.npy is corrupted & hash mismatches)
    d1 = tmp_path / "only_dev"
    d1.mkdir()
    rec1 = _make_dataset(d1, train=train, groups=groups, dev=dev)
    (d1 / "eval.npy").write_bytes(b"corrupted-eval-file")
    rec1["files"]["eval.npy"] = "0" * 64
    rec1["files"]["plans.npy"] = "f" * 64  # unused for dose='base'
    out1 = tasks({"dose": "base", "batch": 2, "seed": 1, "task_config": {"split": "dev"}}, d1, rec1, device="cpu")
    assert out1["post"] == hashlib.sha256(dev.tobytes(order="C")).hexdigest()

    # Split='eval' must NOT read dev.npy (even if dev.npy is missing on disk)
    d2 = tmp_path / "only_eval"
    d2.mkdir()
    rec2 = _make_dataset(d2, train=train, groups=groups, eval_arr=eval_arr)
    rec2["files"]["dev.npy"] = "a" * 64
    out2 = tasks({"dose": "base", "batch": 2, "seed": 1, "task_config": {"split": "eval"}}, d2, rec2, device="cpu")
    assert out2["post"] == hashlib.sha256(eval_arr.tobytes(order="C")).hexdigest()


def test_first_mask_within_row_only_and_reference():
    # Explicit hand-checked rows (including token 0 and cross-row independence)
    rows = np.array(
        [
            [0, 0, 1, 0, 1, 2],  # [F, T, F, F, T]
            [5, 7, 5, 7, 9, 0],  # [T, F, F, T, T] -> 0 was in row 0, still first in row 1!
            [3, 3, 3, 3, 3, 3],  # [F, F, F, F, F]
            [2, 1, 0, 5, 7, 9],  # [T, T, T, T, T] -> all seen in earlier rows, all first here!
        ],
        dtype=np.uint16,
    )
    expected = np.array(
        [
            [False, True, False, False, True],
            [True, False, False, True, True],
            [False, False, False, False, False],
            [True, True, True, True, True],
        ],
        dtype=np.bool_,
    )
    got = first_mask(rows, vocab=10)
    assert got.dtype == np.bool_ and got.shape == (4, 5)
    assert np.array_equal(got, expected)

    # T = 1 edge case
    rows_t1 = np.array([[4, 4], [4, 2], [0, 0], [0, 1]], dtype=np.int64)
    assert np.array_equal(
        first_mask(rows_t1, vocab=6),
        np.array([[False], [True], [False], [True]], dtype=np.bool_),
    )

    # Randomized comparison against naive double-loop reference (including non-contiguous view)
    rng = np.random.default_rng(2026)
    rand_rows = rng.integers(0, 17, size=(25, 30), dtype=np.int32)[:, ::2]
    assert np.array_equal(first_mask(rand_rows, vocab=17), _ref_first_mask(rand_rows))


def test_schedule_rules():
    c = {"task": "natural"}
    expected = {
        1: ({1}, {1: ("tail",)}),
        2: ({1, 2}, {1: ("curve",), 2: ("tail",)}),
        3: ({1, 3}, {1: ("curve",), 2: ("curve",), 3: ("tail",)}),
        4: ({2, 4}, {1: ("curve",), 2: ("curve",), 3: ("curve",), 4: ("tail",)}),
        10: ({5, 10}, {2: ("curve",), 5: ("curve",), 7: ("curve",), 10: ("tail",)}),
        100: ({50, 100}, {25: ("curve",), 50: ("curve",), 75: ("curve",), 100: ("tail",)}),
    }
    for n, (exp_marks, exp_tests) in expected.items():
        marks, sched_tests = schedule(c, {"steps": n})
        assert marks == exp_marks
        assert sched_tests == exp_tests


def test_evaluate_cpu_dummy_model_metrics_and_empty_slices(tmp_path: Path):
    vocab, span = 10, 4
    # groups: 0,1 head (<2); 2,3 tail (>=2). Tokens 0,5,8,9 are tail; 1,2,3,4,6,7 are head.
    groups = np.array([2, 0, 1, 0, 1, 3, 0, 1, 2, 4], dtype=np.int32)
    train = np.array([[1, 2, 3, 4, 5], [0, 5, 8, 9, 1]], dtype=np.uint16)
    # 5 validation rows -> with batch=2 tests 3 batches of sizes [2, 2, 1]
    dev = np.array(
        [
            [1, 0, 1, 0, 5],  # y=[0(TF), 1(HS), 0(TS), 5(TF)]
            [5, 5, 5, 5, 5],  # y=[5(TS), 5(TS), 5(TS), 5(TS)]
            [2, 3, 4, 6, 7],  # all head, all first
            [8, 9, 8, 9, 0],  # y=[9(TF), 8(TS), 9(TS), 0(TF)]
            [1, 1, 2, 2, 1],  # y=[1(HS), 2(HF), 2(HS), 1(HS)]
        ],
        dtype=np.uint16,
    )
    rec = _make_dataset(tmp_path, train=train, groups=groups, dev=dev)
    c = {
        "dose": "base",
        "batch": 2,
        "seed": 3,
        "bf16": True,  # CPU must NOT enable autocast!
        "task_config": {"split": "dev", "validation": 0, "curve_rows": 2},
    }
    d = tasks(c, tmp_path, rec, device="cpu")

    # Use float16 output from dummy model to confirm evaluate casts logits to float32 before CE
    model = _DummyLM(vocab, out_dtype=torch.float16)
    model.train()
    brief, raw = evaluate(model, d, "tail", c, short=False)
    assert model.training is True  # training mode restored
    assert model.seen_batches == [2, 2, 1]
    assert model.seen_last_flags == [False, False, False]
    assert all(not g for g in model.saw_grad_enabled)
    assert all(not ac for ac in model.saw_cpu_autocast)

    # short=True is ignored and matches short=False
    brief_s, raw_s = evaluate(model, d, "tail", c, short=True)
    assert brief == brief_s
    assert np.array_equal(raw["loss"], raw_s["loss"])
    assert np.array_equal(raw["pred"], raw_s["pred"])

    # Exact raw schema & dtypes (no V-dimensional outputs)
    assert set(raw.keys()) == {"loss", "pred"}
    assert raw["loss"].dtype == np.float32 and raw["loss"].shape == (5, 4)
    assert raw["pred"].dtype == np.uint16 and raw["pred"].shape == (5, 4)

    # Independent reference computation
    with torch.no_grad():
        ref_logits = model(d["tests"]["tail"][0], last=False)["logits"].float()
        ref_loss = F.cross_entropy(
            ref_logits.reshape(-1, vocab),
            d["tests"]["tail"][1].reshape(-1),
            reduction="none",
        ).reshape(5, 4).numpy()
        ref_pred = ref_logits.argmax(dim=-1).numpy().astype(np.uint16)

    np.testing.assert_allclose(raw["loss"], ref_loss, rtol=1e-6, atol=1e-6)
    assert np.array_equal(raw["pred"], ref_pred)

    y_np = dev[:, 1:].astype(np.int64)
    fm = _ref_first_mask(dev)
    tm = groups[y_np] >= 2
    l64 = ref_loss.astype(np.float64)

    exp_keys = {
        "nll", "acc", "tail_nll", "first_nll", "tail_first_nll", "tail_seen_nll",
        "n", "tail_n", "first_n", "tail_first_n", "tail_seen_n",
    }
    assert set(brief.keys()) == exp_keys
    for k, v in brief.items():
        assert type(v) in (int, float), f"brief[{k!r}] must be Python int/float, got {type(v)}"

    assert brief["n"] == 20
    assert brief["tail_n"] == int(tm.sum())
    assert brief["first_n"] == int(fm.sum())
    assert brief["tail_first_n"] == int((tm & fm).sum())
    assert brief["tail_seen_n"] == int((tm & ~fm).sum())
    assert brief["tail_n"] == brief["tail_first_n"] + brief["tail_seen_n"]

    assert math.isclose(brief["nll"], float(l64.mean()), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(brief["acc"], float((ref_pred == y_np).mean()), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(brief["tail_nll"], float(l64[tm].mean()), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(brief["first_nll"], float(l64[fm].mean()), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(brief["tail_first_nll"], float(l64[tm & fm].mean()), rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(brief["tail_seen_nll"], float(l64[tm & ~fm].mean()), rel_tol=1e-6, abs_tol=1e-6)

    # Curve split evaluation matches the first curve_rows of tail
    brief_c, raw_c = evaluate(model, d, "curve", c)
    assert raw_c["loss"].shape == (2, 4) and raw_c["pred"].shape == (2, 4)
    assert brief_c["n"] == 8
    assert np.array_equal(raw_c["loss"], raw["loss"][:2])
    assert np.array_equal(raw_c["pred"], raw["pred"][:2])

    # Fallback when first_masks is absent from d
    d_no_fm = {k: v for k, v in d.items() if k != "first_masks"}
    brief_fb, raw_fb = evaluate(model, d_no_fm, "tail", c)
    assert brief_fb == brief
    assert np.array_equal(raw_fb["loss"], raw["loss"])

    # Empty slice handling: 1) no tail tokens at all (row 2 only)
    d_no_tail = {
        "tests": {"tail": (d["tests"]["tail"][0][2:3], d["tests"]["tail"][1][2:3])},
        "groups": groups,
        "vocab": vocab,
    }
    b_nt, _ = evaluate(model, d_no_tail, "tail", c)
    assert b_nt["n"] == 4 and b_nt["first_n"] == 4
    assert b_nt["tail_n"] == 0 and b_nt["tail_nll"] == 0.0
    assert b_nt["tail_first_n"] == 0 and b_nt["tail_first_nll"] == 0.0
    assert b_nt["tail_seen_n"] == 0 and b_nt["tail_seen_nll"] == 0.0

    # Empty slice handling: 2) no first-occurrence tokens at all (row 1: [5,5,5,5,5])
    d_no_first = {
        "tests": {"tail": (d["tests"]["tail"][0][1:2], d["tests"]["tail"][1][1:2])},
        "groups": groups,
        "vocab": vocab,
    }
    b_nf, _ = evaluate(model, d_no_first, "tail", c)
    assert b_nf["n"] == 4 and b_nf["tail_n"] == 4 and b_nf["tail_seen_n"] == 4
    assert b_nf["first_n"] == 0 and b_nf["first_nll"] == 0.0
    assert b_nf["tail_first_n"] == 0 and b_nf["tail_first_nll"] == 0.0


def test_invalid_arguments_and_integrity_checks(tmp_path: Path):
    vocab, span = 8, 3
    train = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [1, 2, 3, 4]], dtype=np.uint16)
    dev = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.uint16)
    groups = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
    plans = np.array([[0, 2], [2, 1]], dtype=np.int32)

    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    rec = _make_dataset(valid_dir, train=train, groups=groups, dev=dev)
    base_c = {"dose": "base", "batch": 2, "seed": 0, "epochs": 1, "task_config": {"split": "dev"}}

    # Bad manifest / root / config types & values
    _assert_raises(TypeError, tasks, base_c, str(valid_dir), rec, "cpu")
    _assert_raises(ValueError, tasks, base_c, valid_dir, {**rec, "kind": "books"}, "cpu")
    _assert_raises(ValueError, tasks, base_c, valid_dir, {**rec, "vocab": 65537}, "cpu")
    _assert_raises(TypeError, tasks, base_c, valid_dir, {**rec, "span": True}, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "epochs": 2}, valid_dir, rec, "cpu")
    _assert_raises(TypeError, tasks, {**base_c, "epochs": True}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "batch": 0}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "dose": "-1"}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "dose": "abc"}, valid_dir, rec, "cpu")
    _assert_raises(TypeError, tasks, {**base_c, "dose": 0}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "task_config": {"split": "test"}}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "task_config": {"rows": 4}}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "task_config": {"validation": 3}}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {**base_c, "task_config": {"curve_rows": 0}}, valid_dir, rec, "cpu")
    _assert_raises(ValueError, tasks, {"dose": "base", "batch": 2, "task_config": {}}, valid_dir, rec, "cpu")
    _assert_raises(TypeError, tasks, {**base_c, "task_config": {"data_seed": False}}, valid_dir, rec, "cpu")

    # SHA256 mismatch
    bad_sha_rec = {**rec, "files": {**rec["files"], "train.npy": "0" * 64}}
    _assert_raises(ValueError, tasks, base_c, valid_dir, bad_sha_rec, "cpu")

    # rec['train'] != N for dose='base'
    _assert_raises(ValueError, tasks, base_c, valid_dir, {**rec, "train": 2}, "cpu")

    # Wrong train dtype (int32 instead of uint16)
    bad_dt_dir = tmp_path / "bad_dtype"
    bad_dt_dir.mkdir()
    rec_dt = _make_dataset(bad_dt_dir, train=train.astype(np.int32), groups=groups, dev=dev)
    _assert_raises(ValueError, tasks, base_c, bad_dt_dir, rec_dt, "cpu")

    # Out-of-range token >= vocab
    bad_tok_dir = tmp_path / "bad_tok"
    bad_tok_dir.mkdir()
    bad_train = train.copy()
    bad_train[0, 0] = vocab
    rec_tok = _make_dataset(bad_tok_dir, train=bad_train, groups=groups, dev=dev)
    _assert_raises(ValueError, tasks, base_c, bad_tok_dir, rec_tok, "cpu")

    # Negative groups
    bad_grp_dir = tmp_path / "bad_grp"
    bad_grp_dir.mkdir()
    rec_grp = _make_dataset(bad_grp_dir, train=train, groups=np.array([-1, 0, 1, 2, 0, 1, 2, 3], dtype=np.int32), dev=dev)
    _assert_raises(ValueError, tasks, base_c, bad_grp_dir, rec_grp, "cpu")

    # Duplicate indices in plans.npy
    dup_plan_dir = tmp_path / "dup_plan"
    dup_plan_dir.mkdir()
    dup_plans = np.array([[1, 1]], dtype=np.int32)
    rec_dup = _make_dataset(dup_plan_dir, train=train, groups=groups, dev=dev, plans=dup_plans, rec_train=2)
    _assert_raises(ValueError, tasks, {**base_c, "dose": "0"}, dup_plan_dir, rec_dup, "cpu")

    # Out-of-range plan index & out-of-range dose case
    oob_plan_dir = tmp_path / "oob_plan"
    oob_plan_dir.mkdir()
    rec_oob = _make_dataset(oob_plan_dir, train=train, groups=groups, dev=dev, plans=np.array([[0, 3]], dtype=np.int32), rec_train=2)
    _assert_raises(ValueError, tasks, {**base_c, "dose": "0"}, oob_plan_dir, rec_oob, "cpu")

    ok_plan_dir = tmp_path / "ok_plan"
    ok_plan_dir.mkdir()
    rec_okp = _make_dataset(ok_plan_dir, train=train, groups=groups, dev=dev, plans=plans, rec_train=2)
    _assert_raises(ValueError, tasks, {**base_c, "dose": "2"}, ok_plan_dir, rec_okp, "cpu")

    # first_mask invalid inputs
    _assert_raises(TypeError, first_mask, [[0, 1]], 4)
    _assert_raises(ValueError, first_mask, np.array([0, 1], dtype=np.uint16), 4)
    _assert_raises(ValueError, first_mask, np.empty((0, 3), dtype=np.uint16), 4)
    _assert_raises(ValueError, first_mask, np.array([[0]], dtype=np.uint16), 4)
    _assert_raises(ValueError, first_mask, np.array([[0.0, 1.0]], dtype=np.float32), 4)
    _assert_raises(ValueError, first_mask, np.array([[True, False]], dtype=np.bool_), 4)
    _assert_raises(ValueError, first_mask, np.array([[-1, 0]], dtype=np.int32), 4)
    _assert_raises(ValueError, first_mask, np.array([[0, 4]], dtype=np.uint16), 4)
    _assert_raises(TypeError, first_mask, np.array([[0, 1]], dtype=np.uint16), True)

    # schedule invalid inputs
    _assert_raises(ValueError, schedule, {}, {})
    _assert_raises(ValueError, schedule, {}, {"steps": 0})
    _assert_raises(TypeError, schedule, {}, {"steps": True})

    # evaluate invalid inputs (unknown key, empty split, non-finite logits, non-bool bf16)
    d = tasks(base_c, valid_dir, rec, device="cpu")
    m_ok = _DummyLM(vocab)
    _assert_raises(ValueError, evaluate, m_ok, d, "missing", base_c)
    _assert_raises(TypeError, evaluate, m_ok, d, "tail", {**base_c, "bf16": 1})
    d_empty = {
        **d,
        "tests": {"tail": (torch.empty((0, span), dtype=torch.int64), torch.empty((0, span), dtype=torch.int64))},
    }
    _assert_raises(ValueError, evaluate, m_ok, d_empty, "tail", base_c)
    _assert_raises(ValueError, evaluate, _DummyLM(vocab, bad_value=float("nan")), d, "tail", base_c)
    _assert_raises(ValueError, evaluate, _DummyLM(vocab, bad_value=float("inf")), d, "tail", base_c)
    _assert_raises(ValueError, evaluate, _DummyLM(vocab + 1), d, "tail", base_c)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "t1").mkdir()
        test_base_and_plan_shuffle_slice_hashes_padding_and_zero_target(p / "t1")
        (p / "t2").mkdir()
        test_no_eval_split_leakage(p / "t2")
        test_first_mask_within_row_only_and_reference()
        test_schedule_rules()
        (p / "t5").mkdir()
        test_evaluate_cpu_dummy_model_metrics_and_empty_slices(p / "t5")
        (p / "t6").mkdir()
        test_invalid_arguments_and_integrity_checks(p / "t6")
    print("All real_data tests passed.")
