"""Natural-text and topic-rotation dataset adapter for 1217_unet_moe."""
from __future__ import annotations

import contextlib
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["tasks", "first_mask", "schedule", "evaluate"]

_SPLIT_CHOICES = frozenset({"dev", "eval"})
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)
_MAX_UINT16_VOCAB = 65536


def _check_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _disable_autocast(device: torch.device):
    device_type = device.type
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if device_type in _AUTOCAST_DEVICE_TYPES:
            return torch.amp.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    if device_type == "cpu":
        return torch.cpu.amp.autocast(enabled=False)
    return contextlib.nullcontext()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_and_load_npy(root: Path, files: Dict[str, Any], filename: str) -> np.ndarray:
    if filename not in files:
        raise ValueError(f"Manifest rec['files'] missing required entry {filename!r}")
    expected = files[filename]
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or not all(ch in _HEX_CHARS for ch in expected)
    ):
        raise ValueError(
            f"Manifest SHA256 for {filename!r} must be a 64-char hex string, got {expected!r}"
        )
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    actual = _file_sha256(path)
    if actual != expected.lower():
        raise ValueError(
            f"SHA256 mismatch for {filename!r}: expected {expected.lower()}, got {actual}"
        )
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"Expected ndarray in {filename!r}, got {type(arr).__name__}")
    return arr


def _validate_uint16_rows(arr: np.ndarray, name: str, span: int, vocab: int) -> None:
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [N, span+1], got shape {arr.shape}")
    if arr.dtype != np.uint16:
        raise ValueError(f"{name} must have dtype uint16, got {arr.dtype}")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must have at least 1 row, got shape {arr.shape}")
    if arr.shape[1] != span + 1:
        raise ValueError(
            f"{name} width ({arr.shape[1]}) must equal span + 1 ({span + 1})"
        )
    if int(arr.max()) >= vocab:
        raise ValueError(
            f"{name} contains token id {int(arr.max())} >= vocab ({vocab})"
        )


def first_mask(rows: np.ndarray, vocab: int) -> np.ndarray:
    """Return [M, T] bool mask: True iff rows[i, j+1] has not appeared in rows[i, 0..j]."""
    if not isinstance(rows, np.ndarray):
        raise TypeError(f"rows must be a numpy.ndarray, got {type(rows).__name__}")
    if rows.ndim != 2:
        raise ValueError(f"rows must be 2D [M, T+1], got shape {rows.shape}")
    if not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"rows must have an integer dtype, got {rows.dtype}")
    vocab_v = _check_int(vocab, "vocab", min_value=1)
    M, L = rows.shape
    if M < 1 or L < 2:
        raise ValueError(f"rows must have M >= 1 and T+1 >= 2, got shape {rows.shape}")
    if int(rows.min()) < 0 or int(rows.max()) >= vocab_v:
        raise ValueError(
            f"rows token ids must be in [0, {vocab_v}), got [{int(rows.min())}, {int(rows.max())}]"
        )

    T = L - 1
    out = np.empty((M, T), dtype=np.bool_)
    # Keep per-chunk scratch memory bounded (~16 MB) independent of M and vocab.
    chunk_rows = max(1, min(M, 2_000_000 // L))
    for start in range(0, M, chunk_rows):
        end = min(start + chunk_rows, M)
        chunk = np.ascontiguousarray(rows[start:end])
        c_len = end - start
        order = np.argsort(chunk, axis=1, kind="stable")
        sorted_toks = np.take_along_axis(chunk, order, axis=1)
        is_first_sorted = np.empty((c_len, L), dtype=np.bool_)
        is_first_sorted[:, 0] = True
        is_first_sorted[:, 1:] = sorted_toks[:, 1:] != sorted_toks[:, :-1]
        is_first = np.empty((c_len, L), dtype=np.bool_)
        is_first[np.arange(c_len)[:, None], order] = is_first_sorted
        out[start:end] = is_first[:, 1:]
    return out


def tasks(
    c: Dict[str, Any],
    root: Path,
    rec: Dict[str, Any],
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:
    """Load, verify, shuffle/index, batch, and package natural-text training & eval tensors."""
    if not isinstance(c, dict):
        raise TypeError(f"c must be a dict, got {type(c).__name__}")
    if not isinstance(root, Path):
        raise TypeError(f"root must be a pathlib.Path, got {type(root).__name__}")
    if not isinstance(rec, dict):
        raise TypeError(f"rec must be a dict, got {type(rec).__name__}")
    if not isinstance(device, (str, torch.device)):
        raise TypeError(
            f"device must be a str or torch.device, got {type(device).__name__}"
        )
    dev = torch.device(device)

    # Validate manifest
    if rec.get("kind") != "natural":
        raise ValueError(f"rec['kind'] must be 'natural', got {rec.get('kind')!r}")
    rec_train = _check_int(rec.get("train"), "rec['train']", min_value=1)
    span = _check_int(rec.get("span"), "rec['span']", min_value=1)
    vocab = _check_int(rec.get("vocab"), "rec['vocab']", min_value=1)
    if vocab > _MAX_UINT16_VOCAB:
        raise ValueError(f"rec['vocab'] ({vocab}) exceeds uint16 capacity ({_MAX_UINT16_VOCAB})")
    files = rec.get("files")
    if not isinstance(files, dict):
        raise TypeError(f"rec['files'] must be a dict, got {type(files).__name__}")

    # Validate run config
    epochs = _check_int(c.get("epochs", 1), "c['epochs']", min_value=1)
    if epochs != 1:
        raise ValueError(f"c['epochs'] must be 1 for natural data, got {epochs}")
    batch = _check_int(c.get("batch"), "c['batch']", min_value=1)

    dose = c.get("dose")
    if not isinstance(dose, str):
        raise TypeError(f"c['dose'] must be a str, got {type(dose).__name__}")
    case_idx: int | None = None
    if dose != "base":
        if not (dose.isascii() and dose.isdigit()):
            raise ValueError(
                f"c['dose'] must be 'base' or a non-negative decimal string, got {dose!r}"
            )
        case_idx = int(dose)

    tc = c.get("task_config", {})
    if not isinstance(tc, dict):
        raise TypeError(f"c['task_config'] must be a dict, got {type(tc).__name__}")

    split = tc.get("split", "dev")
    if not isinstance(split, str):
        raise TypeError(f"task_config['split'] must be a str, got {type(split).__name__}")
    if split not in _SPLIT_CHOICES:
        raise ValueError(
            f"task_config['split'] must be one of {sorted(_SPLIT_CHOICES)}, got {split!r}"
        )

    rows_cfg = _check_int(tc.get("rows", 0), "task_config['rows']", min_value=0)
    if rows_cfg > rec_train:
        raise ValueError(
            f"task_config['rows'] ({rows_cfg}) exceeds rec['train'] ({rec_train})"
        )
    n_rows = rec_train if rows_cfg == 0 else rows_cfg

    val_cfg = _check_int(tc.get("validation", 0), "task_config['validation']", min_value=0)
    curve_rows = _check_int(tc.get("curve_rows", 256), "task_config['curve_rows']", min_value=1)

    if "data_seed" in tc and tc["data_seed"] is not None:
        rng_seed = _check_int(tc["data_seed"], "task_config['data_seed']", min_value=0)
    else:
        if "seed" not in c:
            raise ValueError("c['seed'] is required when task_config['data_seed'] is not set")
        base_seed = _check_int(c["seed"], "c['seed']", min_value=0)
        rng_seed = 700000 + base_seed

    # Verify and load required files only (never touch unused split or unused plans.npy)
    train_arr = _verify_and_load_npy(root, files, "train.npy")
    _validate_uint16_rows(train_arr, "train.npy", span, vocab)

    groups = _verify_and_load_npy(root, files, "groups.npy")
    if groups.ndim != 1 or groups.shape != (vocab,):
        raise ValueError(
            f"groups.npy must have shape ({vocab},), got {groups.shape}"
        )
    if not np.issubdtype(groups.dtype, np.integer):
        raise ValueError(f"groups.npy must have an integer dtype, got {groups.dtype}")
    if int(groups.min()) < 0:
        raise ValueError(f"groups.npy must be non-negative, got min {int(groups.min())}")
    is_tail_vocab = groups >= 2

    if dose == "base":
        if train_arr.shape[0] != rec_train:
            raise ValueError(
                f"For dose='base', train.npy rows ({train_arr.shape[0]}) must equal rec['train'] ({rec_train})"
            )
        plan: np.ndarray | None = None
    else:
        plans = _verify_and_load_npy(root, files, "plans.npy")
        if plans.ndim != 2 or plans.shape[0] < 1 or plans.shape[1] != rec_train:
            raise ValueError(
                f"plans.npy must have shape [ncase, {rec_train}] with ncase >= 1, got {plans.shape}"
            )
        if not np.issubdtype(plans.dtype, np.integer):
            raise ValueError(f"plans.npy must have an integer dtype, got {plans.dtype}")
        assert case_idx is not None
        if case_idx < 0 or case_idx >= plans.shape[0]:
            raise ValueError(
                f"c['dose'] index ({case_idx}) out of range for plans.npy with {plans.shape[0]} cases"
            )
        plan = np.ascontiguousarray(plans[case_idx])
        if int(plan.min()) < 0 or int(plan.max()) >= train_arr.shape[0]:
            raise ValueError(
                f"plans.npy row {case_idx} indices must be in [0, {train_arr.shape[0]}), "
                f"got [{int(plan.min())}, {int(plan.max())}]"
            )
        if np.unique(plan).size != plan.size:
            raise ValueError(f"plans.npy row {case_idx} contains duplicate indices")

    split_name = f"{split}.npy"
    split_arr = _verify_and_load_npy(root, files, split_name)
    _validate_uint16_rows(split_arr, split_name, span, vocab)

    n_split = split_arr.shape[0]
    if val_cfg > n_split:
        raise ValueError(
            f"task_config['validation'] ({val_cfg}) exceeds {split_name} rows ({n_split})"
        )
    n_val = n_split if val_cfg == 0 else val_cfg

    # Single permutation over full rec['train'], truncated to rows, then mapped through plan
    perm = np.random.default_rng(rng_seed).permutation(rec_train)
    sel = perm[:n_rows]
    ids = sel if plan is None else plan[sel]

    host = np.ascontiguousarray(train_arr[ids], dtype=np.uint16)
    stream = hashlib.sha256(host.tobytes(order="C")).hexdigest()

    # Batching with zero-padded inputs and -100 padded targets for partial final batch
    steps = math.ceil(n_rows / batch)
    padded_rows = steps * batch
    x_np = np.zeros((padded_rows, span), dtype=np.int64)
    y_np = np.full((padded_rows, span), -100, dtype=np.int64)
    x_np[:n_rows] = host[:, :-1]
    y_np[:n_rows] = host[:, 1:]

    y_batched = y_np.reshape(steps, batch, span)
    counts = (y_batched != -100).sum(axis=(1, 2), dtype=np.int64)

    tail_per_row = np.zeros(padded_rows, dtype=np.int64)
    tail_per_row[:n_rows] = is_tail_vocab[host[:, 1:]].sum(axis=1, dtype=np.int64)
    tail_count = np.cumsum(tail_per_row.reshape(steps, batch).sum(axis=1), dtype=np.int64)

    x_t = torch.as_tensor(x_np.reshape(steps, batch, span), dtype=torch.int64, device=dev)
    y_t = torch.as_tensor(y_batched, dtype=torch.int64, device=dev)

    # Selected validation split only
    val_rows = np.ascontiguousarray(split_arr[:n_val], dtype=np.uint16)
    post = hashlib.sha256(val_rows.tobytes(order="C")).hexdigest()
    n_curve = min(curve_rows, n_val)

    val_x = torch.as_tensor(val_rows[:, :-1].astype(np.int64), dtype=torch.int64, device=dev)
    val_y = torch.as_tensor(val_rows[:, 1:].astype(np.int64), dtype=torch.int64, device=dev)
    val_first = first_mask(val_rows, vocab)

    tests_dict = {
        "tail": (val_x, val_y),
        "curve": (val_x[:n_curve], val_y[:n_curve]),
    }
    first_masks = {
        "tail": val_first,
        "curve": val_first[:n_curve],
    }

    return {
        "x": x_t,
        "y": y_t,
        "counts": counts,
        "stream": stream,
        "post": post,
        "tail_count": tail_count,
        "tests": tests_dict,
        "base": 0,
        "warm": 0,
        "joint": steps,
        "steps": steps,
        "vocab": vocab,
        "groups": groups.copy(),
        "first_masks": first_masks,
    }


def schedule(c: Dict[str, Any], d: Dict[str, Any]) -> Tuple[Set[int], Dict[int, Tuple[str, ...]]]:
    """Return checkpoint marks and evaluation schedule for natural-text runs."""
    if not isinstance(c, dict):
        raise TypeError(f"c must be a dict, got {type(c).__name__}")
    if not isinstance(d, dict):
        raise TypeError(f"d must be a dict, got {type(d).__name__}")
    if "steps" not in d:
        raise ValueError("d must contain 'steps'")
    n = _check_int(d["steps"], "d['steps']", min_value=1)

    marks: Set[int] = {max(1, n // 2), n}
    if c.get("task_config", {}).get("split") == "eval":
        return marks, {n: ("tail",)}
    tests: Dict[int, Tuple[str, ...]] = {}
    for step in (max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4)):
        tests[step] = ("curve",)
    tests[n] = ("tail",)
    return marks, tests


def evaluate(
    m: Any,
    d: Dict[str, Any],
    key: str,
    c: Dict[str, Any],
    short: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate model token-by-token on d['tests'][key], returning (brief, raw)."""
    _ = short
    if not isinstance(d, dict):
        raise TypeError(f"d must be a dict, got {type(d).__name__}")
    if not isinstance(c, dict):
        raise TypeError(f"c must be a dict, got {type(c).__name__}")
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")

    tests = d.get("tests")
    if not isinstance(tests, dict) or key not in tests:
        raise ValueError(f"Unknown evaluation key {key!r}")
    pair = tests[key]
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError(f"d['tests'][{key!r}] must be a (x, y) tuple")
    x_eval, y_eval = pair
    if not isinstance(x_eval, torch.Tensor) or not isinstance(y_eval, torch.Tensor):
        raise TypeError("Evaluation x and y must be torch.Tensor instances")
    if x_eval.ndim != 2 or y_eval.ndim != 2 or x_eval.shape != y_eval.shape:
        raise ValueError(
            f"Evaluation x {tuple(x_eval.shape)} and y {tuple(y_eval.shape)} must be matching 2D tensors"
        )
    if x_eval.dtype != torch.int64 or y_eval.dtype != torch.int64:
        raise ValueError(
            f"Evaluation x ({x_eval.dtype}) and y ({y_eval.dtype}) must have dtype int64"
        )
    if x_eval.device != y_eval.device:
        raise ValueError(
            f"Evaluation x device ({x_eval.device}) must match y device ({y_eval.device})"
        )

    M, T = x_eval.shape
    if M < 1 or T < 1:
        raise ValueError(f"Evaluation split cannot be empty, got shape {(M, T)}")

    groups = d.get("groups")
    if not isinstance(groups, np.ndarray) or groups.ndim != 1:
        raise ValueError("d['groups'] must be a 1D integer numpy.ndarray")
    if not np.issubdtype(groups.dtype, np.integer):
        raise ValueError(f"d['groups'] must have an integer dtype, got {groups.dtype}")
    vocab = int(groups.shape[0])
    if vocab < 1 or vocab > _MAX_UINT16_VOCAB:
        raise ValueError(f"vocab ({vocab}) must be in [1, {_MAX_UINT16_VOCAB}]")
    if int(groups.min()) < 0:
        raise ValueError(f"d['groups'] must be non-negative, got min {int(groups.min())}")
    if "vocab" in d:
        d_vocab = _check_int(d["vocab"], "d['vocab']", min_value=1)
        if d_vocab != vocab:
            raise ValueError(f"d['vocab'] ({d_vocab}) does not match len(d['groups']) ({vocab})")

    batch = _check_int(c.get("batch"), "c['batch']", min_value=1)
    bf16 = c.get("bf16", False)
    if not isinstance(bf16, bool):
        raise TypeError(f"c['bf16'] must be a bool, got {type(bf16).__name__}")

    x_np = x_eval.detach().cpu().numpy()
    y_np = y_eval.detach().cpu().numpy()
    if int(x_np.min()) < 0 or int(x_np.max()) >= vocab:
        raise ValueError(
            f"Evaluation x tokens must be in [0, {vocab}), got [{int(x_np.min())}, {int(x_np.max())}]"
        )
    if int(y_np.min()) < 0 or int(y_np.max()) >= vocab:
        raise ValueError(
            f"Evaluation y tokens must be in [0, {vocab}), got [{int(y_np.min())}, {int(y_np.max())}]"
        )

    fmasks = d.get("first_masks")
    if isinstance(fmasks, dict) and key in fmasks:
        is_first = fmasks[key]
        if (
            not isinstance(is_first, np.ndarray)
            or is_first.dtype != np.bool_
            or is_first.shape != (M, T)
        ):
            raise ValueError(
                f"d['first_masks'][{key!r}] must be a bool ndarray of shape {(M, T)}"
            )
    else:
        if T > 1 and not np.array_equal(x_np[:, 1:], y_np[:, :-1]):
            raise ValueError(
                "Evaluation x/y must be contiguous shifted document rows when first_masks is absent"
            )
        rows = np.concatenate((x_np[:, :1], y_np), axis=1)
        is_first = first_mask(rows, vocab)

    dev = x_eval.device
    use_cuda_bf16 = bf16 and dev.type == "cuda"

    loss_np = np.empty((M, T), dtype=np.float32)
    pred_np = np.empty((M, T), dtype=np.uint16)

    was_training = m.training if isinstance(m, nn.Module) else None
    if was_training is not None:
        m.eval()
    try:
        with torch.no_grad():
            for start in range(0, M, batch):
                end = min(start + batch, M)
                xb = x_eval[start:end]
                yb = y_eval[start:end]
                if use_cuda_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = m(xb, last=False)
                else:
                    out = m(xb, last=False)

                if not isinstance(out, dict) or "logits" not in out:
                    raise TypeError("Model forward must return a dict containing 'logits'")
                logits = out["logits"]
                if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
                    raise TypeError("Model logits must be a floating-point torch.Tensor")
                if logits.device != dev:
                    raise ValueError(
                        f"Model logits device ({logits.device}) must match input device ({dev})"
                    )
                if logits.shape != (end - start, T, vocab):
                    raise ValueError(
                        f"Model logits shape {tuple(logits.shape)} must match {(end - start, T, vocab)}"
                    )

                with _disable_autocast(dev):
                    logits_f = logits.to(dtype=torch.float32)
                    if not torch.isfinite(logits_f).all():
                        raise ValueError("Model logits contain non-finite values")
                    loss_b = F.cross_entropy(
                        logits_f.reshape(-1, vocab),
                        yb.reshape(-1),
                        reduction="none",
                    ).reshape(end - start, T)
                    pred_b = logits_f.argmax(dim=-1)

                loss_np[start:end] = loss_b.detach().cpu().numpy()
                pred_np[start:end] = pred_b.detach().cpu().numpy().astype(np.uint16)
    finally:
        if was_training:
            m.train()

    if not np.isfinite(loss_np).all():
        raise ValueError("Computed evaluation losses contain non-finite values")

    is_tail = groups[y_np] >= 2
    is_tail_first = is_tail & is_first
    is_tail_seen = is_tail & (~is_first)

    loss64 = loss_np.astype(np.float64)

    def _slice_stats(mask: np.ndarray) -> Tuple[int, float]:
        cnt = int(mask.sum())
        if cnt == 0:
            return 0, 0.0
        return cnt, float(loss64[mask].mean())

    n_all = int(loss_np.size)
    nll_all = float(loss64.mean())
    acc_all = float((pred_np.astype(np.int64) == y_np).mean())
    tail_n, tail_nll = _slice_stats(is_tail)
    first_n, first_nll = _slice_stats(is_first)
    tail_first_n, tail_first_nll = _slice_stats(is_tail_first)
    tail_seen_n, tail_seen_nll = _slice_stats(is_tail_seen)

    brief: Dict[str, Any] = {
        "nll": nll_all,
        "acc": acc_all,
        "tail_nll": tail_nll,
        "first_nll": first_nll,
        "tail_first_nll": tail_first_nll,
        "tail_seen_nll": tail_seen_nll,
        "n": n_all,
        "tail_n": tail_n,
        "first_n": first_n,
        "tail_first_n": tail_first_n,
        "tail_seen_n": tail_seen_n,
    }
    raw: Dict[str, np.ndarray] = {
        "loss": loss_np,
        "pred": pred_np,
    }
    return brief, raw
