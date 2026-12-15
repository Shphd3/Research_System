"""Evaluate the same ordered A0 held-out sequences and SAE frequency weights."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from dense_sae.checkpoint import _atomic_json_dump
from moe_baseline.train import digest


EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
EVAL = EXPERIMENTS / "20261109_atom_concentration_regularizer/data/EVAL_tokens.npy"
BINS = EXPERIMENTS / "20261110_a5_gain_checks/data/EVAL_bin_weights.npy"
UNIGRAM = EXPERIMENTS / "1118_narrow_expert_train/1118-training-unigram.npz"
EVAL_SHA = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"
BINS_SHA = "3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99"
UNIGRAM_SHA = "1e60933caaac4df5a599e4e14e616fdb095d0df88d54716fac216c39d8fa0a6a"
LENGTH = 2_048
SEQUENCES = 1_024
REFERENCES = {
    500_000_000: EXPERIMENTS / "1127_qwen_hd4_oracle/references/A0/eval_001908.json",
    1_000_000_000: EXPERIMENTS / "1125_sd_moe/runs-14-2x2/A0/eval_003816.json",
    3_000_000_000: EXPERIMENTS / "1125_sd_moe/runs-14-2x2/A0/eval_011446.json",
}
FIRST_REFERENCE_POSITION_SHA = "52df95740bfa307336b607d696fcc9fe3a30039dfc5a1b9918b5bf0dcb569911"


def verify_heldout():
    for path, expected in [(EVAL, EVAL_SHA), (BINS, BINS_SHA), (UNIGRAM, UNIGRAM_SHA)]:
        if digest(path) != expected:
            raise RuntimeError(f"Held-out input SHA-256 mismatch: {path}")
    return {"tokens": str(EVAL), "tokens_sha256": EVAL_SHA, "bins": str(BINS), "bins_sha256": BINS_SHA,
            "unigram": str(UNIGRAM), "unigram_sha256": UNIGRAM_SHA}


def rare_mask(all_tokens):
    with np.load(UNIGRAM) as unigram:
        counts = unigram["counts"]
    ids = np.lexsort((np.arange(len(counts)), -counts))
    event_midpoint = (np.cumsum(counts[ids]) - .5 * counts[ids]) / counts.sum()
    rare = np.zeros(len(ids), dtype=bool)
    rare[ids] = event_midpoint >= .80
    result = rare[all_tokens[1:]].reshape(SEQUENCES, LENGTH)
    assert result.sum() == 428_104
    return result


def paired_report(values, tokens, all_tokens, weights, run_dir, step):
    if tokens not in REFERENCES:
        return {}
    denominators = {"overall": np.ones(values.shape, dtype=bool), "rare_word": rare_mask(all_tokens)}
    denominators.update({f"sae_{i}": weights[:, :, i] for i in range(10)})
    draws = np.random.default_rng(17).multinomial(SEQUENCES, np.full(SEQUENCES, 1/SEQUENCES), size=2000)
    draws = draws.astype(np.float64)
    a0 = REFERENCES[tokens]
    refs = {"A0": a0,
            "HD4-Oracle": EXPERIMENTS / f"1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle/{a0.name}",
            "Narrow896": EXPERIMENTS / f"1129_narrow896_shared_fine/runs/formal/{a0.name}"}
    report = {}
    lines = [f"# {tokens:,} tokens 留出评估", "",
             "学生减对照的 NLL，负值表示学生更好。区间按 1,024 条序列配对重抽样 2,000 次。", "",
             "| 对照 | 指标 | 学生 | 对照 | 差值 [95% 区间] |", "|---|---|---:|---:|---:|"]
    for name, path in refs.items():
        meta = json.loads(path.read_text())
        assert meta["tokens"] == tokens and meta["eval_token_sha256"] == EVAL_SHA
        position = path.with_name(path.name.replace("eval_", "positions_").replace(".json", ".npz"))
        sha = digest(position)
        expected = meta.get("position_sha256", meta.get("source_sha256"))
        if expected or name == "A0":
            assert sha == (expected or FIRST_REFERENCE_POSITION_SHA)
        with np.load(position) as src:
            if "seq_ids" in src:
                np.testing.assert_array_equal(src["seq_ids"], np.arange(SEQUENCES))
            baseline = src["loss"].reshape(values.shape).astype(np.float64)
        official = meta["overall"] if "overall" in meta else meta["bands"]["overall"]["nll"]
        np.testing.assert_allclose(baseline.mean(), official, atol=1e-4, rtol=0)
        comparisons = {}
        for band, weight in denominators.items():
            counts = weight.sum(1, dtype=np.float64)
            ca, cb = [(loss * weight).sum(1, dtype=np.float64) for loss in (values.astype(np.float64), baseline)]
            left, right = ca.sum()/counts.sum(), cb.sum()/counts.sum()
            low, high = np.quantile((draws @ (ca-cb))/(draws @ counts), [.025, .975])
            comparisons[band] = dict(candidate=left, reference=right, delta=left-right, ci95=[low, high])
            lines.append(f"| {name} | {band} | {left:.4f} | {right:.4f} | {left-right:+.4f} [{low:+.4f}, {high:+.4f}] |")
        report[name] = dict(reference=str(position), sha256=sha, comparisons=comparisons)
    for path in (run_dir/f"progress_{step:06d}.md", run_dir/"progress_report.md"):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines)+"\n")
        tmp.replace(path)
    return report


def last_jsonl_row(path):
    with path.open("rb") as source:
        size = source.seek(0, 2)
        length = min(64 * 1024, size)
        source.seek(size - length)
        rows = source.read().splitlines()
    if not rows:
        raise RuntimeError(f"No progress rows in {path}")
    return json.loads(rows[-1])


@torch.no_grad()
def evaluate_heldout(model, run_dir, step, tokens_seen, rank, world, device):
    was_training = model.training
    model.eval()
    before = [block.moe.load_bias.clone() for block in model.blocks]
    all_tokens = np.load(EVAL, mmap_mode="r")
    assert all_tokens.shape == (SEQUENCES * LENGTH + 1,)
    local_sequences = SEQUENCES // world
    ids = np.arange(rank * local_sequences, (rank + 1) * local_sequences)
    losses = torch.empty((local_sequences, LENGTH), device=device, dtype=torch.float32)
    for start in range(0, local_sequences, 2):
        indices = ids[start:start + 2, None] * LENGTH + np.arange(LENGTH)
        x = torch.as_tensor(all_tokens[indices], device=device, dtype=torch.long)
        y = torch.as_tensor(all_tokens[indices + 1], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, hidden = model.forward_features(x)
            chunks = [F.cross_entropy(F.linear(a, model.output_weight).float(), b, reduction="none")
                      for a, b in zip(hidden.flatten(0, 1).split(128), y.flatten().split(128))]
        losses[start:start + 2] = torch.cat(chunks).reshape_as(y)
    assert all(torch.equal(value, block.moe.load_bias) for value, block in zip(before, model.blocks))
    model.train(was_training)
    gathered = torch.empty((SEQUENCES, LENGTH), device=device, dtype=torch.float32)
    dist.all_gather_into_tensor(gathered, losses)
    if rank != 0:
        return
    values = gathered.cpu().numpy()
    assert np.isfinite(values).all()
    position_file = run_dir / f"positions_{step:06d}.npz"
    temporary = position_file.with_suffix(".npz.tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, seq_ids=np.arange(SEQUENCES), loss=values)
    temporary.replace(position_file)
    weights = np.load(BINS, mmap_mode="r").reshape(SEQUENCES, LENGTH, 10)
    sums = weights.sum(axis=(0, 1), dtype=np.int64)
    weighted = np.einsum("ij,ijk->k", values.astype(np.float64), weights, optimize=True)
    bands = {"overall": dict(nll=float(values.mean(dtype=np.float64)), weight=values.size)}
    rare = rare_mask(all_tokens)
    bands["rare_word"] = dict(nll=float(values[rare].mean(dtype=np.float64)), weight=int(rare.sum()))
    for name, group in {"low": slice(0, 3), "mid": slice(3, 7), "high": slice(7, 10)}.items():
        bands[name] = dict(nll=float(weighted[group].sum() / sums[group].sum()), weight=int(sums[group].sum()))
    for index in range(10):
        bands[str(index)] = dict(nll=float(weighted[index] / sums[index]), weight=int(sums[index]))
    receipt = dict(step=step, tokens=tokens_seen, eval_token_sha256=EVAL_SHA,
                   eval_weights_sha256=BINS_SHA, positions=values.size, bands=bands,
                   position_file=str(position_file), position_sha256=digest(position_file),
                   loss_dtype=str(values.dtype), bias_unchanged=True,
                   paired=paired_report(values, tokens_seen, all_tokens, weights, run_dir, step))
    _atomic_json_dump(receipt, run_dir / f"eval_{step:06d}.json")
    print("HELDOUT", json.dumps(dict(tokens=tokens_seen, bands=bands)), flush=True)
