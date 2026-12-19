"""Replay a true 84-address prefix merge at the final V6 attention read.

s axes are document, method, query, metric. group_counts axes are document,
KV head, group. Both value channels share the grouping and pooling weights.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import build_model, expand_kv
from probe import assert_same, score
from replay import P, T, local_samples, ranking_evidence, tail_attention


LAST_LOOP = 9
N_GROUPS = 84
METHODS = ("base", "replay", "v", "mass", "merge")
METRICS = ("nll", "kl", "accuracy")


def prefix_probabilities(q, k):
    """Average query-head probabilities within each KV head after softmax."""
    kv_heads = k.shape[1]
    repeats = q.shape[1] // kv_heads
    queries = q[..., P - T:P, :].float().unflatten(1, (kv_heads, repeats))
    keys = k[..., :P, :].float().unsqueeze(2)
    scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(k.shape[-1])
    return scores.softmax(dim=-1).mean(dim=(2, 3))


def group_prefix(q, k, values):
    probabilities = prefix_probabilities(q, k)
    ranks = probabilities.argsort(dim=-1, descending=True).argsort(dim=-1)
    groups = ranks.clamp_max(N_GROUPS - 1)
    # Match replay.protect_groups, using a single distribution per KV head.
    weights = probabilities.clamp_min(1e-30)
    totals = weights.new_zeros((*weights.shape[:-1], N_GROUPS)).scatter_add_(-1, groups, weights)
    fractions = weights / totals.gather(-1, groups)
    membership = F.one_hot(groups, N_GROUPS).transpose(-2, -1)
    counts = membership.sum(dim=-1)
    expected = torch.ones_like(counts)
    expected[..., -1] = P - N_GROUPS + 1
    torch.testing.assert_close(counts, expected, rtol=0, atol=0, msg="L9 prefix group counts")
    pooling = membership.to(fractions.dtype) * fractions.unsqueeze(-2)
    bias = torch.zeros_like(totals).scatter_add_(-1, groups, -fractions * fractions.log())
    return (groups, pooling @ k[..., :P, :].float(), pooling @ values[..., :P, :].float(), bias), counts


def run_l9(net, ids, read):
    calls = 0

    def attention(loop, q, k, values, mask, window, native):
        nonlocal calls
        if loop != LAST_LOOP:
            return native(q, k, values, mask)
        calls += 1
        if mask is not None or window is not None:
            raise RuntimeError("Expected a global L9 read")
        return read(q, k, values, native)

    previous = net.attention_transform
    try:
        net.attention_transform = attention
        logits = net(ids)[:, P:].contiguous()
    finally:
        net.attention_transform = previous
    if calls != 1:
        raise RuntimeError(f"Expected one L9 attention call, saw {calls}")
    return logits


def evaluate_batch(net, tokens):
    ids, targets = tokens[:, :-1], tokens[:, P + 1:]
    captured = {}

    def native_read(q, k, values, native):
        output = native(q, k, values, None)
        captured["qkv"] = q, k, values
        captured["prefix_output"] = output[..., :P, :].contiguous()
        return output

    baseline_logits = run_l9(net, ids, native_read)
    reference = baseline_logits.log_softmax(dim=-1)
    q, k, values = captured["qkv"]
    bank, group_counts = group_prefix(q, k, values)
    repeats = q.shape[1] // k.shape[1]
    expanded_bank = tuple(tensor.repeat_interleave(repeats, dim=1) for tensor in bank)
    k_heads, v_heads = expand_kv(q, k, values)
    pk, pv = k_heads[..., :P, :], v_heads[..., :P, :]
    q_tail, k_tail, v_tail = q[..., P:, :], k_heads[..., P:, :], v_heads[..., P:, :]
    future = torch.ones((T, T), dtype=torch.bool, device=ids.device).triu(1)
    scores = [score(reference, reference, targets)]
    audit = {}
    for method in METHODS[1:]:
        def read(current_q, current_k, current_values, _native):
            for name, current, original in zip(("Q", "K", "V"), (current_q, current_k, current_values),
                                               captured["qkv"], strict=True):
                torch.testing.assert_close(current, original, rtol=0, atol=0,
                                           msg=f"{method} must start with native L9 {name}")
            if method == "replay":
                tail = tail_attention(q_tail, k_tail, v_tail, pk, pv, future)
            else:
                tail = tail_attention(q_tail, k_tail, v_tail, pk, pv, future, expanded_bank, mode=method)
            return torch.cat((captured["prefix_output"], tail), dim=-2)

        logits = run_l9(net, ids, read)
        candidate = logits.log_softmax(dim=-1)
        metrics = score(reference, candidate, targets)
        if method == "replay":
            logp_error = (reference - candidate).abs().mean(dim=(1, 2))
            kl = metrics[..., 1]
            max_kl = kl.abs().max().item()
            mean_error = logp_error.mean().item()
            if not (mean_error < 0.003 and max_kl < 0.0002):
                raise RuntimeError(f"L9 empty replay failed: mean absolute logp error={mean_error:.9g}, "
                                   f"max absolute KL={max_kl:.9g}")
            audit = ranking_evidence(baseline_logits, logits, reference.argmax(-1), candidate.argmax(-1))
            audit["replay_mean_abs_logp_error"] = logp_error
            audit["replay_kl"] = kl
        scores.append(metrics)
    results = {"s": torch.stack(scores, dim=1), "group_counts": group_counts, **audit}
    for name, value in results.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite {name}")
    return {name: value.cpu().numpy() for name, value in results.items()}


def load_reference(path, metadata, targets):
    with np.load(path) as reference:
        for key, values in metadata.items():
            np.testing.assert_array_equal(reference[key], values, err_msg=f"M2 reference {key}")
        np.testing.assert_array_equal(reference["target_ids"], targets, err_msg="M2 reference targets")
        np.testing.assert_array_equal(reference["query_positions"], np.arange(P, P + T),
                                      err_msg="M2 reference query positions")
        method = reference["methods"].tolist().index("base")
        metric = reference["metric_names"].tolist().index("nll")
        return reference["s"][..., metric][:, method, :]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    val = np.load(args.data / "val.npy", mmap_mode="r")
    docs = np.load(args.data / "val_doc_ids.npy", mmap_mode="r")
    tokens, metadata = local_samples(val, docs)
    tokens = tokens[:, 0]
    targets = tokens[:, P + 1:]
    expected = load_reference(args.reference, metadata, targets)

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["arm"] != "v6" or state["step"] != cfg["steps"]:
        raise ValueError("Expected a final V6 checkpoint")
    net = build_model(cfg["arm"], cfg["model"])
    net.load_state_dict(state["model"], strict=True)
    del state
    net = net.to(device="cuda", dtype=torch.float32).eval()

    batches = []
    for start in range(0, len(tokens), args.batch):
        batch = tokens[start:start + args.batch].astype(np.int64)
        results = evaluate_batch(net, torch.from_numpy(batch).cuda())
        actual = torch.from_numpy(results["s"][:, 0, :, 0])
        saved = torch.from_numpy(expected[start:start + len(batch)])
        error = (actual - saved).abs().max().item()
        assert_same(actual, saved, f"M2 base at batch starting {start}, maximum NLL error {error:.9g}")
        results["reference_max_abs_nll_error"] = (actual - saved).abs().amax(dim=-1).numpy()
        batches.append(results)
    output = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    with args.out.open("xb") as stream:
        np.savez(stream, methods=np.asarray(METHODS), metric_names=np.asarray(METRICS),
                 target_ids=targets, query_positions=np.arange(P, P + T),
                 full_rank_columns=np.array(["native_winner", "replay_winner"]),
                 **metadata, **output)


if __name__ == "__main__":
    main()
