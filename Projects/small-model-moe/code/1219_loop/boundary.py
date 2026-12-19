"""Move the compression boundary while matching original query addresses.

s0/s1/s4 axes are document, task, policy, query, metric. Absolute input
and target positions are zero-based. Plans have axes offset, policy, loop.
Each offset uses its own known-prefix Q/K/V for each task independently.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from replay import (
    AuthorLoop, LOOPS, N, NATIVE_LOGIT_ATOL, NATIVE_LOGIT_RTOL, P, PLANS, SPAN, T,
    archive_samples, forward_rounds, protect_groups, score_tokens, tail_attention,
)


OFFSETS = (0, 1, 4)
POLICIES = ("protect_down", "protect_up")
METRICS = ("nll", "kl", "accuracy")


def heldout_samples(directory):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "loop13_tok.json"))
    gpt = Tokenizer.from_file(str(directory / "gpt2-tokenizer.json"))
    records = pq.read_table(directory / "test-00000-of-00001.parquet").to_pylist()
    used, samples = set(), []
    for row in np.random.default_rng(677).permutation(len(records)):
        record = records[row]
        document, summary = record["document"], record["summary"]
        if not document or len(document) < 1400 or not summary:
            continue
        boundary = document.find("\n", 1250)
        if boundary < 0 or len(document) - boundary < 160:
            continue
        left = document[:boundary]
        identity = left[-800:]
        if identity in used:
            continue
        parts = (left, "\n", document[boundary + 1:], summary)
        prefix, newline, continuation, abstract = (tokenizer.encode(text).ids for text in parts)
        if len(prefix) < P or not newline or min(len(continuation), len(abstract)) < T:
            continue
        alt_prefix, alt_newline, alt_continuation, alt_abstract = (gpt.encode(text).ids for text in parts)
        if len(alt_prefix) < P or not alt_newline or min(len(alt_continuation), len(alt_abstract)) < T:
            continue
        used.add(identity)
        context = prefix[-P:] + [newline[-1]]
        pair = [context + suffix[:T] for suffix in (continuation, abstract)]
        samples.append((pair, record["id"], int(row), len(prefix) - P, boundary, newline[-1]))
        if len(samples) == 4 * N:
            break
    if len(samples) != 4 * N:
        raise ValueError(f"Expected {4 * N} eligible documents, found {len(samples)}")

    tokens, ids, rows, offsets, boundaries, separators = map(np.asarray, zip(*samples, strict=True))
    if np.unique(ids).size != 4 * N:
        raise ValueError("The first 1024 eligible documents contain duplicate IDs")
    if tokens.shape != (4 * N, 2, SPAN):
        raise ValueError("Expected 256 prefix tokens, one separator and 16 targets for each task")
    np.testing.assert_array_equal(tokens[:, 0, :P + 1], tokens[:, 1, :P + 1],
                                  err_msg="Shared author prefix and separator")
    np.testing.assert_array_equal(tokens[:, 0, P], separators, err_msg="Encoded newline IDs")
    archived, metadata = archive_samples(directory / "tune_loop_1213.npz")
    np.testing.assert_array_equal(ids[N:2 * N], metadata["doc_ids"], err_msg="Author archive document order")
    np.testing.assert_array_equal(tokens[N:2 * N], archived, err_msg="Author archive token IDs")
    holdout = slice(3 * N, 4 * N)
    return tokens[holdout], {"doc_ids": ids[holdout], "row_ids": rows[holdout],
                             "offsets": offsets[holdout], "newline_char_offsets": boundaries[holdout],
                             "eligible_indices": np.arange(3 * N, 4 * N), "tasks": metadata["tasks"]}


def address_plan(offset, policy):
    return tuple(slots + offset for slots in PLANS[policy])


def aligned_suffix(tokens, reference, offset):
    boundary = P + offset
    return tokens[..., boundary:-1], tokens[..., boundary + 1:], reference[..., offset:, :]


def known_prefix(qkv, offset):
    return tuple(tensor[..., :P + offset, :] for tensor in qkv)


def forward_suffix(net, suffix, boundary, prefixes, plan=None):
    length = suffix.shape[1]
    future = torch.ones((length, length), dtype=torch.bool, device=suffix.device).triu(1)
    if plan is None:
        banks = (None,) * LOOPS
    else:
        banks = tuple(protect_groups(q, k, v, count) if count < boundary else None
                      for (q, k, v), count in zip(prefixes, plan, strict=True))

    def attention(loop, q, k, v):
        _, pk, pv = prefixes[loop]
        return tail_attention(q, k, v, pk, pv, future, banks[loop])

    return forward_rounds(net, suffix, boundary, attention).log_softmax(dim=-1)


def evaluate_batch(net, tokens):
    documents, tasks, _ = tokens.shape
    flattened = tokens.flatten(0, 1)
    inputs = flattened[:, :-1]
    trace = []

    def capture(_loop, q, k, v):
        trace.append((q, k, v))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    traced_logits = forward_rounds(net, inputs, 0, capture)
    native_logits = net(inputs)[:, P:]
    torch.testing.assert_close(traced_logits, native_logits, rtol=NATIVE_LOGIT_RTOL,
                               atol=NATIVE_LOGIT_ATOL, msg="Traced versus direct native logits")
    reference = native_logits.log_softmax(dim=-1)
    native_targets = flattened[:, P + 1:]
    output = {
        "native_nll": -reference.gather(-1, native_targets.unsqueeze(-1)).squeeze(-1),
        "native_top1": reference.argmax(dim=-1),
        "native_max_abs_logit_error": (traced_logits - native_logits).abs().amax(dim=(-2, -1)),
    }
    replay_errors, replay_kls = [], []
    for offset in OFFSETS:
        boundary = P + offset
        suffix, targets, native = aligned_suffix(flattened, reference, offset)
        prefixes = [known_prefix(qkv, offset) for qkv in trace]
        lossless = forward_suffix(net, suffix, boundary, prefixes)
        errors = (lossless - native).abs().mean(dim=(-2, -1))
        kls = score_tokens(native, lossless, targets)[..., 0].abs().amax(dim=-1)
        if not (errors.mean() < 0.003 and kls.max() < 0.0002):
            raise RuntimeError(f"Lossless replay at offset {offset}: "
                               f"mean abs logp error={errors.mean().item()}, max abs KL={kls.max().item()}")
        replay_errors.append(errors)
        replay_kls.append(kls)
        arms = []
        for policy in POLICIES:
            candidate = forward_suffix(net, suffix, boundary, prefixes, address_plan(offset, policy))
            kl, nll, hit = score_tokens(native, candidate, targets).unbind(-1)
            arms.append(torch.stack((nll, kl, hit), dim=-1))
        output[f"s{offset}"] = torch.stack(arms, dim=1)

    output["lossless_mean_abs_logp_error"] = torch.stack(replay_errors, dim=-1)
    output["lossless_max_abs_kl"] = torch.stack(replay_kls, dim=-1)
    arrays = {}
    for name, values in output.items():
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite {name}")
        arrays[name] = values.unflatten(0, (documents, tasks)).cpu().numpy()
    return arrays


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hrj", type=Path, help="Rebuild the 1024 eligible examples and take the held-out slice")
    source.add_argument("--use-archive", type=Path, help="Replay only the examples saved in this author NPZ")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    if args.hrj is not None:
        tokens, metadata = heldout_samples(args.hrj)
        sample_source = "heldout_768_1024"
    else:
        tokens, metadata = archive_samples(args.use_archive)
        sample_source = "author_archive"
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["kind"] != "loop" or config["passes"] != LOOPS:
        raise ValueError("Expected the author's six-pass Loop checkpoint")
    net = AuthorLoop()
    net.load_state_dict(state["model"], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = net.to(device="cuda", dtype=torch.float32).eval()

    batches = []
    for start in range(0, len(tokens), args.batch):
        batch = torch.as_tensor(tokens[start:start + args.batch], dtype=torch.long, device="cuda")
        batches.append(evaluate_batch(net, batch))
        print(f"replayed {min(start + args.batch, len(tokens))}/{len(tokens)} documents", flush=True)
    results = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    positions = {f"{axis}_positions{offset}": np.arange(P + offset + shift, P + T + shift)
                 for offset in OFFSETS for axis, shift in (("query", 0), ("target", 1))}
    with args.out.open("xb") as stream:
        np.savez(stream, tokens=tokens, target_ids=tokens[..., P + 1:],
                 boundary_offsets=np.asarray(OFFSETS), prefix_lengths=P + np.asarray(OFFSETS),
                 selection_query_positions=np.array([np.arange(P + a - T, P + a) for a in OFFSETS]),
                 policies=np.asarray(POLICIES), metric_names=np.asarray(METRICS),
                 plans=np.asarray([[address_plan(a, policy) for policy in POLICIES] for a in OFFSETS]),
                 sample_source=np.array(sample_source), **positions, **metadata, **results)


if __name__ == "__main__":
    main()
