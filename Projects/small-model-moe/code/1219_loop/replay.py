"""Replay six-round KV compression on the author's suffixes or local validation.

NPZ s axes are document, task, method, query, metric. Geometry axes are
 document, task, loop, tensor (K after RoPE or V), statistic. Position offsets
are zero-based. Local end coordinates are inclusive. Author offsets index
 the tokenized left segment of the selected parquet document.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import apply_rope_q, build_model, split_heads


P, T, N = 256, 16, 256
SPAN = P + 1 + T
LOOPS = 6
NATIVE_LOGIT_RTOL = 1e-5
NATIVE_LOGIT_ATOL = 5e-5
FULL = (P,) * LOOPS
PLANS = {
    "protect_down": (256, 128, 64, 32, 16, 8),
    "protect_up": (8, 16, 32, 64, 128, 256),
    "protect_flat": (84,) * LOOPS,
    "protect_mid": (24, 68, 160, 160, 68, 24),
    **{f"one{j + 1}": tuple(84 if i == j else P for i in range(LOOPS)) for j in range(LOOPS)},
}
DECOMPOSE = ("protect_down", "protect_up", *(f"one{j + 1}" for j in range(LOOPS)))


class AuthorBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536, bias=False)
        self.out = nn.Linear(512, 512, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 2048, bias=False),
                                nn.GELU(), nn.Linear(2048, 512, bias=False))


class AuthorLoop(nn.Module):
    """Checkpoint-compatible six-pass 8192-token author Loop and Stack."""

    def __init__(self, kind="loop"):
        super().__init__()
        self.emb = nn.Embedding(8192, 512)
        self.lm = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 8192, bias=False))
        self.blocks = nn.ModuleList([AuthorBlock() for _ in range({"loop": 1, "stack": 6}[kind])])
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        with torch.no_grad():
            for block in self.blocks:
                block.out.weight.div_(math.sqrt(12))
                block.ff[-1].weight.div_(math.sqrt(12))
        angles = torch.outer(torch.arange(512).float(), 10000 ** (-torch.arange(0, 64, 2).float() / 64))
        self.register_buffer("c", angles.cos(), persistent=False)
        self.register_buffer("s", angles.sin(), persistent=False)

    def project(self, x, start, loop=0):
        block = self.blocks[loop % len(self.blocks)]
        q, k, v = (split_heads(part, 8, 64) for part in block.qkv(block.ln(x)).chunk(3, -1))
        c = self.c[start:start + x.shape[1]].to(q.dtype)
        s = self.s[start:start + x.shape[1]].to(q.dtype)
        return author_rope(q, c, s), author_rope(k, c, s), v

    def forward(self, ids):
        x = self.emb(ids)
        for loop in range(LOOPS):
            block = self.blocks[loop % len(self.blocks)]
            q, k, v = self.project(x, 0, loop)
            x = finish_block(block, x, F.scaled_dot_product_attention(q, k, v, is_causal=True))
        return self.lm(x)


def author_rope(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)


def local_project(net, block, x, start):
    xn = block.n1(x)
    positions = slice(start, start + x.shape[1])
    cos, sin = net.cos[:, :, positions], net.sin[:, :, positions]
    q, k, v = (split_heads(linear(xn), block.h, block.dh) for linear in (block.wq, block.wk, block.wv))
    return apply_rope_q(q, cos, sin), apply_rope_q(k, cos, sin), v


def finish_block(block, x, attention):
    attention = attention.transpose(1, 2).flatten(-2)
    if isinstance(block, AuthorBlock):
        x = x + block.out(attention)
        return x + block.ff(x)
    x = x + block.o(attention)
    xn = block.n2(x)
    return x + block.down(F.silu(block.gate(xn)) * block.up(xn))


def forward_rounds(net, ids, start, attention):
    author = isinstance(net, AuthorLoop)
    x = net.emb(ids)
    for loop in range(LOOPS):
        block = net.blocks[loop % len(net.blocks)]
        q, k, v = net.project(x, start, loop) if author else local_project(net, block, x, start)
        x = finish_block(block, x, attention(loop, q, k, v))
    return net.lm(x[:, -T:]) if author else net.head(net.nf(x[:, -T:]))


def author_samples(directory):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(directory / "loop13_tok.json"))
    gpt = Tokenizer.from_file(str(directory / "gpt2-tokenizer.json"))
    records = pq.read_table(directory / "test-00000-of-00001.parquet").to_pylist()
    used, items = set(), []
    for index in np.random.default_rng(677).permutation(len(records)):
        record = records[index]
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
        a, c, d, f = (tok.encode(part).ids for part in parts)
        if min(len(d), len(f)) < T or len(a) < P or not c:
            continue
        u, w, left_tail, right_tail = (gpt.encode(part).ids for part in parts)
        if min(len(left_tail), len(right_tail)) < T or len(u) < P or not w:
            continue
        used.add(identity)
        prefix = a[-P:] + [c[-1]]
        items.append(([prefix + d[:T], prefix + f[:T]], record["id"], int(index), len(a) - P))
        if len(items) == 2 * N:
            break
    items = items[N:]
    if len(items) != N:
        raise ValueError(f"Expected {N} author tuning documents, found {len(items)}")
    tokens, docs, rows, offsets = map(np.asarray, zip(*items, strict=True))
    with np.load(directory / "tune_loop_1213.npz") as reference:
        np.testing.assert_array_equal(docs, reference["ids"], err_msg="Author document order")
        np.testing.assert_array_equal(tokens, reference["tokens"], err_msg="Author token IDs")
    return tokens, dict(doc_ids=docs, row_ids=rows, offsets=offsets,
                        tasks=np.array(["continuation", "summary"]))


def archive_samples(path):
    """Use the author's archived tokens and document order directly."""
    with np.load(path) as source:
        tokens, docs = source["tokens"], source["ids"]
    if tokens.shape != (N, 2, SPAN) or docs.shape != (N,):
        raise ValueError(f"{path}: expected tokens {(N, 2, SPAN)} and IDs {(N,)}, "
                         f"got {tokens.shape} and {docs.shape}")
    if np.unique(docs).size != N:
        raise ValueError(f"{path}: duplicate document IDs")
    np.testing.assert_array_equal(tokens[:, 0, :P + 1], tokens[:, 1, :P + 1],
                                  err_msg=f"{path}: tasks must share the prefix and separator")
    return tokens, dict(doc_ids=docs, archive_indices=np.arange(N),
                        tasks=np.array(["continuation", "summary"]))


def local_samples(val, docs, start=256, count=N):
    """Take the first eligible start per row, extending only a continuous run."""
    width = val.shape[1]
    flat_val, flat_docs = val.reshape(-1), docs.reshape(-1)
    seen, starts, chosen_docs = set(), [], []
    for row in range(start, len(val)):
        current = docs[row]
        offsets = np.r_[0, np.flatnonzero(current[1:] != current[:-1]) + 1]
        for offset in offsets:
            doc = current[offset]
            absolute = row * width + offset
            stop = absolute + SPAN
            if doc in seen or stop > flat_docs.size or not np.all(flat_docs[absolute:stop] == doc):
                continue
            seen.add(doc)
            starts.append(absolute)
            chosen_docs.append(doc)
            break
        if len(starts) == count:
            break
    if len(starts) != count:
        raise ValueError(f"Expected {count} distinct complete document spans, found {len(starts)}")
    starts = np.asarray(starts, dtype=np.int64)
    ends = starts + SPAN - 1
    tokens = flat_val[starts[:, None] + np.arange(SPAN)][:, None, :]
    return tokens, dict(doc_ids=np.asarray(chosen_docs), row_ids=starts // width, offsets=starts % width,
                        end_rows=ends // width, end_offsets=ends % width, tasks=np.array(["continuation"]))


def protect_groups(q, k, v, n):
    """Use only the 16 fixed known-prefix queries to rank each head's positions."""
    scores = (q[:, :, -T:].float() @ k.float().transpose(-2, -1) / math.sqrt(k.shape[-1]))
    scores = scores.softmax(dim=-1).mean(dim=2)
    groups = scores.argsort(dim=-1, descending=True).argsort(dim=-1).clamp_max(n - 1)
    weights = scores.clamp_min(1e-30)
    totals = scores.new_zeros((*scores.shape[:-1], n)).scatter_add_(-1, groups, weights)
    fractions = weights / totals.gather(-1, groups)
    matrix = F.one_hot(groups, n).transpose(-2, -1).float() * fractions.unsqueeze(-2)
    bias = totals.new_zeros(totals.shape).scatter_add_(-1, groups, -fractions * fractions.log())
    torch.testing.assert_close(matrix.sum(dim=-1), torch.ones_like(bias), rtol=0, atol=2e-5)
    return groups, matrix @ k.float(), matrix @ v.float(), bias


def conditional_probabilities(scores, groups, n):
    group_shape = (*scores.shape[:-1], n)
    largest = scores.new_full(group_shape, -torch.inf)
    largest.scatter_reduce_(-1, groups, scores, reduce="amax", include_self=True)
    scaled = (scores - largest.gather(-1, groups)).exp()
    sums = scores.new_zeros(group_shape).scatter_add_(-1, groups, scaled)
    return scaled / sums.gather(-1, groups)


def tail_attention(q, k, v, pk, pv, future, compressed=None, mode="merge", verify_joint=False):
    scale = math.sqrt(q.shape[-1])
    q = q.float()
    tail_scores = (q @ k.float().transpose(-2, -1) / scale).masked_fill(future, -torch.inf)
    if compressed is None or mode != "merge" or verify_joint:
        prefix_scores = q @ pk.float().transpose(-2, -1) / scale
    if compressed is None:
        scores = torch.cat((prefix_scores, tail_scores), dim=-1)
        return (scores.softmax(dim=-1) @ torch.cat((pv, v), dim=-2).float()).to(v.dtype)

    groups, pooled_k, pooled_v, bias = compressed
    n = pooled_k.shape[-2]
    groups = groups.unsqueeze(-2).expand(-1, -1, q.shape[-2], -1)
    if mode == "v":
        native = torch.cat((prefix_scores, tail_scores), dim=-1).softmax(dim=-1)
        prefix, tail = native.split((pk.shape[-2], v.shape[-2]), dim=-1)
        group_mass = prefix.new_zeros((*prefix.shape[:-1], n)).scatter_add_(-1, groups, prefix)
        return (group_mass @ pooled_v + tail @ v.float()).to(v.dtype)

    merged_scores = q @ pooled_k.transpose(-2, -1) / scale + bias.unsqueeze(-2)
    probs = torch.cat((merged_scores, tail_scores), dim=-1).softmax(dim=-1)
    group_mass, tail = probs.split((n, v.shape[-2]), dim=-1)
    tail_out = tail @ v.float()
    if mode == "mass" or verify_joint:
        conditional = conditional_probabilities(prefix_scores, groups, n)
        slot_probs = group_mass.gather(-1, groups) * conditional
        if mode == "mass":
            return (slot_probs @ pv.float() + tail_out).to(v.dtype)
        joint_mass = group_mass.new_zeros(group_mass.shape).scatter_add_(-1, groups, slot_probs)
        joint = joint_mass @ pooled_v + tail_out
    merged = probs @ torch.cat((pooled_v, v.float()), dim=-2)
    if verify_joint:
        torch.testing.assert_close(joint, merged, rtol=2e-5, atol=2e-5,
                                   msg="Joint V and group-mass intervention differs from author merge")
    return merged.to(v.dtype)


def geometry(x):
    x = x.float()
    adjacent = F.cosine_similarity(x[:, :, :-1], x[:, :, 1:], dim=-1).mean(dim=(1, 2))
    offset = F.cosine_similarity(x[:, :, :-128], x[:, :, 128:], dim=-1).mean(dim=(1, 2))
    centered = x - x.mean(dim=-2, keepdim=True)
    gram = centered.transpose(-2, -1) @ centered
    energy = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    rank = (energy.square() / gram.square().sum(dim=(-2, -1))).mean(dim=1)
    return torch.stack((adjacent, offset, rank), dim=-1)


def score_tokens(reference, candidate, targets):
    kl = (reference.exp() * (reference - candidate)).sum(dim=-1)
    nll = -candidate.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    hit = (candidate.argmax(dim=-1) == targets).to(candidate.dtype)
    return torch.stack((kl, nll, hit), dim=-1)


def ranking_evidence(native_logits, replay_logits, native_top1, replay_top1):
    # Score columns are the native winner followed by the replay winner.
    contenders = torch.stack((native_top1, replay_top1), dim=-1)
    native = native_logits.gather(-1, contenders)
    replay = replay_logits.gather(-1, contenders)
    tolerance = NATIVE_LOGIT_ATOL + NATIVE_LOGIT_RTOL * native.abs()
    flipped = native_top1 != replay_top1
    native_gap = native[..., 0] - native[..., 1]
    excessive = flipped & (((replay - native).abs() > tolerance).any(dim=-1)
                           | (native_gap > tolerance.sum(dim=-1)))
    if excessive.any():
        row, query = excessive.nonzero()[0].tolist()
        raise RuntimeError(f"Lossless ranking error at flattened batch row {row}, query {P + query}: "
                           f"IDs={contenders[row, query].tolist()}, native={native[row, query].tolist()}, "
                           f"replay={replay[row, query].tolist()}, tolerance={tolerance[row, query].tolist()}")
    return {"full_top1_flip": flipped, "full_top1_ids": contenders,
            "full_native_logits": native, "full_replay_logits": replay,
            "full_rank_tolerance": tolerance}


def method_specs():
    yield "full", FULL, "merge"
    for name, plan in PLANS.items():
        yield name, plan, "merge"
        if name in DECOMPOSE:
            yield f"{name}_v", plan, "v"
            yield f"{name}_mass", plan, "mass"


def evaluate_batch(net, tokens):
    documents, tasks, _ = tokens.shape
    flat = tokens.flatten(0, 1)
    inputs, targets = flat[:, :-1], flat[:, P + 1:]
    prefix_cache = []

    def capture(_loop, q, k, v):
        prefix_cache.append(tuple(chunk[:, :, :P].contiguous() for chunk in (q, k, v)))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    ref_logits = forward_rounds(net, inputs, 0, capture)
    torch.testing.assert_close(ref_logits, net(inputs)[:, P:],
                               rtol=NATIVE_LOGIT_RTOL, atol=NATIVE_LOGIT_ATOL,
                               msg="Reference logits versus native forward")
    reference = ref_logits.log_softmax(dim=-1)
    if tasks == 2:
        for stage in prefix_cache:
            for tensor in stage:
                torch.testing.assert_close(tensor[::2], tensor[1::2], atol=1e-4, rtol=0,
                                           msg="Author tasks must share native prefix Q/K/V")
    stats = torch.stack([torch.stack((geometry(k), geometry(v)), dim=1)
                         for _, k, v in prefix_cache], dim=1)
    future = torch.ones((T, T), dtype=torch.bool, device=tokens.device).triu(1)
    memo = {}
    results = []
    for name, plan, mode in method_specs():
        for loop, n in enumerate(plan):
            if n != P and (loop, n) not in memo:
                state = protect_groups(*(a[::tasks] for a in prefix_cache[loop]), n)
                memo[loop, n] = tuple(a.repeat_interleave(tasks, dim=0) for a in state)

        def intervene(loop, q, k, v):
            _, pk, pv = prefix_cache[loop]
            compressed = memo[loop, plan[loop]] if plan[loop] != P else None
            return tail_attention(q, k, v, pk, pv, future, compressed, mode,
                                  verify_joint=name in DECOMPOSE and compressed is not None)

        replay_logits = forward_rounds(net, inputs[:, P:], P, intervene)
        candidate = replay_logits.log_softmax(dim=-1)
        if name == "full":
            evidence = ranking_evidence(ref_logits, replay_logits, reference.argmax(-1), candidate.argmax(-1))
            error = (reference - candidate).abs().mean()
            kl = score_tokens(reference, candidate, targets)[..., 0].abs().max()
            if not (error < 0.003 and kl < 0.0002):
                raise RuntimeError(f"Lossless replay failed: mean log-prob error={error.item()}, max KL={kl.item()}")
            candidate = reference
        results.append(score_tokens(reference, candidate, targets))
    scores = torch.stack(results, dim=1).unflatten(0, (documents, tasks))
    stats = stats.unflatten(0, (documents, tasks))
    if not torch.isfinite(scores).all() or not torch.isfinite(stats).all():
        raise FloatingPointError("Non-finite replay metric")
    audit = {name: values.unflatten(0, (documents, tasks)).cpu().numpy()
             for name, values in evidence.items()}
    return scores.cpu().numpy(), stats.cpu().numpy(), audit


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=8)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hrj", type=Path)
    source.add_argument("--archive", type=Path, help="Author tune_loop_121*.npz with saved tokens and IDs")
    source.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    if args.hrj is not None or args.archive is not None:
        supported = ("loop", "stack") if args.archive is not None else ("loop",)
        if config["kind"] not in supported or config["passes"] != LOOPS:
            raise ValueError(f"Expected an author six-pass checkpoint with kind in {supported}")
        net = AuthorLoop(config["kind"])
        if args.archive is not None:
            tokens, metadata = archive_samples(args.archive)
        else:
            tokens, metadata = author_samples(args.hrj)
    else:
        if config["arm"] not in ("loop", "stack") or config["model"]["n_loops"] != LOOPS or state["step"] != config["steps"]:
            raise ValueError("Expected a final local six-pass loop or stack checkpoint")
        net = build_model(config["arm"], config["model"])
        val = np.load(args.data / "val.npy", mmap_mode="r")
        docs = np.load(args.data / "val_doc_ids.npy", mmap_mode="r")
        tokens, metadata = local_samples(val, docs)
    net.load_state_dict(state["model"], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = net.to(device="cuda", dtype=torch.float32).eval()

    scored, geometries, audits = [], [], []
    for start in range(0, len(tokens), args.batch):
        batch = torch.as_tensor(tokens[start:start + args.batch], dtype=torch.long, device="cuda")
        scores, stats, audit = evaluate_batch(net, batch)
        scored.append(scores)
        geometries.append(stats)
        audits.append(audit)
        print(f"replayed {min(start + args.batch, len(tokens))}/{len(tokens)} documents", flush=True)
    ranking = {name: np.concatenate([audit[name] for audit in audits]) for name in audits[0]}
    methods, plans, _ = zip(*method_specs(), strict=True)
    with args.out.open("xb") as stream:
        np.savez(stream, s=np.concatenate(scored), geometry=np.concatenate(geometries),
                 methods=np.asarray(methods), plans=np.asarray(plans), tokens=tokens,
                 target_ids=tokens[..., P + 1:], query_positions=np.arange(P, P + T),
                 metric_names=np.array(["kl", "nll", "accuracy"]),
                 geometry_tensors=np.array(["K", "V"]),
                 geometry_metrics=np.array(["adjacent_cos", "offset128_cos", "centered_rank"]),
                 full_rank_columns=np.array(["native_winner", "replay_winner"]),
                 **metadata, **ranking)


if __name__ == "__main__":
    main()
