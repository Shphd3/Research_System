"""Frozen equal-budget prefix V interventions on the author's six-pass Loop.

The nine head conditions are heads 0–7 individually and all heads at index 8.
PCA uses population covariance across every calibration position per loop/head.
The codes use FP16 storage and are decoded in FP32 with the shared basis.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from replay import AuthorLoop, LOOPS, NATIVE_LOGIT_ATOL, NATIVE_LOGIT_RTOL, P, SPAN, T, finish_block, forward_rounds


CAL_ROWS, EVAL_ROWS = 256, 512
HEADS, DIM = 8, 64
GROUPS, GROUP_SIZE = 8, 32
ARMS = ("A", "B", "C")
CODE_BYTES = 16_896
ENERGY_NAMES = ("E", "E0", "E1B", "E1C", "E2B", "E2C")


def load_panel(path):
    with np.load(path) as panel:
        cal, tokens, docs = panel["cal"], panel["tokens"], panel["doc_ids"]
    if cal.shape != (CAL_ROWS, P) or tokens.shape != (EVAL_ROWS, 2, SPAN) or docs.shape != (EVAL_ROWS,):
        raise ValueError("Expected cal[256,256], tokens[512,2,273], and doc_ids[512]")
    if not (np.issubdtype(cal.dtype, np.integer) and np.issubdtype(tokens.dtype, np.integer)):
        raise ValueError("Calibration and evaluation tokens must be integer arrays")
    if docs.dtype.kind != "U":
        raise ValueError("Expected string document IDs")
    np.testing.assert_array_equal(tokens[:, 0, :P + 1], tokens[:, 1, :P + 1],
                                  err_msg="The two tasks must share the prefix and newline")
    return cal, tokens, docs


def device_tokens(values, device):
    return torch.from_numpy(values.astype(np.int64)).to(device)


def calibrate(net, cal, batch, device):
    sums = torch.zeros((LOOPS, HEADS, DIM), dtype=torch.float64, device=device)
    products = torch.zeros((LOOPS, HEADS, DIM, DIM), dtype=torch.float64, device=device)

    def capture(loop, q, k, v):
        samples = v[:, :, :P].transpose(0, 1).reshape(HEADS, -1, DIM).double()
        sums[loop].add_(samples.sum(dim=1))
        products[loop].add_(samples.transpose(-2, -1) @ samples)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    for start in range(0, len(cal), batch):
        forward_rounds(net, device_tokens(cal[start:start + batch], device), 0, capture)
    count = len(cal) * P
    mu = sums / count
    covariance = products / count - mu.unsqueeze(-1) * mu.unsqueeze(-2)
    spectrum, basis = torch.linalg.eigh(covariance)
    return mu, basis.flip(-1).contiguous(), spectrum.flip(-1)


def grouped(values, interleaved):
    if interleaved:
        return values.unflatten(-2, (GROUP_SIZE, GROUPS)).transpose(-3, -2)
    return values.unflatten(-2, (GROUPS, GROUP_SIZE))


def squared_norm(values):
    return values.square().sum(dim=-1)


def energy_components(values):
    values = values.double()
    document_mean = values.mean(dim=-2, keepdim=True)
    total = squared_norm(values).mean(dim=-1)
    e0 = squared_norm(document_mean.squeeze(-2))
    between, within = [], []
    for interleaved in (False, True):
        blocks = grouped(values, interleaved)
        means = blocks.mean(dim=-2, keepdim=True)
        e1 = squared_norm(means.squeeze(-2) - document_mean).mean(dim=-1)
        e2 = squared_norm(blocks - means).mean(dim=(-2, -1))
        torch.testing.assert_close(total, e0 + e1 + e2, rtol=1e-9, atol=1e-10,
                                   msg=f"Energy partition with interleaved={interleaved}")
        between.append(e1)
        within.append(e2)
    return torch.stack((total, e0, *between, *within), dim=-1)


def encode(z, arm):
    if arm == "A":
        codes = (z[..., :33].to(torch.float16).contiguous(),)
    else:
        shared = grouped(z[..., 32:], arm == "C").mean(dim=-2)
        codes = (z[..., :32].to(torch.float16).contiguous(), shared.to(torch.float16))
    payload = sum(code.shape[-2] * code.shape[-1] * code.element_size() for code in codes)
    if payload != CODE_BYTES:
        raise RuntimeError(f"{arm}: expected {CODE_BYTES} bytes per document and head, got {payload}")
    return codes


def decode(codes, arm, mu, basis):
    if arm == "A":
        z = F.pad(codes[0].float(), (0, DIM - 33))
    else:
        positions = torch.arange(P, device=codes[0].device)
        groups = positions % GROUPS if arm == "C" else positions // GROUP_SIZE
        z = torch.cat((codes[0].float(), codes[1].float().index_select(-2, groups)), dim=-1)
    return z @ basis.transpose(-2, -1) + mu.unsqueeze(-2)


def suffix_attention(q, k, v, prefix_k, prefix_v, future):
    logits = q @ torch.cat((prefix_k, k), dim=-2).transpose(-2, -1) / math.sqrt(q.shape[-1])
    logits[..., prefix_k.shape[-2]:].masked_fill_(future, -torch.inf)
    probabilities = logits.softmax(dim=-1)
    output = probabilities @ torch.cat((prefix_v, v), dim=-2)
    return output, probabilities[..., :prefix_k.shape[-2]]


def apply_head_changes(native_read, change):
    heads = native_read.shape[1]
    single = torch.eye(heads, dtype=torch.bool, device=native_read.device)
    selected = torch.cat((single, torch.ones_like(single[:1])), dim=0)
    selected = selected[:, None, :, None, None]
    return torch.where(selected, native_read.unsqueeze(0) + change.unsqueeze(0), native_read.unsqueeze(0))


def replay_baseline(net, ids, prefixes, future):
    hidden = net.emb(ids[:, P:])
    rounds = []
    for loop, (pk, pv) in enumerate(prefixes):
        q, k, v = net.project(hidden, P, loop)
        attention, prefix_probs = suffix_attention(q, k, v, pk, pv, future)
        rounds.append((hidden, attention, prefix_probs))
        hidden = finish_block(net.blocks[0], hidden, attention)
    return net.lm(hidden), rounds


def replay_intervention(net, loop, hidden, changed_read, prefixes, future):
    variants, rows = changed_read.shape[:2]
    block = net.blocks[0]
    x = hidden.unsqueeze(0).expand(variants, *hidden.shape).flatten(0, 1)
    x = finish_block(block, x, changed_read.flatten(0, 1))
    for later in range(loop + 1, LOOPS):
        q, k, v = (a.unflatten(0, (variants, rows)) for a in net.project(x, P, later))
        pk, pv = (a.unsqueeze(0).expand(variants, *a.shape) for a in prefixes[later])
        attention, _ = suffix_attention(q, k, v, pk, pv, future)
        x = finish_block(block, x, attention.flatten(0, 1))
    return net.lm(x).unflatten(0, (variants, rows))


def nll(logp, targets):
    return -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def evaluate_batch(net, tokens, mu, basis):
    documents, tasks, _ = tokens.shape
    flat = tokens.flatten(0, 1)
    ids, targets = flat[:, :-1], flat[:, P + 1:]
    prefixes = []

    def capture(_loop, q, k, v):
        prefixes.append((k[..., :P, :].contiguous(), v[..., :P, :].contiguous()))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    traced = forward_rounds(net, ids, 0, capture)
    native_logits = net(ids)[:, P:].contiguous()
    torch.testing.assert_close(traced, native_logits, rtol=NATIVE_LOGIT_RTOL, atol=NATIVE_LOGIT_ATOL,
                               msg="Prefix capture versus native full sequence")
    for loop, (_, pv) in enumerate(prefixes):
        torch.testing.assert_close(pv[::tasks], pv[1::tasks], rtol=0, atol=1e-4,
                                   msg=f"Shared prefix V at loop {loop}")
    reference = native_logits.log_softmax(dim=-1)
    reference_probability = reference.exp()
    future = torch.ones((T, T), dtype=torch.bool, device=ids.device).triu(1)
    replay_logits, rounds = replay_baseline(net, ids, prefixes, future)
    torch.testing.assert_close(replay_logits, native_logits, rtol=NATIVE_LOGIT_RTOL, atol=NATIVE_LOGIT_ATOL,
                               msg="Lossless suffix replay versus native full sequence")
    replay_abs = (replay_logits - native_logits).abs().unflatten(0, (documents, tasks))

    losses = reference.new_empty((documents, LOOPS, HEADS + 1, len(ARMS), tasks, T))
    kls = torch.empty_like(losses)
    read_errors = reference.new_empty((documents, LOOPS, HEADS, len(ARMS)))
    value_errors = torch.empty_like(read_errors)
    energy = []
    for loop, (hidden, attention, prefix_probs) in enumerate(rounds):
        _, pv = prefixes[loop]
        original = pv[::tasks]
        z = (original - mu[loop].unsqueeze(-2)) @ basis[loop]
        energy.append(torch.stack((energy_components(original), energy_components(z[..., 33:])), dim=-2))
        for arm_index, arm in enumerate(ARMS):
            decoded = decode(encode(z, arm), arm, mu[loop], basis[loop])
            value_errors[:, loop, :, arm_index] = squared_norm(decoded - original).mean(dim=-1)
            delta = prefix_probs @ (decoded.repeat_interleave(tasks, dim=0) - pv)
            read_errors[:, loop, :, arm_index] = squared_norm(delta).unflatten(0, (documents, tasks)).mean(dim=(1, 3))
            changed = apply_head_changes(attention, delta)
            logits = replay_intervention(net, loop, hidden, changed, prefixes, future)
            candidate = logits.log_softmax(dim=-1)
            arm_nll = nll(candidate, targets.unsqueeze(0).expand(HEADS + 1, -1, -1))
            arm_kl = (reference_probability * (reference - candidate)).sum(dim=-1)
            losses[:, loop, :, arm_index] = arm_nll.unflatten(1, (documents, tasks)).transpose(0, 1)
            kls[:, loop, :, arm_index] = arm_kl.unflatten(1, (documents, tasks)).transpose(0, 1)

    output = {"nll": losses, "kl": kls, "full": nll(reference, targets).unflatten(0, (documents, tasks)),
              "energy": torch.stack(energy, dim=1), "read_mse": read_errors, "v_mse": value_errors,
              "replay_max_abs_logit_error": replay_abs.amax(dim=(1, 2, 3)),
              "replay_mean_abs_logit_error": replay_abs.mean(dim=(1, 2, 3))}
    return {name: finite_numpy(name, value) for name, value in output.items()}


def finite_numpy(name, value):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {name}")
    return value.cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=EVAL_ROWS)
    args = parser.parse_args()
    if args.batch <= 0 or not 1 <= args.limit <= EVAL_ROWS:
        parser.error("Expected a positive batch and --limit between 1 and 512")

    cal, tokens, docs = load_panel(args.panel)
    tokens, docs = tokens[:args.limit], docs[:args.limit]
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["kind"] != "loop" or config["passes"] != LOOPS or config["heads"] != HEADS or config["width"] != HEADS * DIM:
        raise ValueError("Expected the author's six-pass Loop checkpoint")
    seed = config["seed"]
    net = AuthorLoop()
    net.load_state_dict(state["model"], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    net = net.to(device=device, dtype=torch.float32).eval()
    mu, basis, spectrum = calibrate(net, cal, args.batch, device)
    pca = {"mu": finite_numpy("mu", mu), "U": finite_numpy("U", basis), "spectrum": finite_numpy("spectrum", spectrum)}
    mu, basis = mu.float(), basis.float()

    batches = []
    for start in range(0, len(tokens), args.batch):
        selected = tokens[start:start + args.batch]
        batches.append(evaluate_batch(net, device_tokens(selected, device), mu, basis))
        print(f"evaluated {start + len(selected)}/{len(tokens)} documents", flush=True)
    output = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    with args.out.open("xb") as stream:
        np.savez(stream, doc_ids=docs, tokens=tokens, seed=np.array(seed), arms=np.asarray(ARMS),
                 energy_sets=np.array(["raw_v", "centered_pc34_to64"]), energy_metrics=np.asarray(ENERGY_NAMES),
                 pca_n_positions=np.array(len(cal) * P), code_bytes=np.array(CODE_BYTES), **pca, **output)


if __name__ == "__main__":
    main()
