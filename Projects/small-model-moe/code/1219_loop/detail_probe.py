"""Probe local V detail and context dependence in the frozen author Loop."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from replay import AuthorLoop, LOOPS, NATIVE_LOGIT_ATOL, NATIVE_LOGIT_RTOL, P, T, finish_block, forward_rounds
from value_test import (
    DIM, EVAL_ROWS, GROUP_SIZE, HEADS, device_tokens, finite_numpy, grouped, load_panel,
    nll, replay_baseline, replay_intervention, squared_norm, suffix_attention,
)


ARMS = ('drop', 'shift', 'sign', 'matched')
RANGES = (('far', slice(0, 32)), ('mid', slice(128, 160)), ('near', slice(223, 255)))
SIGN_DRAWS = 8


def sign_table():
    generator = torch.Generator(device='cpu').manual_seed(1219)
    return torch.randint(0, 2, (SIGN_DRAWS, HEADS, DIM), generator=generator).mul_(2).sub_(1)


def local_detail(values):
    blocks = grouped(values, interleaved=False)
    means = blocks.mean(dim=-2, keepdim=True)
    residuals = blocks - means
    pooled = means.expand_as(blocks).flatten(-3, -2)
    shifted = residuals.roll(GROUP_SIZE // 2, dims=-2)
    return pooled, residuals.flatten(-3, -2), shifted.flatten(-3, -2)


def read_errors(prefix_probs, residuals, shifted_residuals, signs):
    drop = -(prefix_probs @ residuals)
    shift = -(prefix_probs @ shifted_residuals)
    signed = drop.unsqueeze(0) * signs[:, None, :, None, :]
    drop2 = squared_norm(drop)
    torch.testing.assert_close(squared_norm(signed), drop2.expand_as(signed[..., 0]), rtol=0, atol=0,
                               msg='Sign intervention must preserve each head/query norm')
    shift2 = squared_norm(shift)
    if (shift2 == 0).any():
        raise ValueError('Cannot norm-match a zero shifted read error')
    matched = shift * (drop2.sqrt() / shift2.sqrt()).unsqueeze(-1)
    return torch.cat((drop[None], shift[None], signed, matched[None]), dim=0)


def summarize_arms(values):
    return torch.stack((values[0], values[1], values[2:-1].mean(dim=0), values[-1]), dim=-1)


def swapped_prefix(prefix, span):
    changed = prefix.clone()
    changed[:, span] = prefix[:, span].roll(1, dims=0)
    return changed


def last_kv(net, prefix):
    hidden = net.emb(prefix)
    block = net.blocks[0]
    rounds = []
    for loop in range(LOOPS):
        q, k, v = net.project(hidden, 0, loop)
        rounds.append(torch.stack((k[..., -1, :], v[..., -1, :]), dim=1))
        if loop + 1 < LOOPS:
            hidden = finish_block(block, hidden, F.scaled_dot_product_attention(q, k, v, is_causal=True))
    return torch.stack(rounds, dim=1)  # document, loop, KV, head, channel


def context_sensitivity(net, prefix):
    native = last_kv(net, prefix)
    denominator = native.square().sum(dim=(-2, -1))
    effects = []
    for _, span in RANGES:
        changed = last_kv(net, swapped_prefix(prefix, span))
        torch.testing.assert_close(changed[:, 0], native[:, 0], rtol=0, atol=0,
                                   msg='Round 1 K/V at the unchanged final token')
        effects.append((changed - native).square().sum(dim=(-2, -1)) / denominator)
    return torch.stack(effects, dim=2)


def evaluate_batch(net, tokens, signs):
    documents, tasks, _ = tokens.shape
    flat = tokens.flatten(0, 1)
    ids, targets = flat[:, :-1], flat[:, P + 1:]
    prefixes = []

    def capture(_loop, q, k, v):
        prefixes.append((k[..., :P, :].contiguous(), v[..., :P, :].contiguous()))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    traced = forward_rounds(net, ids, 0, capture)
    native = net(ids)[:, P:].contiguous()
    torch.testing.assert_close(traced, native, rtol=NATIVE_LOGIT_RTOL, atol=NATIVE_LOGIT_ATOL,
                               msg='Prefix capture versus native full sequence')
    future = torch.ones((T, T), dtype=torch.bool, device=ids.device).triu(1)
    baseline, rounds = replay_baseline(net, ids, prefixes, future)
    torch.testing.assert_close(baseline, native, rtol=NATIVE_LOGIT_RTOL, atol=NATIVE_LOGIT_ATOL,
                               msg='Lossless suffix replay versus native full sequence')

    reference = native.log_softmax(dim=-1)
    probability = reference.exp()
    full = nll(reference, targets)
    abs_error = (baseline - native).abs().unflatten(0, (documents, tasks))
    scores = {name: [] for name in ('kl', 'dnll', 'read2')}
    for loop, (hidden, attention, prefix_probs) in enumerate(rounds):
        pk, pv = prefixes[loop]
        pooled, residuals, shifted_residuals = local_detail(pv)
        delta = read_errors(prefix_probs, residuals, shifted_residuals, signs)
        q, k, v = net.project(hidden, P, loop)
        direct, _ = suffix_attention(q, k, v, pk, pooled, future)
        torch.testing.assert_close(direct, attention + delta[0], rtol=NATIVE_LOGIT_RTOL,
                                   atol=NATIVE_LOGIT_ATOL, msg=f'Group means versus drop at round {loop + 1}')

        logits = replay_intervention(net, loop, hidden, attention.unsqueeze(0) + delta, prefixes, future)
        candidate = logits.log_softmax(dim=-1)
        variants_targets = targets.unsqueeze(0).expand(candidate.shape[0], -1, -1)
        kl = (probability * (reference - candidate)).sum(dim=-1)
        dnll = nll(candidate, variants_targets) - full
        read2 = squared_norm(delta).sum(dim=-2)
        for name, values in zip(scores, (kl, dnll, read2), strict=True):
            scores[name].append(summarize_arms(values).unflatten(0, (documents, tasks)))

    result = {name: torch.stack(rounds, dim=1) for name, rounds in scores.items()}
    result.update(full=full.unflatten(0, (documents, tasks)),
                  context2=context_sensitivity(net, tokens[:, 0, :P]),
                  replay_max_abs_logit_error=abs_error.amax(dim=(1, 2, 3)),
                  replay_mean_abs_logit_error=abs_error.mean(dim=(1, 2, 3)))
    return {name: finite_numpy(name, value) for name, value in result.items()}


def batch_slices(count, batch):
    start = 0
    while start < count:
        stop = min(start + batch, count)
        if count - stop == 1:
            stop = count
        yield slice(start, stop)
        start = stop


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    if args.batch < 2 or not 2 <= args.limit <= EVAL_ROWS:
        parser.error(f'Expected --batch >= 2 and --limit between 2 and {EVAL_ROWS}')

    _, tokens, docs = load_panel(args.panel)
    tokens, docs = tokens[:args.limit], docs[:args.limit]
    state = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    cfg = state['config']
    if cfg['kind'] != 'loop' or cfg['passes'] != LOOPS or cfg['heads'] != HEADS or cfg['width'] != HEADS * DIM:
        raise ValueError("Expected the author's six-pass Loop checkpoint")
    net = AuthorLoop()
    net.load_state_dict(state['model'], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    net = net.to(device=device, dtype=torch.float32).eval()
    signs = sign_table()
    device_signs = signs.to(device)

    batches, donors = [], []
    for span in batch_slices(len(tokens), args.batch):
        batches.append(evaluate_batch(net, device_tokens(tokens[span], device), device_signs))
        donors.append(np.roll(docs[span], 1))
        print(f'evaluated {span.stop}/{len(tokens)} documents', flush=True)
    output = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    with args.out.open('xb') as stream:
        np.savez(stream, tokens=tokens, doc_ids=docs, donor_doc_ids=np.concatenate(donors),
                 seed=cfg['seed'], signs=signs.numpy(), arms=np.asarray(ARMS),
                 ranges=np.asarray([name for name, _ in RANGES]), kv=np.array(['K', 'V']), **output)


if __name__ == '__main__':
    main()
