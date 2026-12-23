"""Measure the last-loop read effect of same-token sources in different contexts."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

from v6score import disable_tf32, load_net


LAST_LOOP = 9
FIELDS = ('row', 'i', 'j', 't', 'x', 'm')
NAMES = ('native', 'swap_F', 'swap_V0', 'different_token', 'same_position_context')
FORBIDDEN = {160: (0, 52), 384: (50256,)}


def pairs(rows, buckets, forbidden):
    """Return one fixed question per eligible row, using zero-based indices."""
    forbidden = set(forbidden)
    questions = []
    for row_no, row in enumerate(rows):
        same_context = {}
        by_token = {}
        by_bucket = {}
        for t in range(18, len(row)):
            s = t - 16
            token = row[s]
            if token not in forbidden:
                by_bucket.setdefault(buckets[token], []).append(s)
                left, right = row[s - 2:s]
                if left not in forbidden and right not in forbidden:
                    same_context[token, left, right] = s
                    by_token.setdefault(token, {})[right] = s
            if t < 64:
                continue
            left, right, x = row[t - 2:t + 1]
            if x in forbidden or left in forbidden or right in forbidden or buckets[x] < 1:
                continue
            i = same_context.get((x, left, right))
            if i is None:
                continue
            j = max((s for last, s in by_token[x].items() if last != right), default=-1)
            if j == -1:
                continue
            m = next((s for s in reversed(by_bucket[buckets[x]]) if row[s] != x), -1)
            questions.append((row_no, i, j, t, x, m))
            break
    table = np.asarray(questions, dtype=np.int64).reshape(-1, len(FIELDS))
    return dict(zip(FIELDS, table.T, strict=True))


def at_position(values, position):
    return values[torch.arange(len(position), device=position.device), :, position]


def query_weights(q, k, position):
    """Independently compute the global causal L9 weights at one query per row."""
    query = at_position(q, position)
    keys = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = torch.einsum('bhd,bhsd->bhs', query, keys) * (q.shape[-1] ** -0.5)
    future = torch.arange(k.shape[-2], device=k.device) > position[:, None]
    return scores.masked_fill(future[:, None], -torch.inf).softmax(dim=-1)


def swap_delta(weights, values, i, j):
    ai = weights.gather(-1, i[:, None, None].expand(-1, weights.shape[1], 1))
    aj = weights.gather(-1, j[:, None, None].expand_as(ai))
    return (ai - aj) * (at_position(values, j) - at_position(values, i))


def forward_l9(net, ids, position, read):
    """Run a full forward and retain only the logits at the selected query positions."""
    def attention(loop, q, k, values, mask, window, native):
        if loop == LAST_LOOP:
            return read(q, k, values, mask, native)
        return native(q, k, values, mask)

    previous = net.attention_transform
    try:
        net.attention_transform = attention
        return at_position(net(ids).unsqueeze(1), position).squeeze(1)
    finally:
        net.attention_transform = previous


def target_nll(logits, target):
    return -logits.log_softmax(dim=-1, dtype=torch.float32).gather(-1, target[:, None]).squeeze(-1)


@torch.inference_mode()
def measure_batch(net, ids, i, j, t, x, m):
    query = t - 1
    row = torch.arange(len(ids), device=ids.device)
    repeats = net.h // net.hkv
    captured = {}

    def capture(q, k, values, mask, native):
        captured['weights'] = query_weights(q, k, query)
        captured['values'] = values.repeat_interleave(repeats, dim=1)
        captured['read'] = native(q, k, values, mask)
        return captured['read']

    baseline = target_nll(forward_l9(net, ids, query, capture), x)
    weights, values = captured['weights'], captured['values']
    ai, aj = weights[row, :, i], weights[row, :, j]
    v0, fused = values.split(net.dh, dim=-1)
    swap_f = swap_delta(weights, fused, i, j)
    swap_v0 = swap_delta(weights, v0, i, j)
    zero = torch.zeros_like(swap_f)

    has_m = m >= 0
    different = torch.zeros_like(at_position(values, i))
    different[has_m] = ai[has_m, :, None] * (at_position(values[has_m], m[has_m])
                                              - at_position(values[has_m], i[has_m]))

    donor = ids.clone()
    donor[row, i - 2] = ids[row, j - 2]
    donor[row, i - 1] = ids[row, j - 1]

    def capture_donor(q, k, values, mask, native):
        captured['donor_f'] = at_position(values[..., net.dh:], i)
        return native(q, k, values, mask)

    forward_l9(net, donor, query, capture_donor)
    donor_f = captured['donor_f'].repeat_interleave(repeats, dim=1)
    context_delta = ai[..., None] * (donor_f - at_position(fused, i))

    def replay(delta):
        def read(q, k, values, mask, native):
            output = captured['read'].clone()
            output[row, :, query] += delta
            return output

        return target_nll(forward_l9(net, ids, query, read), x)

    nll = torch.stack((baseline, replay(torch.cat((zero, swap_f), dim=-1)),
                       replay(torch.cat((swap_v0, zero), dim=-1)),
                       replay(different).masked_fill(~has_m, torch.nan),
                       replay(torch.cat((zero, context_delta), dim=-1))), dim=-1)
    return dict(ai=ai, aj=aj, read_diff_norm=swap_f.norm(dim=-1),
                Fij_diff_norm=(at_position(fused, i) - at_position(fused, j)).norm(dim=-1),
                V0_swap_max_abs=swap_v0.abs().amax(dim=(1, 2)),
                V0_pair_max_abs=(at_position(v0, i) - at_position(v0, j)).abs().amax(dim=(1, 2)),
                nll=nll, correct_prob=(-nll).exp())


@torch.inference_mode()
def run(net, rows, buckets, batch, device='cuda'):
    device = torch.device(device)
    disable_tf32(device)
    questions = pairs(rows, buckets, FORBIDDEN[net.d])
    count = len(questions['row'])
    result = {key: np.empty((count, net.h), dtype=np.float32)
              for key in ('ai', 'aj', 'read_diff_norm', 'Fij_diff_norm')}
    for key in ('V0_swap_max_abs', 'V0_pair_max_abs'):
        result[key] = np.empty(count, dtype=np.float32)
    for key in ('nll', 'correct_prob'):
        result[key] = np.empty((count, len(NAMES)), dtype=np.float32)
    for start in range(0, count, batch):
        window = slice(start, start + batch)
        ids = torch.as_tensor(rows[questions['row'][window]], dtype=torch.long, device=device)
        indices = [torch.as_tensor(questions[key][window], device=device) for key in FIELDS[1:]]
        with torch.autocast(device_type=device.type, enabled=False):
            batch_result = measure_batch(net, ids, *indices)
        for key, value in batch_result.items():
            result[key][window] = value.cpu().numpy()
    return dict(**questions, **result, names=np.asarray(NAMES), has_m=questions['m'] >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    net = load_net(args.ckpt)
    rows = np.load(args.rows, mmap_mode='r')
    buckets = np.load(args.buckets)
    result = run(net, rows, buckets, args.batch)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(sys.argv))


if __name__ == '__main__':
    main()
