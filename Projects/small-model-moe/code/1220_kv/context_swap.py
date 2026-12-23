"""Replay same-position V6 writes from counterfactual document prefixes."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys

import numpy as np
import torch

from v6score import disable_tf32, load_net, score
from v6cache import SOURCE


WRITES = (4, 6)
OBJECTS = ('K4', 'F4', 'K6', 'F6')


def donor_input(host, donor, start, width, gap):
    """Keep the host BOS and every token outside the selected donor prefix."""
    end = start + width if gap == 'other' else max(1, start - gap)
    ids = host.clone()
    ids[:, 1:end] = donor[:, 1:end]
    return ids


def capture_path(net, ids, start, width, details=True):
    """Return native logits and independent copies of just the selected source span."""
    span = slice(start, start + width)
    records = {write: {} for write in WRITES}

    def clip(value):
        return value[:, :, span].clone(memory_format=torch.contiguous_format)

    def attention(loop, q, k, values, mask, window, native):
        if loop in records:
            v0, fused = values.split(net.dh, dim=-1)
            record = records[loop]
            record['K'], record['F'] = clip(k), clip(fused)
            if details:
                record['V0'] = clip(v0)
        return native(q, k, values, mask)

    def fusion(loop, v0, raw_slots, gates, fused):
        if loop in records:
            records[loop]['raw'] = tuple(clip(value) for value in raw_slots)
            records[loop]['gates'] = clip(gates)
        return fused

    previous_attention, previous_fusion = net.attention_transform, net.fusion_transform
    try:
        net.attention_transform = attention
        net.fusion_transform = fusion if details else None
        return net(ids), records
    finally:
        net.attention_transform, net.fusion_transform = previous_attention, previous_fusion


def replace_forward(net, ids, write, side, start, replacement):
    """Substitute one attention-side span for the readers of one write."""
    span = slice(start, start + replacement.shape[-2])
    changed = None

    def attention(loop, q, k, values, mask, window, native):
        nonlocal changed
        if SOURCE[loop] == write:
            if loop == write:
                if side == 'K':
                    changed = k.clone()
                    changed[:, :, span] = replacement
                else:
                    changed = values.clone()
                    changed[:, :, span, net.dh:] = replacement
            if side == 'K':
                k = changed
            else:
                values = changed
        return native(q, k, values, mask)

    previous = net.attention_transform
    try:
        net.attention_transform = attention
        return net(ids)
    finally:
        net.attention_transform = previous


def combine_values(gates, raw):
    return sum(gates[..., index:index + 1] * value for index, value in enumerate(raw))


def interventions(host, donors, gaps):
    for gap in (*gaps, 'other'):
        tag = 'other' if gap == 'other' else f'g{gap}'
        donor = donors[gap]
        for write in WRITES:
            for side in ('K', 'F'):
                yield f'{tag}_{side}{write}', write, side, donor[write][side]
        if gap in (0, 128):
            yield f'{tag}_G6', 6, 'F', combine_values(donor[6]['gates'], host[6]['raw'])
            yield f'{tag}_V6all', 6, 'F', combine_values(host[6]['gates'], donor[6]['raw'])


def source_diagnostics(host, donors, gaps):
    pairs = [(write, side) for write in WRITES for side in ('K', 'F')]

    def squared(value):
        return value.double().square().sum(dim=(2, 3))

    energy = torch.stack([squared(host[write][side]) for write, side in pairs], dim=1)
    delta = torch.stack([torch.stack([squared(donors[gap][write][side] - host[write][side])
                                      for write, side in pairs], dim=1) for gap in gaps], dim=1)
    v0_error = torch.stack([
        torch.stack([(donors[gap][write]['V0'] - host[write]['V0']).abs().amax(dim=(1, 2, 3))
                     for write in WRITES], dim=1) for gap in gaps
    ], dim=1)
    return {'source_delta_sq': delta, 'source_energy_sq': energy[:, None].expand_as(delta),
            'v0_max_abs': v0_error}


def score_block(net, rows, donors, buckets, gaps, start, width, device):
    ids = torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device)
    donor_ids = torch.as_tensor(donors[:, :-1], dtype=torch.long, device=device)
    captures = {}
    with torch.autocast(device_type=device.type, enabled=False):
        for gap in (*gaps, 'other'):
            _, captures[gap] = capture_path(net, donor_input(ids, donor_ids, start, width, gap),
                                           start, width, details=gap != 'other')
            del _
        logits, host = capture_path(net, ids, start, width)

    diagnostics = source_diagnostics(host, captures, gaps)
    reference_prefix = logits[:, :start].clone()
    cached_native = [logits]
    del logits
    max_errors = [torch.zeros(len(rows), dtype=torch.float32, device=device)]
    sum_errors = [torch.zeros(len(rows), dtype=torch.float64, device=device)]

    def use_native(_ids):
        return cached_native.pop()

    def checked_forward(_net, inputs, write, side, replacement):
        candidate = replace_forward(net, inputs, write, side, start, replacement)
        error = (candidate[:, :start] - reference_prefix).abs()
        max_errors.append(error.amax(dim=(1, 2)))
        sum_errors.append(error.sum(dim=(1, 2), dtype=torch.float64))
        return candidate

    methods = {name: partial(checked_forward, write=write, side=side, replacement=value)
               for name, write, side, value in interventions(host, captures, gaps)}
    result = score(use_native, rows, buckets, methods, batch=len(rows), device=device)
    return {**result, **{key: tensor.cpu().numpy() for key, tensor in diagnostics.items()},
            'prefix_max_abs': torch.stack(max_errors).cpu().numpy(),
            'prefix_sum_abs': torch.stack(sum_errors).cpu().numpy()}


@torch.inference_mode()
def score_panel(net, rows, donors, buckets, gaps=(0, 32, 128), start=256, width=64, batch=8, device='cuda'):
    """Score the same shifted targets in all arms and retain batch-local source evidence.

    Source arrays are [document, same-token gap, object, KV head]. V0 errors are
    [document, same-token gap, write]. Prefix errors are [arm, document] and cover
    query indices strictly before start, over the full vocabulary.
    """
    if donors.shape[1] != rows.shape[1] or len(donors) < len(rows):
        raise ValueError('Each host needs a donor row of the same length')
    if start < 1 or width < 1 or start + width > rows.shape[1] - 1:
        raise ValueError('The source span must fit within the teacher-forcing input')
    device = torch.device(device)
    disable_tf32(device)
    gaps = tuple(gaps)
    chunks = []
    for offset in range(0, len(rows), batch):
        block = slice(offset, offset + batch)
        chunks.append(score_block(net, rows[block], donors[block], buckets, gaps, start, width, device))

    result = {'names': chunks[0]['names']}
    for key in ('targets', 'bucket', 'nll', 'kl', 'hit', 'flip'):
        axis = 0 if key in ('targets', 'bucket') else 1
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=axis)
    result['seconds'] = np.stack([chunk['seconds'] for chunk in chunks]).sum(axis=0)
    for key in ('source_delta_sq', 'source_energy_sq', 'v0_max_abs'):
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=0)
    for key in ('prefix_max_abs', 'prefix_sum_abs'):
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=1)
    result.update(gaps=np.asarray(gaps, dtype=np.int64), objects=np.asarray(OBJECTS),
                  writes=np.asarray(WRITES), start=np.asarray(start), width=np.asarray(width))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--donors', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    if args.rows.samefile(args.donors):
        raise ValueError('The CLI requires separate host and donor document panels')
    rows = np.load(args.rows, mmap_mode='r')
    donors = np.load(args.donors, mmap_mode='r')
    if not 0 < args.limit <= min(len(rows), len(donors)):
        raise ValueError('Both panels must cover the requested positive limit')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    net = load_net(args.ckpt)
    result = score_panel(net, rows[:args.limit], donors[:args.limit], np.load(args.buckets), batch=args.batch)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(sys.argv))
    prefix_error = result['prefix_max_abs'].max()
    v0_error = result['v0_max_abs'].max()
    if prefix_error != 0 or v0_error != 0:
        raise AssertionError(f'Strict replay failed: prefix max error={prefix_error:.9g}, '
                             f'same-token V0 max error={v0_error:.9g}. Diagnostics saved to {args.out}')


if __name__ == '__main__':
    main()
