"""Factor L4 and L6 K projections and fused-value updates on frozen V6."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from v6score import load_net, score


PREVIOUS_WRITE = {4: 2, 6: 4}
K_MODES = ('K_oo', 'K_on', 'K_no', 'K_nn')
F_MODES = ('F_old', 'F_insert', 'F_reweight', 'F_native', 'F_input', 'F_two')
CLI_MODES = tuple(f'{write}{mode}' for write in PREVIOUS_WRITE for mode in (*K_MODES, *F_MODES)) + ('6F_swap4',)


def fused_candidate(mode, previous, fused, raw_slots, gates, old_input_value):
    latest = raw_slots[-1]
    latest_gate = gates[..., -1:]
    match mode:
        case 'F_native':
            return fused
        case 'F_old':
            return previous
        case 'F_insert':
            return previous + latest_gate * (latest - previous)
        case 'F_reweight':
            return fused - latest_gate * (latest - previous)
        case 'F_input':
            return fused + latest_gate * (old_input_value - latest)
        case 'F_two':
            first_gate = gates[..., :1]
            total = first_gate + latest_gate
            return (first_gate / total) * raw_slots[0] + (latest_gate / total) * latest
        case 'F_swap4':
            # Native L6 raw slots are V0, V1, V2, V4, V6 in that order.
            return fused + gates[..., 3:4] * (raw_slots[2] - raw_slots[3])
    raise ValueError(f'Unknown fusion mode {mode!r}')


def factor_forward(net, ids, write, mode):
    """Intervene once at the specified write and propagate through native readers."""
    previous_write = PREVIOUS_WRITE[write]
    project = net._proj_kv
    old_xn = old_input_value = previous_fused = None
    swap_key = mode in K_MODES

    def project_kv(xn, cos, sin, wk, wv, loop_t, b_idx):
        nonlocal old_xn, old_input_value
        if loop_t == previous_write:
            old_xn = xn
        k, v = project(xn, cos, sin, wk, wv, loop_t, b_idx)
        if loop_t != write:
            return k, v
        if mode == 'F_input':
            _, old_input_value = project(old_xn, cos, sin, wk, wv, loop_t, b_idx)
        else:
            source = old_xn if mode[-2] == 'o' else xn
            projection = previous_write if mode[-1] == 'o' else write
            block = net.body_layer_map[projection - 1]
            k, _ = project(source, cos, sin, net.body_wk[block], net.body_wv[block], projection, block)
        return k, v

    def fuse(loop, v0, raw_slots, gates, fused):
        nonlocal previous_fused
        if loop == previous_write:
            previous_fused = fused
        if loop == write:
            return fused_candidate(mode, previous_fused, fused, raw_slots, gates, old_input_value)
        return fused

    if swap_key:
        with patch.object(net, '_proj_kv', new=project_kv):
            return net(ids)
    with patch.object(net, 'fusion_transform', new=fuse):
        if mode == 'F_input':
            with patch.object(net, '_proj_kv', new=project_kv):
                return net(ids)
        return net(ids)


@torch.inference_mode()
def check_controls(net, ids):
    reference = net(ids)
    for write in PREVIOUS_WRITE:
        for mode in ('K_nn', 'F_native'):
            actual = factor_forward(net, ids, write, mode)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0,
                                       msg=f'L{write} {mode} vs. native logits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=CLI_MODES, required=True)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    net = load_net(args.ckpt)
    rows = np.load(args.rows, mmap_mode='r')[:args.limit]
    buckets = np.load(args.buckets)
    ids = torch.tensor(rows[:args.batch, :-1], dtype=torch.long, device='cuda')
    check_controls(net, ids)
    methods = {name: partial(factor_forward, write=int(name[0]), mode=name[1:]) for name in args.modes}
    result = score(net, rows, buckets, methods, args.batch)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(sys.argv), step=np.asarray(net.checkpoint_step))


if __name__ == '__main__':
    main()
