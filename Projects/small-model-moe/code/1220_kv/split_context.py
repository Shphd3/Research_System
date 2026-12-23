"""Recheck context swaps with independently evaluated prefix and suffix FFNs."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import context_swap as ctx
from v6score import load_net, score


@contextmanager
def separated(net, start):
    """Split each native FFN call at the same token position in eval mode."""
    ffn = net.ffn
    if net.training or ffn.training:
        raise ValueError('Separated FFN requires eval mode')
    if start <= 0:
        raise ValueError('FFN split must leave a nonempty prefix and suffix')
    native = ffn.forward
    attention, fusion = net.attention_transform, net.fusion_transform

    def forward(x, step_idx, shared_stage_idx):
        if net.training or ffn.training:
            raise ValueError('Separated FFN requires eval mode')
        if start >= x.shape[1]:
            raise ValueError('FFN split must leave a nonempty prefix and suffix')
        prefix = native(x[:, :start], step_idx, shared_stage_idx)
        suffix = native(x[:, start:], step_idx, shared_stage_idx)
        return torch.cat((prefix, suffix), dim=1)

    try:
        with patch.object(ffn, 'forward', new=forward):
            yield
    finally:
        net.attention_transform, net.fusion_transform = attention, fusion


def run_panel(net, rows, donors, buckets, start=256, width=64, batch=8, device='cuda'):
    with separated(net, start):
        result = ctx.score_panel(net, rows, donors, buckets, start=start, width=width,
                                 batch=batch, device=device)

    def split_forward(model, ids):
        with separated(model, start):
            return model(ids)

    comparison = score(net, rows, buckets, {'split': split_forward}, batch, device=device)
    result.update({f'unsplit_vs_split_{key}': value for key, value in comparison.items()})
    result['unsplit_vs_split_nll_delta'] = comparison['nll'][1] - comparison['nll'][0]
    result['unsplit_vs_split_panel_baseline_nll_delta'] = comparison['nll'][1] - result['nll'][0]
    return result


def write_checked(out, result, command):
    """Preserve the unmodified scores and discrepancies before strict checks."""
    with out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(command))
    prefix_error = np.abs(result['prefix_max_abs']).max()
    v0_error = np.abs(result['v0_max_abs']).max()
    baseline_error = np.abs(result['unsplit_vs_split_panel_baseline_nll_delta']).max()
    if prefix_error != 0 or v0_error != 0 or baseline_error != 0:
        raise AssertionError(f'Strict split replay failed: prefix max error={prefix_error:.9g}, '
                             f'V0 max error={v0_error:.9g}, split native NLL max error={baseline_error:.9g}. '
                             f'Diagnostics saved to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--donors', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--start', type=int, default=256)
    parser.add_argument('--width', type=int, default=64)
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
    result = run_panel(net, rows[:args.limit], donors[:args.limit], np.load(args.buckets),
                       start=args.start, width=args.width, batch=args.batch)
    write_checked(args.out, result, sys.argv)


if __name__ == '__main__':
    main()
