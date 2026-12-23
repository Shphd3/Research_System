"""Fit shared low-rank value codes for V6 writes F4 and F6."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from v6score import disable_tf32, load_net


READERS = {4: (4, 5), 6: (6, 7, 8, 9)}
WRITE_FOR = {reader: write for write, readers in READERS.items() for reader in readers}
MODES = {
    'source': ('source', False),
    'source_cond': ('source', True),
    'read': ('read', False),
    'read_cond': ('read', True),
    'shuffled': ('shuffled', True),
    'pooled_cond': ('read', True),
    'read_norm': ('read_norm', False),
    'read_norm_cond': ('read_norm', True),
}


def pair_gram(x, y):
    paired = torch.cat((x, y), dim=-1).transpose(0, 1).flatten(1, 2)
    return (paired.transpose(-2, -1) @ paired).double()


@torch.inference_mode()
def fit_stats(net, rows, batch, device='cuda'):
    """Accumulate uncentered per-head Gram matrices over native trajectories."""
    device = torch.device(device)
    disable_tf32(device)

    def empty(heads):
        return torch.zeros((heads, 2 * net.dh, 2 * net.dh), device=device, dtype=torch.float64)

    stats = {
        write: {'source': empty(net.hkv),
                **{key: {reader: empty(net.h) for reader in readers}
                   for key in ('read', 'shuffled', 'read_norm')}}
        for write, readers in READERS.items()
    }

    def collect(loop, q, k, values, mask, window, native):
        original = native(q, k, values, mask)
        if loop in WRITE_FOR:
            write = WRITE_FOR[loop]
            record = stats[write]
            if loop == write:
                record['source'].add_(pair_gram(*values.split(net.dh, dim=-1)))
            x, y = original.split(net.dh, dim=-1)
            record['read'][loop].add_(pair_gram(x, y))
            record['shuffled'][loop].add_(pair_gram(x.roll(1, dims=0), y))
            scale = (y.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            record['read_norm'][loop].add_(pair_gram(x / scale, y / scale))
        return original

    previous = net.attention_transform
    try:
        net.attention_transform = collect
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(rows), batch):
                ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
                net(ids)
    finally:
        net.attention_transform = previous

    return {write: {'source': record['source'].cpu(),
                    **{key: {reader: gram.cpu() for reader, gram in record[key].items()}
                       for key in ('read', 'shuffled', 'read_norm')}}
            for write, record in stats.items()}


def regression(gram, conditioned):
    d = gram.shape[-1] // 2
    xx, xy = gram[..., :d, :d], gram[..., :d, d:]
    yy = gram[..., d:, d:]
    if conditioned:
        ridge = 1e-5 * xx.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        eye = torch.eye(d, dtype=gram.dtype, device=gram.device)
        b = torch.linalg.solve(xx + ridge[..., None, None] * eye, xy)
        bt = b.transpose(-2, -1)
        cross = bt @ xy
        return b, yy - cross - cross.transpose(-2, -1) + bt @ xx @ b
    return None, yy


def solve(stats, mode, rank):
    """Solve in CPU FP64, returning FP32 encoders and reader-specific complements."""
    kind, conditioned = MODES[mode]
    plan = {}
    for write, record in stats.items():
        readers = READERS[write]
        hkv, twice_d, _ = record['source'].shape
        d = twice_d // 2
        repeats = record['read'][readers[0]].shape[0] // hkv
        if kind == 'source':
            b, residual = regression(record['source'].to(device='cpu', dtype=torch.float64), conditioned)
            fits = {} if b is None else {reader: b.repeat_interleave(repeats, dim=0) for reader in readers}
        else:
            grams = {reader: record[kind][reader].to(device='cpu', dtype=torch.float64) for reader in readers}
            if mode == 'pooled_cond':
                pooled = torch.stack(tuple(grams.values())).sum(dim=0)
                b, residual = regression(pooled.unflatten(0, (hkv, repeats)).sum(dim=1), True)
                fits = {reader: b.repeat_interleave(repeats, dim=0) for reader in readers}
            else:
                solved = {reader: regression(gram, conditioned) for reader, gram in grams.items()}
                fits = {reader: pair[0] for reader, pair in solved.items()} if conditioned else {}
                total = torch.stack([pair[1] for pair in solved.values()]).sum(dim=0)
                residual = total.unflatten(0, (hkv, repeats)).sum(dim=1)

        residual = (residual + residual.transpose(-2, -1)) * 0.5
        _, vectors = torch.linalg.eigh(residual)
        e = vectors.narrow(-1, d - rank, rank)
        if conditioned:
            complement = torch.eye(d, dtype=torch.float64) - e @ e.transpose(-2, -1)
            complement = complement.repeat_interleave(repeats, dim=0)
            c = {reader: (fits[reader] @ complement).float() for reader in readers}
        else:
            c = dict.fromkeys(readers)
        plan[write] = {'E': e.float(), 'C': c}
    return plan


def move_plan(plan, device, dtype=torch.float32):
    return {write: {'E': item['E'].to(device=device, dtype=dtype),
                    'C': {reader: None if c is None else c.to(device=device, dtype=dtype)
                          for reader, c in item['C'].items()}}
            for write, item in plan.items()}


@torch.inference_mode()
def cond_forward(net, ids, plan):
    """Encode each selected fused write once and reconstruct after each read."""
    codes = {}
    decoders = {write: item['E'].repeat_interleave(net.h // net.hkv, dim=0).transpose(-2, -1)
                for write, item in plan.items()}

    def attend(loop, q, k, values, mask, window, native):
        write = WRITE_FOR.get(loop)
        if write not in plan:
            return native(q, k, values, mask)
        v0, fused = values.split(net.dh, dim=-1)
        item = plan[write]
        if loop == write:
            codes[write] = fused @ item['E']
        z = codes[write]
        read = native(q, k, torch.cat((v0, z), dim=-1), mask)
        x, az = read.split((net.dh, z.shape[-1]), dim=-1)
        restored = az @ decoders[write]
        c = item['C'][loop]
        if c is not None:
            restored = x @ c + restored
        return torch.cat((x, restored), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        return net(ids)
    finally:
        net.attention_transform = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    net = load_net(args.ckpt)
    rows = np.load(args.rows, mmap_mode='r')[:args.limit]
    stats = fit_stats(net, rows, args.batch)
    with args.out.open('xb') as stream:
        torch.save(stats, stream)


if __name__ == '__main__':
    main()
