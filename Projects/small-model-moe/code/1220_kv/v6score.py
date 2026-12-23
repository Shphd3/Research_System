"""Score K and fused-value write policies against native next-token predictions."""

import argparse
from functools import partial
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '1219_loop'))
from model import build_model
from write_policy import FULL, forward_policy


V6_WRITES = '01246'
DELETE = re.compile(r'(KF|K|F)([1-9])')
TABLES = re.compile(r'(0[1-9]*|)/(0[1-9]*|)')


def disable_tf32(device):
    if torch.device(device).type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def load_net(path, device='cuda'):
    disable_tf32(device)
    checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    cfg = dict(checkpoint['config']['model'])
    if cfg['d_model'] == 384:
        (arm, weights), = checkpoint['arms'].items()
        arm = 'v6' if arm == 'full' else arm
        cfg.update(l0_scale_max=1.6, body_scale_max=2.4)
    else:
        arm = checkpoint['config']['arm']
        weights = checkpoint['model']
    net = build_model(arm, cfg)
    net.load_state_dict(weights, strict=True)
    net.checkpoint_step = checkpoint['step']
    return net.to(device=device, dtype=torch.float32).eval()


def parse_policy(spec, native_writes):
    deletion = DELETE.fullmatch(spec)
    if deletion is not None:
        sides, loop = deletion.groups()
        if loop not in native_writes:
            raise ValueError(f'{spec} deletes a non-native write from {native_writes}')
        return tuple(native_writes.replace(loop, '') if side in sides else native_writes
                     for side in ('K', 'F'))

    tables = TABLES.fullmatch(spec)
    if tables is None:
        raise ValueError(f'Expected a deletion or K/F write tables, got {spec!r}')
    policy = tuple(table or native_writes for table in tables.groups())
    for table in policy:
        if table != ''.join(sorted(set(table))) or not set(table) <= set(native_writes):
            raise ValueError(f'Expected increasing native write rounds from {native_writes}, got {table}')
    return policy


def native_forward(net, ids):
    return net(ids)


@torch.inference_mode()
def score(net, rows, buckets, methods, batch, device='cuda'):
    """Score every shifted target, with buckets indexed by vocabulary ID."""
    device = torch.device(device)
    disable_tf32(device)
    arms = (('native', native_forward), *methods.items())
    targets = rows[:, 1:]
    shape = (len(arms), *targets.shape)
    nll = np.empty(shape, dtype=np.float32)
    kl = np.empty(shape, dtype=np.float32)
    hit = np.empty(shape, dtype=np.bool_)
    flip = np.empty(shape, dtype=np.bool_)
    seconds = np.zeros(len(arms), dtype=np.float64)

    for start in range(0, len(rows), batch):
        stop = min(start + batch, len(rows))
        tokens = torch.as_tensor(rows[start:stop], dtype=torch.long, device=device)
        ids, labels = tokens[:, :-1], tokens[:, 1:]
        for index, (name, run) in enumerate(arms):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            before = perf_counter()
            with torch.autocast(device_type=device.type, enabled=False):
                logits = run(net, ids)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            seconds[index] += perf_counter() - before

            logp = logits.log_softmax(dim=-1, dtype=torch.float32)
            winner = logits.argmax(dim=-1)
            del logits
            token_nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            if index == 0:
                native_logp = logp
                native_prob = logp.exp()
                native_winner = winner
                token_kl = torch.zeros_like(token_nll)
            else:
                # Sum p_native * (log p_native - log p_arm) over the full vocabulary.
                token_kl = logp.neg_().add_(native_logp).mul_(native_prob).sum(dim=-1)
            del logp
            if not (torch.isfinite(token_nll).all() and torch.isfinite(token_kl).all()):
                raise FloatingPointError(f'Non-finite scores for {name}, documents {start}:{stop}')
            nll[index, start:stop] = token_nll.cpu().numpy()
            kl[index, start:stop] = token_kl.cpu().numpy()
            hit[index, start:stop] = winner.eq(labels).cpu().numpy()
            flip[index, start:stop] = winner.ne(native_winner).cpu().numpy()
        del native_logp, native_prob, native_winner

    return dict(names=np.asarray([name for name, _ in arms]), targets=targets,
                bucket=buckets[targets], nll=nll, kl=kl, hit=hit, flip=flip, seconds=seconds)


@torch.inference_mode()
def check_native_replay(net, ids, native_writes):
    original = net(ids)
    replay = forward_policy(net, ids, (native_writes, native_writes))
    torch.testing.assert_close(replay, original, rtol=0, atol=0, msg='Native write-table replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--policies', nargs='*', default=())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    rows = np.load(args.rows, mmap_mode='r')[:args.limit]
    buckets = np.load(args.buckets)
    net = load_net(args.ckpt)
    native_writes = FULL[0] if net.arm == 'full' else V6_WRITES
    methods = {spec: partial(forward_policy, policy=parse_policy(spec, native_writes))
               for spec in args.policies}
    ids = torch.tensor(rows[:args.batch, :-1], dtype=torch.long, device='cuda')
    check_native_replay(net, ids, native_writes)
    results = score(net, rows, buckets, methods, args.batch)
    with args.out.open('xb') as stream:
        np.savez_compressed(stream, **results, command=np.asarray(sys.argv),
                            params=np.asarray(sum(p.numel() for p in net.parameters())),
                            step=np.asarray(net.checkpoint_step),
                            dtype=np.asarray(str(next(net.parameters()).dtype)))


if __name__ == '__main__':
    main()
