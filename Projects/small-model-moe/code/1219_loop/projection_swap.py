"""Separate the L7 K/V projection input from the projection group."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from write_policy import FULL, ROUNDS, SEEDS, load_full, score_batch


SIDES = ('K', 'V', 'KV')
ARMS = ('full', *(f'{side}{pair}' for side in SIDES for pair in ('66', '67', '76')))


@contextmanager
def projection_swap(net, side, input_loop, projection_loop):
    """Replace the requested L7 projection outputs for one forward."""
    project = net._proj_kv
    projection_block = net.body_layer_map[projection_loop - 1]
    x6 = None

    def project_kv(xn, cos, sin, wk, wv, loop_t, b_idx):
        nonlocal x6
        if loop_t == 6:
            x6 = xn
        k, v = project(xn, cos, sin, wk, wv, loop_t, b_idx)
        if loop_t != 7:
            return k, v

        source = x6 if input_loop == 6 else xn
        swap_k, swap_v = project(source, cos, sin, net.body_wk[projection_block],
                                 net.body_wv[projection_block], projection_loop, projection_block)
        return swap_k if 'K' in side else k, swap_v if 'V' in side else v

    with patch.object(net, '_proj_kv', new=project_kv):
        yield


def score_arm(net, tokens, arm):
    if arm == 'full':
        return score_batch(net, tokens, FULL)
    with projection_swap(net, arm[:-2], int(arm[-2]), int(arm[-1])):
        return score_batch(net, tokens, FULL)


def check_controls(net, tokens, seed):
    ids = tokens[:, :-1]
    original = net(ids)
    with projection_swap(net, 'KV', 7, 7):
        replay = net(ids)
    torch.testing.assert_close(replay, original, rtol=0, atol=0,
                               msg=f'seed={seed} KV77 vs. native logits')

    skip = ROUNDS.replace('7', '')
    for side in SIDES:
        policy = (skip if 'K' in side else ROUNDS, skip if 'V' in side else ROUNDS)
        np.testing.assert_array_equal(score_arm(net, tokens, f'{side}66'),
                                      score_batch(net, tokens, policy),
                                      err_msg=f'seed={seed} {side}66 vs. skip L7 NLL')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with np.load(args.panel) as panel:
        tokens = torch.from_numpy(panel['ids']).cuda()

    loss = np.empty((len(SEEDS), len(ARMS), len(tokens), tokens.shape[1] - 1), dtype=np.float32)
    for seed_index, seed in enumerate(SEEDS):
        net = load_full(args.root, seed)
        check_controls(net, tokens[:args.batch], seed)
        for start in range(0, len(tokens), args.batch):
            stop = min(start + args.batch, len(tokens))
            for arm_index, arm in enumerate(ARMS):
                loss[seed_index, arm_index, start:stop] = score_arm(net, tokens[start:stop], arm)
        print(f'seed={seed} evaluated {len(tokens)} documents', flush=True)
        del net

    with args.out.open('xb') as stream:
        np.savez(stream, loss=loss, names=np.asarray(ARMS), seeds=np.asarray(SEEDS))


if __name__ == '__main__':
    main()
