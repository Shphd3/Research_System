"""Evaluate frozen full-arm K/V write policies on disjoint dev and test panels."""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import build_model


ROUNDS = '0123456789'
BOUNDARY = '0147'
SEEDS = (1213, 1214, 1215)
FULL = (ROUNDS, ROUNDS)


def dev_families():
    sync = {('0' + ''.join(extra),) * 2 for extra in combinations(ROUNDS[1:], 4)}
    candidates = [(side, loop) for side in range(2) for loop in ROUNDS if loop not in BOUNDARY]
    boundary = set()
    for extra in combinations(candidates, 2):
        writes = [list(BOUNDARY), list(BOUNDARY)]
        for side, loop in extra:
            writes[side].append(loop)
        boundary.add(tuple(''.join(sorted(table)) for table in writes))
    return {
        'best_sync': sync,
        'best_boundary_sync': sync & boundary,
        'best_4K6V': {policy for policy in boundary if len(policy[0]) == 4},
        'best_5K5V': {policy for policy in boundary if len(policy[0]) == 5},
        'best_6K4V': {policy for policy in boundary if len(policy[0]) == 6},
        'best_boundary_any': boundary,
    }


def select_policies(policies, loss, families):
    means = loss.mean(axis=(0, 2, 3), dtype=np.float64)
    scores = dict(zip(policies, means, strict=True))
    return {
        name: min((policy for policy in policies if policy in allowed),
                  key=lambda policy: (scores[policy], policy))
        for name, allowed in families.items()
    }


def test_policies(selected):
    named = dict(selected)
    named.update(full=FULL, fixed_01246=('01246', '01246'), fixed_02468=('02468', '02468'))
    for loop in ROUNDS[1:]:
        skipped = ROUNDS.replace(loop, '')
        named[f'skip_K_{loop}'] = (skipped, ROUNDS)
        named[f'skip_V_{loop}'] = (ROUNDS, skipped)
        named[f'skip_KV_{loop}'] = (skipped, skipped)
    return named


def write_transform(k_table, v_table):
    """Keep one K and one source V per forward, plus the permanent native V0."""
    def attention(loop, q, k, values, mask, window, native):
        nonlocal saved_k, saved_v, v0
        if loop == 0:
            saved_k, saved_v, v0 = k, values, values
            return native(q, k, values, mask)

        round_id = str(loop)
        if round_id in k_table:
            saved_k = k
        if round_id in v_table:
            saved_v = values[..., v0.shape[-1]:]
        else:
            values = torch.cat((v0, saved_v), dim=-1)
        return native(q, saved_k, values, mask)

    saved_k = saved_v = v0 = None
    return attention


def forward_policy(net, ids, policy):
    previous = net.attention_transform
    try:
        net.attention_transform = write_transform(*policy)
        return net(ids)
    finally:
        net.attention_transform = previous


def check_empty_replay(net, ids):
    baseline = net(ids)
    if not torch.isfinite(baseline).all():
        raise FloatingPointError('Non-finite native logits during empty replay check')
    replay = forward_policy(net, ids, FULL)
    torch.testing.assert_close(replay, baseline, rtol=0, atol=0, msg='Full write replay vs. native')


def score_batch(net, tokens, policy):
    logits = forward_policy(net, tokens[:, :-1], policy)
    loss = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction='none')
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f'Non-finite NLL for K={policy[0]} V={policy[1]}')
    return loss.cpu().numpy()


def load_full(root, seed):
    path = root / 'train' / f'full_{seed}' / 'step_001024.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    if cfg['arm'] != 'full' or state['step'] != 1024:
        raise ValueError(f'Expected a full checkpoint at step 1024 in {path}')
    net = build_model('full', cfg['model'])
    net.load_state_dict(state['model'], strict=True)
    return net.to(device='cuda', dtype=torch.float32).eval()


def evaluate_panel(root, panel, seeds, named, batch_size, phase):
    policies = tuple(dict.fromkeys(named.values()))
    loss = np.empty((len(seeds), len(named), len(panel), panel.shape[1] - 1), dtype=np.float32)
    policy_columns = {policy: [] for policy in policies}
    for index, policy in enumerate(named.values()):
        policy_columns[policy].append(index)

    for seed_index, seed in enumerate(seeds):
        print(f'{phase} seed={seed} start policies={len(policies)} docs={len(panel)}', flush=True)
        net = load_full(root, seed)
        tokens = torch.as_tensor(panel, device='cuda', dtype=torch.long)
        check_empty_replay(net, tokens[:batch_size, :-1])
        for start in range(0, len(panel), batch_size):
            stop = min(start + batch_size, len(panel))
            for policy in policies:
                batch_loss = score_batch(net, tokens[start:stop], policy)
                loss[seed_index, policy_columns[policy], start:stop] = batch_loss
            print(f'{phase} seed={seed} docs={stop}/{len(panel)}', flush=True)
        del net
    return loss


def save_loss(path, named, seeds, loss):
    k, v = zip(*named.values())
    np.savez(path, loss=loss, names=np.asarray(tuple(named)), k=np.asarray(k),
             v=np.asarray(v), seeds=np.asarray(seeds))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir()

    families = dev_families()
    seeds = SEEDS
    prefix = ''
    policies = sorted(set.union(*families.values()))
    if args.smoke:
        seeds = SEEDS[:1]
        prefix = 'smoke_'
        policies = sorted({min(family) for family in families.values()})
    dev_named = {f'K{k}_V{v}': (k, v) for k, v in policies}
    with np.load(args.panel) as panel:
        dev = panel['dev']
        if args.smoke:
            dev = dev[:2]
        dev_loss = evaluate_panel(args.root, dev, seeds, dev_named, args.batch, f'{prefix}dev')
        save_loss(args.out / f'{prefix}dev.npz', dev_named, seeds, dev_loss)
        selected = select_policies(policies, dev_loss, families)
        means = dict(zip(policies, dev_loss.mean(axis=(0, 2, 3), dtype=np.float64), strict=True))
        selection = {name: {'k': k, 'v': v, 'dev_mean_nll': float(means[k, v])}
                     for name, (k, v) in selected.items()}
        (args.out / f'{prefix}selected.json').write_text(json.dumps(selection, indent=2) + '\n',
                                                        encoding='utf-8')

        test = panel['test']
        if args.smoke:
            test = test[:2]
            test_named = {**selected, 'full': FULL}
        else:
            test_named = test_policies(selected)
        test_loss = evaluate_panel(args.root, test, seeds, test_named, args.batch, f'{prefix}test')
        save_loss(args.out / f'{prefix}test.npz', test_named, seeds, test_loss)


if __name__ == '__main__':
    main()
