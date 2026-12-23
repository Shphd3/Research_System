"""Cache eight normalized projection inputs and rebuild K/V at each read."""

import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from write_cache import comparison
from write_policy import FULL, SEEDS, forward_policy, load_full, score_batch


WRITES = '01234568'
WRITE_SLOTS = {int(loop): slot for slot, loop in enumerate(WRITES)}
SOURCES = (0, 1, 2, 3, 4, 5, 6, 6, 8, 8)
PROJECTIONS = {'current': tuple(range(10)), 'old': SOURCES}
POLICIES = {'full': FULL, 'sync': ('01247', '01247'), 'split': ('0147', '012457')}
NAMES = (*POLICIES, *PROJECTIONS)


class InputCache(NamedTuple):
    slots: torch.Tensor
    schedule: torch.Tensor

    def storage_bytes(self):
        return self.slots.untyped_storage().nbytes() + self.schedule.untyped_storage().nbytes()


def prefill(net, ids, mode):
    schedule = torch.tensor((SOURCES, PROJECTIONS[mode]), dtype=torch.uint8, device='cpu')
    return _cached_forward(net, ids, schedule, None)


def append(net, ids, cache):
    return _cached_forward(net, ids, cache.schedule, cache.slots)


@torch.inference_mode()
def _cached_forward(net, ids, schedule, previous_slots):
    batch, length = ids.shape
    start = 0 if previous_slots is None else previous_slots.shape[-2]
    end = start + length
    sources, projections = schedule.tolist()
    slots = torch.empty((len(WRITES), batch, end, net.d), dtype=torch.float32, device=ids.device)
    if previous_slots is not None:
        slots[:, :, :start].copy_(previous_slots)
        distance = (torch.arange(start, end, device=ids.device)[:, None]
                    - torch.arange(end, device=ids.device)[None, :])
        causal = distance >= 0
        local = causal & (distance < net.swa_window)

    original_cos, original_sin = net.cos, net.sin
    full_cos = original_cos.narrow(-2, 0, end)
    full_sin = original_sin.narrow(-2, 0, end)
    project = net._proj_kv

    def project_kv(xn, cos, sin, wk, wv, loop_t, b_idx):
        source = sources[loop_t]
        slot = slots[WRITE_SLOTS[source]]
        if source == loop_t:
            slot[:, start:].copy_(xn)
        projection = projections[loop_t]
        if projection != loop_t:
            b_idx = net.body_layer_map[projection - 1]
            wk, wv = net.body_wk[b_idx], net.body_wv[b_idx]
        # The model carries the full-length L0 V through its existing bypass.
        return project(slot, full_cos, full_sin, wk, wv, projection, b_idx)

    def attention(loop, q, k, values, mask, window, native):
        if previous_slots is not None:
            mask = causal if window is None else local
        return native(q, k, values, mask)

    previous_hook = net.attention_transform
    try:
        net.cos = full_cos.narrow(-2, start, length)
        net.sin = full_sin.narrow(-2, start, length)
        net.attention_transform = attention
        with patch.object(net, '_proj_kv', new=project_kv):
            with torch.autocast(device_type=ids.device.type, enabled=False):
                logits = net(ids)
    finally:
        net.attention_transform = previous_hook
        net.cos, net.sin = original_cos, original_sin
    return logits, InputCache(slots, schedule)


def score_input_cache(net, tokens, mode):
    logits, _ = prefill(net, tokens[:, :-1], mode)
    loss = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction='none')
    if not torch.isfinite(loss).all():
        raise FloatingPointError(f'Non-finite NLL for input cache mode {mode}')
    return loss.cpu().numpy()


def check_old(net, ids):
    reference = forward_policy(net, ids, (WRITES, WRITES))
    actual, _ = prefill(net, ids, 'old')
    torch.testing.assert_close(actual, reference, rtol=0, atol=0,
                               msg='Old input cache vs. eight-pair K/V replay')


def compare_append(net, ids, seed, mode):
    reference, _ = prefill(net, ids, mode)
    _, cache = prefill(net, ids[:, :240], mode)
    first, cache = append(net, ids[:, 240:241], cache)
    rest, cache = append(net, ids[:, 241:], cache)
    return {
        'seed': seed,
        'mode': mode,
        'slots_shape': list(cache.slots.shape),
        'schedule': cache.schedule.tolist(),
        'slots_storage_bytes': cache.slots.untyped_storage().nbytes(),
        'schedule_storage_bytes': cache.schedule.untyped_storage().nbytes(),
        'cache_storage_bytes': cache.storage_bytes(),
        **comparison(reference[:, 240:], torch.cat((first, rest), dim=1)),
    }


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
    args.out.mkdir()
    with np.load(args.panel) as panel:
        tokens = torch.from_numpy(panel['ids']).cuda()

    loss = np.empty((len(SEEDS), len(NAMES), len(tokens), tokens.shape[1] - 1), dtype=np.float32)
    records = []
    for seed_index, seed in enumerate(SEEDS):
        net = load_full(args.root, seed)
        check_old(net, tokens[:args.batch, :-1])
        for mode in PROJECTIONS:
            records.append(compare_append(net, tokens[:2], seed, mode))
        for start in range(0, len(tokens), args.batch):
            stop = min(start + args.batch, len(tokens))
            batch = tokens[start:stop]
            for arm_index, policy in enumerate(POLICIES.values()):
                loss[seed_index, arm_index, start:stop] = score_batch(net, batch, policy)
            for arm_index, mode in enumerate(PROJECTIONS, start=len(POLICIES)):
                loss[seed_index, arm_index, start:stop] = score_input_cache(net, batch, mode)
        print(f'seed={seed} evaluated {len(tokens)} documents', flush=True)
        del net

    np.savez(args.out / 'loss.npz', names=np.asarray(NAMES), seeds=np.asarray(SEEDS), loss=loss)
    with (args.out / 'cache.json').open('x', encoding='utf-8') as stream:
        json.dump(records, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
