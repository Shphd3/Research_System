"""Prefill and append on the full arm with independent K/V write slots."""

import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from write_policy import FULL, ROUNDS, SEEDS, forward_policy, load_full


class WriteCache(NamedTuple):
    # K slots in write order, then V slots in write order. The first V is V0.
    slots: torch.Tensor
    write_mask: torch.Tensor

    def storage_bytes(self):
        return self.slots.untyped_storage().nbytes() + self.write_mask.untyped_storage().nbytes()


def prefill(net, ids, policy):
    """Return logits and a compact cache for the input prefix."""
    write_mask = torch.tensor([[loop in table for loop in ROUNDS] for table in policy],
                              dtype=torch.uint8, device='cpu')
    return _cached_forward(net, ids, write_mask, None)


def append(net, ids, cache):
    """Return logits for the new tokens and a cache covering the extended prefix."""
    return _cached_forward(net, ids, cache.write_mask, cache.slots)


@torch.inference_mode()
def _cached_forward(net, ids, write_mask, previous_slots):
    batch, length = ids.shape
    start = 0 if previous_slots is None else previous_slots.shape[-2]
    end = start + length
    k_writes, v_writes = write_mask.tolist()
    n_k = sum(k_writes)
    slots = torch.empty((n_k + sum(v_writes), batch, net.hkv, end, net.dh),
                        dtype=torch.float32, device=ids.device)
    if previous_slots is not None:
        slots[..., :start, :].copy_(previous_slots)
        distance = (torch.arange(start, end, device=ids.device)[:, None]
                    - torch.arange(end, device=ids.device)[None, :])
        causal = distance >= 0
        local = causal & (distance < net.swa_window)

    k_slot = -1
    v_slot = n_k - 1

    def attention(loop, q, k, values, mask, window, native):
        nonlocal k_slot, v_slot
        if k_writes[loop]:
            k_slot += 1
            slots[k_slot, ..., start:, :].copy_(k)
        if v_writes[loop]:
            v_slot += 1
            source = values if loop == 0 else values[..., net.dh:]
            slots[v_slot, ..., start:, :].copy_(source)

        v0 = slots[n_k]
        read_values = v0 if loop == 0 else torch.cat((v0, slots[v_slot]), dim=-1)
        if previous_slots is not None:
            mask = causal if window is None else local
        return native(q, slots[k_slot], read_values, mask)

    previous_hook = net.attention_transform
    cos, sin = net.cos, net.sin
    try:
        net.cos = cos.narrow(-2, start, length)
        net.sin = sin.narrow(-2, start, length)
        net.attention_transform = attention
        with torch.autocast(device_type=ids.device.type, enabled=False):
            logits = net(ids)
    finally:
        net.attention_transform = previous_hook
        net.cos, net.sin = cos, sin
    return logits, WriteCache(slots, write_mask)


def comparison(reference, actual):
    error = (reference - actual).abs()
    ref_logp = reference.double().log_softmax(dim=-1)
    actual_logp = actual.double().log_softmax(dim=-1)
    kl = (ref_logp.exp() * (ref_logp - actual_logp)).sum(dim=-1)
    if not (torch.isfinite(error).all() and torch.isfinite(kl).all()):
        raise FloatingPointError('Non-finite cached versus uncached comparison')
    return {
        'logit_max_abs': error.max().item(),
        'logit_mean_abs': error.mean().item(),
        'kl_mean': kl.mean().item(),
        'kl_max': kl.max().item(),
        'top1_disagreements': (reference.argmax(dim=-1) != actual.argmax(dim=-1)).sum().item(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--selected', type=Path)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policies = {
        'fixed_01246': ('01246', '01246'),
        'fixed_4K6V': ('0147', '012457'),
        'fixed_6K4V': ('012457', '0147'),
        'full': FULL,
    }
    if args.selected is not None:
        selected = json.loads(args.selected.read_text(encoding='utf-8'))
        for name in ('best_sync', 'best_boundary_any'):
            policies[name] = selected[name]['k'], selected[name]['v']

    with np.load(args.panel) as panel:
        ids = torch.as_tensor(panel['dev'][:2], device='cuda', dtype=torch.long)

    results = []
    for seed in SEEDS:
        net = load_full(args.root, seed)
        for name, policy in policies.items():
            _, cache = prefill(net, ids[:, :240], policy)
            prefix_bytes = cache.storage_bytes()
            first, cache = append(net, ids[:, 240:241], cache)
            first_append_bytes = cache.storage_bytes()
            rest, cache = append(net, ids[:, 241:], cache)
            reference = forward_policy(net, ids, policy)[:, 240:]
            results.append({
                'seed': seed,
                'name': name,
                'k': policy[0],
                'v': policy[1],
                'write_mask': cache.write_mask.tolist(),
                'slots_shape': list(cache.slots.shape),
                'slots_storage_bytes': cache.slots.untyped_storage().nbytes(),
                'mask_storage_bytes': cache.write_mask.untyped_storage().nbytes(),
                'cache_storage_bytes': cache.storage_bytes(),
                'prefill_storage_bytes': prefix_bytes,
                'first_append_storage_bytes': first_append_bytes,
                **comparison(reference, torch.cat((first, rest), dim=1)),
            })
        del net

    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
