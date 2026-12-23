"""Replay a previous K or fused-value write under matched cache precision."""

import torch

from v6cache import SOURCE, materialized, read_values


SLOTS = (None, 'K4', 'F4', 'K6', 'F6')


@torch.inference_mode()
def replay(net, ids, slot, dtype=torch.float16):
    """Skip one cache write while leaving native projections and fusion intact."""
    if slot not in SLOTS:
        raise ValueError('slot must be None, K4, F4, K6, or F6')
    if dtype not in (torch.float16, torch.float32):
        raise ValueError('dtype must be float16 or float32')
    if net.training:
        raise ValueError('Aligned reuse requires eval mode')
    if slot is None:
        return materialized(net, ids, None, dtype)

    skip_key = slot[0] == 'K'
    skip_write = int(slot[1])
    cached_key = v0 = fused = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal cached_key, v0, fused
        if loop == SOURCE[loop]:
            if not (loop == skip_write and skip_key):
                cached_key = k.to(dtype).float()
            if loop == 0:
                v0 = values.to(dtype).float()
            elif not (loop == skip_write and not skip_key):
                fused = values[..., net.dh:].to(dtype).float()
        return read_values(q, cached_key, v0, fused, mask, native, None)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
