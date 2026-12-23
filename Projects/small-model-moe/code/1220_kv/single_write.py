"""Quantize selected post-RoPE key writes in the FP16 cache replay."""

import torch

from v6cache import SOURCE, materialized, read_values
from value_quant import decode, encode, normal_levels, restore, signed_hadamard


@torch.inference_mode()
def keys(net, ids, writes, bits=3, rotate=True):
    """Quantize K4, K6, both, or neither, retaining native fusion and masks."""
    if net.training:
        raise ValueError('Key quantization replay requires eval mode')
    writes = tuple(writes)
    if writes not in ((), (4,), (6,), (4, 6)):
        raise ValueError('Expected (), (4,), (6,), or (4, 6) for writes')
    if not writes:
        return materialized(net, ids)

    item = {'B': None, 'H': signed_hadamard(net.dh).to(ids.device) if rotate else None,
            'levels': torch.tensor(normal_levels(bits), dtype=torch.float32, device=ids.device),
            'bits': bits}
    cached_key = v0 = fused = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal cached_key, v0, fused
        if loop == SOURCE[loop]:
            if loop in writes:
                packed, scale = encode(k, k, item)
                cached_key = restore(k, decode(packed, scale, item), item)
            else:
                cached_key = k.half().float()
            if loop == 0:
                v0 = values.half().float()
            else:
                fused = values[..., net.dh:].half().float()
        return read_values(q, cached_key, v0, fused, mask, native, None)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
