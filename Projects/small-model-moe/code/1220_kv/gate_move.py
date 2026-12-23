"""Measure tokenwise changes in V6 source gates between refreshes."""

import torch


SOURCE_COUNTS = {2: 3, 4: 4, 6: 5}
PREVIOUS = {4: 2, 6: 4}


@torch.inference_mode()
def capture(net, ids):
    """Capture native gates and FP64 insertion and reweighting statistics in one forward."""
    if net.training:
        raise ValueError('Gate movement capture requires eval mode')
    if ids.ndim != 2 or ids.dtype != torch.long or ids.numel() == 0:
        raise ValueError('ids must be a nonempty [B, T] int64 tensor')

    batch, length = ids.shape
    prefix = (batch, net.hkv, length)
    value_shape = (*prefix, net.dh)
    records = {}

    def collect(loop, v0, raw_slots, gates, fused):
        if loop not in SOURCE_COUNTS:
            return fused
        count = SOURCE_COUNTS[loop]
        if gates is None:
            raise ValueError(f'L{loop} has no fusion gates')
        if gates.shape != (*prefix, count):
            raise ValueError(f'L{loop} gates must have shape {(*prefix, count)}')
        if fused.shape != value_shape or v0.shape != value_shape or len(raw_slots) != count:
            raise ValueError(f'L{loop} expected {count} raw sources and values of shape {value_shape}')
        if any(value.shape != value_shape for value in raw_slots):
            raise ValueError(f'L{loop} raw sources must have shape {value_shape}')
        records[loop] = (gates, fused, raw_slots[-1])
        return fused

    previous_hook = net.fusion_transform
    try:
        net.fusion_transform = collect
        net(ids)
    finally:
        net.fusion_transform = previous_hook

    missing = [write for write in SOURCE_COUNTS if write not in records]
    if missing:
        raise ValueError(f'Missing fusion writes {missing}')

    result = {f'g{write}': records[write][0] for write in SOURCE_COUNTS}
    for write, previous in PREVIOUS.items():
        p, previous_fused, _ = records[previous]
        gates, fused, latest = records[write]
        q, c = gates.double().split((SOURCE_COUNTS[previous], 1), dim=-1)
        previous_fused = previous_fused.double()
        insertion = c * (latest.double() - previous_fused)
        reweighting = fused.double() - previous_fused - insertion
        result.update({
            f'c{write}': c.squeeze(-1),
            f'm{write}': 0.5 * (q - (1 - c) * p.double()).abs().sum(dim=-1),
            f'i{write}': insertion.square().sum(dim=-1),
            f'r{write}': reweighting.square().sum(dim=-1),
        })
    return result
