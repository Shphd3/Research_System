"""Frozen V6 source ablations and joint adjacent-position sharing."""

import torch

from grain import READERS, _forward, _pair_mean, _replace_prefix, _rotate


WRITES = tuple(READERS)
READER_WRITE = {reader: write for write, readers in READERS.items() for reader in readers}


@torch.inference_mode()
def slots(net, ids, drop):
    def fusion(loop, _v0, raw_slots, gates, fused):
        if drop == 'current':
            return raw_slots[-1]
        if drop == 'two':
            keep = (0, len(raw_slots) - 1)
        else:
            if drop >= loop:
                return fused
            omitted = WRITES.index(drop)
            keep = tuple(i for i in range(len(raw_slots)) if i != omitted)
        weights = gates[..., keep]
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return sum(weight.unsqueeze(-1) * raw_slots[i]
                   for i, weight in zip(keep, weights.unbind(-1), strict=True))

    previous = net.fusion_transform
    try:
        net.fusion_transform = fusion
        return net(ids)
    finally:
        net.fusion_transform = previous


@torch.inference_mode()
def joint(net, ids, prefix, plan):
    """Apply the sharing plan in one forward and keep each prefix read native."""
    active = {key: n for key, n in plan.items() if n}
    if not active or prefix == ids.shape[1]:
        return _forward(net, ids, None)

    keys, fused_values = {}, {}
    changed_v0 = None

    def attention(loop, q, k, values, mask, _window, native):
        nonlocal changed_v0
        original = native(q, k, values, mask)
        write = READER_WRITE[loop]
        if loop == write:
            if (write, 'K') in active:
                n = active[write, 'K']
                cos, sin = net.cos[..., :n, :], net.sin[..., :n, :]
                raw = _rotate(k[..., :n, :], cos, -sin)
                keys[write] = _replace_prefix(k, _rotate(_pair_mean(raw), cos, sin))
            if (write, 'V') in active:
                n = active[write, 'V']
                if write == 0:
                    changed_v0 = _replace_prefix(values, _pair_mean(values[..., :n, :]))
                else:
                    fused = values[..., net.dh:]
                    fused_values[write] = _replace_prefix(fused, _pair_mean(fused[..., :n, :]))

        if write not in keys and write not in fused_values and changed_v0 is None:
            return original
        altered_values = values
        if loop == 0 and changed_v0 is not None:
            altered_values = changed_v0
        elif loop != 0 and (changed_v0 is not None or write in fused_values):
            v0 = values[..., :net.dh] if changed_v0 is None else changed_v0
            fused = fused_values[write] if write in fused_values else values[..., net.dh:]
            altered_values = torch.cat((v0, fused), dim=-1)
        altered = native(q, keys[write] if write in keys else k, altered_values, mask)
        return torch.cat((original[..., :prefix, :], altered[..., prefix:, :]), dim=-2)

    return _forward(net, ids, attention)
