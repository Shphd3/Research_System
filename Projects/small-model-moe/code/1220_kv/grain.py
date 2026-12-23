"""Probe adjacent-position sharing in native V6 attention reads."""

import torch


READERS = {0: (0,), 1: (1,), 2: (2, 3), 4: (4, 5), 6: (6, 7, 8, 9)}


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _pair_mean(x):
    pairs = x.unflatten(-2, (x.shape[-2] // 2, 2))
    return pairs.mean(dim=-2).repeat_interleave(2, dim=-2)


def _replace_prefix(x, prefix):
    return torch.cat((prefix, x[..., prefix.shape[-2]:, :]), dim=-2)


def _forward(net, ids, attention):
    previous = net.attention_transform
    try:
        net.attention_transform = attention
        return net(ids)
    finally:
        net.attention_transform = previous


@torch.inference_mode()
def compress(net, ids, prefix, write, side, n, swap=False):
    """Share adjacent source vectors while preserving every prefix query's native read."""
    length = ids.shape[1]
    if not 0 < prefix <= length or prefix % 2 or not 0 <= n <= prefix or n % 2:
        raise ValueError('Expected a positive even prefix within the input and an even n in [0, prefix]')
    if write not in READERS or side not in ('K', 'V', 'KV'):
        raise ValueError('Expected write 0, 1, 2, 4, or 6 and side K, V, or KV')
    if swap and write != 6:
        raise ValueError('V0 swap requires write 6')
    if net.training:
        raise ValueError('Grain replay requires eval mode')

    readers = READERS[write]
    changed_key = changed_f = changed_v0 = None

    def attention(loop, q, k, values, mask, window, native):
        nonlocal changed_key, changed_f, changed_v0
        original = native(q, k, values, mask)
        if prefix == length or (n == 0 and not swap):
            return original

        if loop == write and n and 'K' in side:
            cos, sin = net.cos[..., :n, :], net.sin[..., :n, :]
            unrotated = _rotate(k[..., :n, :], cos, -sin)
            changed_key = _replace_prefix(k, _rotate(_pair_mean(unrotated), cos, sin))
        if loop == 0:
            if swap:
                pairs = values[..., :prefix, :].unflatten(-2, (prefix // 2, 2))
                changed_v0 = _replace_prefix(values, pairs.flip(-2).flatten(-3, -2))
            elif write == 0 and n and 'V' in side:
                changed_v0 = _replace_prefix(values, _pair_mean(values[..., :n, :]))
        elif loop == write and n and 'V' in side:
            fused = values[..., net.dh:]
            changed_f = _replace_prefix(fused, _pair_mean(fused[..., :n, :]))

        replace_k = changed_key is not None and loop in readers
        replace_f = changed_f is not None and loop in readers
        replace_v0 = changed_v0 is not None and (loop != 0 or not swap)
        if not (replace_k or replace_f or replace_v0):
            return original
        if loop == 0:
            altered_values = changed_v0 if replace_v0 else values
        elif replace_f or replace_v0:
            v0 = changed_v0 if replace_v0 else values[..., :net.dh]
            fused = changed_f if replace_f else values[..., net.dh:]
            altered_values = torch.cat((v0, fused), dim=-1)
        else:
            altered_values = values

        altered = native(q, changed_key if replace_k else k, altered_values, mask)
        return torch.cat((original[..., :prefix, :], altered[..., prefix:, :]), dim=-2)

    return _forward(net, ids, attention)


@torch.inference_mode()
def capture(net, ids):
    """Return native logits and unrotated K plus native V/F at each write."""
    if net.training:
        raise ValueError('Grain capture requires eval mode')
    records = {}

    def attention(loop, q, k, values, mask, window, native):
        if loop in READERS:
            length = k.shape[-2]
            records[f'K{loop}'] = _rotate(k, net.cos[..., :length, :], -net.sin[..., :length, :])
            records[f'V{loop}'] = values if loop == 0 else values[..., net.dh:]
        return native(q, k, values, mask)

    logits = _forward(net, ids, attention)
    return logits, records
