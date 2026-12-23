"""Allocate an exact bit budget across the KV heads of F4 and F6."""

from itertools import product

import torch

from cond_value import WRITE_FOR
from predict import reader_write
from value_quant import decode, encode, make_plan, move_plan, restore
from v6score import disable_tf32


WRITES = (4, 6)
HEADS = 4
BITS = (2, 3, 4)
BUDGET = 24


def legal_vectors():
    return tuple(bits for bits in product(BITS, repeat=2 * HEADS) if sum(bits) == BUDGET)


def group_write_vectors(delta, weight, heads):
    """Apply one group's W_O columns jointly, retaining the residual vector."""
    groups = delta.unflatten(1, (heads, delta.shape[1] // heads))
    grouped = groups.transpose(2, 3).flatten(-2)
    columns = weight.unflatten(1, (heads, grouped.shape[-1]))
    return torch.einsum('bgti,ogi->gbto', grouped, columns)


@torch.inference_mode()
def collect(net, rows, stats, mode, batch=8, device='cuda'):
    """Return CPU errors and Gram matrices in write, then head-major bit order."""
    device = torch.device(device)
    disable_tf32(device)
    plans = {bits: move_plan(make_plan(stats, mode, bits), device) for bits in BITS}
    write_index = {write: index for index, write in enumerate(WRITES)}
    options = HEADS * len(BITS)
    source = torch.zeros((len(WRITES), options), dtype=torch.float64, device=device)
    read = torch.zeros_like(source)
    gram = torch.zeros((len(WRITES), options, options), dtype=torch.float64, device=device)
    decoded = {}
    xn = None

    def capture_xn(module, inputs, output):
        nonlocal xn
        xn = output

    def attention(loop, q, k, values, mask, window, native):
        original = native(q, k, values, mask)
        if loop not in WRITE_FOR:
            return original
        write = WRITE_FOR[loop]
        index = write_index[write]
        v0, fused = values.split(net.dh, dim=-1)
        block = net.body_layer_map[loop - 1]
        before_wo = reader_write(net, block, loop, xn)
        original_write = before_wo(original)
        deltas = []
        for offset, bits in enumerate(BITS):
            item = plans[bits][write]
            if loop == write:
                decoded[bits] = decode(*encode(v0, fused, item), item)
                error = restore(v0, decoded[bits], item) - fused
                source[index, offset::len(BITS)].add_(error.square().sum(dim=(0, 2, 3), dtype=torch.float64))

            x, az = native(q, k, torch.cat((v0, decoded[bits]), dim=-1), mask).split(net.dh, dim=-1)
            candidate = torch.cat((x, restore(x, az, item)), dim=-1)
            delta = (candidate - original).unflatten(1, (HEADS, net.h // HEADS))
            read[index, offset::len(BITS)].add_(delta.square().sum(dim=(0, 2, 3, 4), dtype=torch.float64))
            deltas.append(group_write_vectors(before_wo(candidate) - original_write,
                                               net.body_wo[block].weight, HEADS))
        vectors = torch.stack(deltas, dim=1).reshape(options, -1).double()
        gram[index].add_(vectors @ vectors.T)
        return original

    previous = net.attention_transform
    handles = [norm.register_forward_hook(capture_xn) for norm in net.n1]
    try:
        net.attention_transform = attention
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(rows), batch):
                ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
                net(ids)
    finally:
        net.attention_transform = previous
        for handle in handles:
            handle.remove()

    tokens = torch.tensor(rows.size, dtype=torch.int64, device='cpu')
    return {'source': source.cpu() / tokens, 'read': read.cpu() / tokens, 'gram': gram.cpu() / tokens,
            'source_denominator': tokens, 'read_denominator': tokens, 'write_denominator': tokens}


def choose(record):
    vectors = legal_vectors()
    bits = torch.tensor(vectors).reshape(-1, len(WRITES), HEADS)
    indices = bits - BITS[0] + len(BITS) * torch.arange(HEADS)
    by_write = torch.arange(len(WRITES))[None, :, None]
    gram = record['gram']
    scores = {name: record[name][by_write, indices].sum(dim=(1, 2)) for name in ('source', 'read')}
    scores['write'] = gram.diagonal(dim1=-2, dim2=-1)[by_write, indices].sum(dim=(1, 2))
    scores['joint'] = gram[by_write.unsqueeze(-1), indices.unsqueeze(-1), indices.unsqueeze(-2)].sum(dim=(1, 2, 3))
    result = {'uniform': (3,) * 8, 'four_two': (4,) * 4 + (2,) * 4,
              'two_four': (2,) * 4 + (4,) * 4}
    for name, cost in scores.items():
        if not torch.isfinite(cost).all():
            raise FloatingPointError(f'Non-finite allocation cost for {name}')
        result[name] = vectors[cost.argmin().item()]
    return result


def make_mixed(stats, mode, bits_vector, device):
    """Share B and H across bit options and attach each head's actual bit width."""
    plans = {bits: move_plan(make_plan(stats, mode, bits), device) for bits in BITS}
    result = {}
    for index, write in enumerate(WRITES):
        widths = bits_vector[index * HEADS:(index + 1) * HEADS]
        base = plans[3][write]
        groups = {}
        order = []
        for bits in BITS:
            heads = [head for head, width in enumerate(widths) if width == bits]
            if heads:
                select = torch.tensor(heads, dtype=torch.long, device=device)
                b = base['B']
                if b is not None and len(heads) != HEADS:
                    b = b.index_select(0, select)
                groups[bits] = {'heads': select, 'B': b, 'H': base['H'],
                                'levels': plans[bits][write]['levels'], 'bits': bits}
                order.extend(heads)
        inverse = torch.tensor(sorted(range(HEADS), key=order.__getitem__), dtype=torch.long, device=device)
        result[write] = {'B': base['B'], 'H': base['H'], 'groups': groups, 'inverse': inverse}
    return result


def pack_mixed(v0, fused, item):
    groups = item['groups']
    if len(groups) == 1:
        bits, group = next(iter(groups.items()))
        return {bits: encode(v0, fused, group)}
    return {bits: encode(v0.index_select(1, group['heads']), fused.index_select(1, group['heads']), group)
            for bits, group in groups.items()}


def decode_mixed(packed, item):
    blocks = [decode(*packed[bits], group) for bits, group in item['groups'].items()]
    if len(blocks) == 1:
        return blocks[0]
    return torch.cat(blocks, dim=1).index_select(1, item['inverse'])


@torch.inference_mode()
def mixed_forward(net, ids, plan):
    decoded = None

    def attention(loop, q, k, values, mask, window, native):
        nonlocal decoded
        write = WRITE_FOR.get(loop)
        if write not in plan:
            return native(q, k, values, mask)
        item = plan[write]
        v0, fused = values.split(net.dh, dim=-1)
        if loop == write:
            decoded = decode_mixed(pack_mixed(v0, fused, item), item)
        x, az = native(q, k, torch.cat((v0, decoded), dim=-1), mask).split(net.dh, dim=-1)
        return torch.cat((x, restore(x, az, item)), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attention
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
