"""Pack fused-value residuals and restore them after attention."""

from functools import lru_cache
import math
from statistics import NormalDist

import torch

from cond_value import WRITE_FOR, regression


@lru_cache(maxsize=4)
def normal_levels(bits):
    """Lloyd–Max centroids for a standard normal under squared error."""
    count = 1 << bits
    normal = NormalDist()
    levels = [normal.inv_cdf((i + 0.5) / count) for i in range(count)]
    for _ in range(128):
        edges = [-math.inf, *((a + b) * 0.5 for a, b in zip(levels[:-1], levels[1:], strict=True)), math.inf]
        density = [math.exp(-0.5 * edge * edge) / math.sqrt(2 * math.pi) for edge in edges]
        erf = [math.erf(edge / math.sqrt(2)) for edge in edges]
        levels = [(density[i] - density[i + 1]) / (0.5 * (erf[i + 1] - erf[i]))
                  for i in range(count)]
    positive = [(levels[i] - levels[count - 1 - i]) * 0.5 for i in range(count // 2, count)]
    return tuple(-v for v in reversed(positive)) + tuple(positive)


def signed_hadamard(d):
    matrix = torch.ones((1, 1), dtype=torch.float32, device='cpu')
    for _ in range(d.bit_length() - 1):
        matrix = torch.cat((torch.cat((matrix, matrix), dim=1),
                            torch.cat((matrix, -matrix), dim=1)), dim=0)
    generator = torch.Generator(device='cpu').manual_seed(1220)
    signs = 2 * torch.randint(2, (d,), generator=generator, device='cpu') - 1
    return (signs[:, None] * matrix) / math.sqrt(d)


def make_plan(stats, mode, bits, rotate=True):
    levels = torch.tensor(normal_levels(bits), dtype=torch.float32, device='cpu')
    plan = {}
    for write, record in stats.items():
        source = record['source'].to(device='cpu', dtype=torch.float64)
        hkv, twice_d, _ = source.shape
        d = twice_d // 2
        match mode:
            case 'direct':
                b = None
            case 'scalar':
                xy = source[:, :d, d:].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                xx = source[:, :d, :d].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                b = (xy / xx)[:, None, None]
            case 'matrix':
                b, _ = regression(source, True)
            case 'shuffled' | 'pooled':
                kind = 'shuffled' if mode == 'shuffled' else 'read'
                grams = torch.stack(tuple(record[kind].values())).to(device='cpu', dtype=torch.float64)
                pooled = grams.sum(dim=0).unflatten(0, (hkv, -1)).sum(dim=1)
                b, _ = regression(pooled, True)
            case _:
                raise ValueError(f'Unknown quantization mode {mode!r}')
        plan[write] = {'B': None if b is None else b.float(),
                       'H': signed_hadamard(d) if rotate else None, 'levels': levels, 'bits': bits}
    return plan


def move_plan(plan, device):
    return {write: {key: value.to(device) if key != 'bits' and value is not None else value
                    for key, value in item.items()}
            for write, item in plan.items()}


def pack(indices, bits):
    """Pack codes along the last axis. Three-bit groups use three bit planes."""
    if bits == 8:
        return indices.to(dtype=torch.uint8, copy=True, memory_format=torch.contiguous_format)
    codes = indices.to(torch.int32)
    if bits == 3:
        shifts = torch.arange(3, device=indices.device)
        positions = torch.arange(8, device=indices.device)[:, None]
        planes = ((codes.unflatten(-1, (-1, 8)).unsqueeze(-1) >> shifts) & 1) << positions
        return planes.sum(dim=-2, dtype=torch.int32).flatten(-2).to(torch.uint8)
    per_byte = 8 // bits
    shifts = torch.arange(per_byte, device=indices.device) * bits
    return (codes.unflatten(-1, (-1, per_byte)) << shifts).sum(dim=-1, dtype=torch.int32).to(torch.uint8)


def unpack(packed, bits):
    """Return unsigned indices from packed bytes."""
    if bits == 8:
        return packed.clone(memory_format=torch.contiguous_format)
    data = packed.to(torch.int32)
    if bits == 3:
        shifts = torch.arange(3, device=packed.device)
        positions = torch.arange(8, device=packed.device)[:, None]
        planes = ((data.unflatten(-1, (-1, 3)).unsqueeze(-2) >> positions) & 1) << shifts
        return planes.sum(dim=-1, dtype=torch.int32).flatten(-2).to(torch.uint8)
    shifts = torch.arange(8 // bits, device=packed.device) * bits
    return ((data.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2).to(torch.uint8)


def predict_value(x, b):
    if b.shape[-1] == 1:
        return x * b
    return x @ b


def encode(v0, fused, item):
    b, h, levels, bits = item['B'], item['H'], item['levels'], item['bits']
    residual = fused.float()
    if b is not None:
        residual = residual - predict_value(v0.float(), b)
    if h is not None:
        residual = residual @ h
    scale = residual.square().mean(dim=-1, keepdim=True).sqrt().half().contiguous()
    # A stored zero scale represents a zero residual, irrespective of its code.
    normalized = residual / scale.float().masked_fill(scale == 0, 1)
    edges = (levels[:-1] + levels[1:]) * 0.5
    indices = torch.bucketize(normalized.contiguous(), edges, out_int32=True)
    return pack(indices, bits), scale


def decode(packed, scale, item):
    indices = unpack(packed, item['bits']).long()
    return item['levels'][indices] * scale.float()


def restore(x, az, item):
    """Restore the fused read, expanding a KV-head predictor over its Q heads."""
    b, h = item['B'], item['H']
    result = az.float()
    if h is not None:
        result = result @ h.transpose(-2, -1)
    if b is not None:
        b = b.repeat_interleave(x.shape[1] // b.shape[0], dim=0)
        result = result + predict_value(x.float(), b)
    return result


@torch.inference_mode()
def quant_forward(net, ids, plan):
    decoded = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal decoded
        write = WRITE_FOR.get(loop)
        if write not in plan:
            return native(q, k, values, mask)
        item = plan[write]
        v0, fused = values.split(net.dh, dim=-1)
        if loop == write:
            packed, scale = encode(v0, fused, item)
            decoded = decode(packed, scale, item)
        read = native(q, k, torch.cat((v0, decoded), dim=-1), mask)
        x, az = read.split(net.dh, dim=-1)
        return torch.cat((x, restore(x, az, item)), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
