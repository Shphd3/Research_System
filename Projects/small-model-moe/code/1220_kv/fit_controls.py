"""Calibrate separate write predictors and read corrections for quantized V6 values."""

import torch

from cond_value import READERS, WRITE_FOR, pair_gram, regression
from value_quant import decode, encode, make_plan, predict_value, restore, unpack
from v6score import disable_tf32


MODES = ('direct', 'post', 'matrix', 'split', 'mean', 'source_shuffle', 'weighted', 'diagonal')


def column_energy(q, k, mask):
    """Sum squared attention by key position over queries and grouped Q heads."""
    hkv = k.shape[1]
    q = q.unflatten(1, (hkv, q.shape[1] // hkv))
    scores = (q @ k.unsqueeze(2).transpose(-2, -1)) * (k.shape[-1] ** -0.5)
    if mask is None:
        queries = torch.arange(q.shape[-2], device=q.device)[:, None]
        keys = torch.arange(k.shape[-2], device=k.device)[None, :]
        mask = keys <= queries
    scores.masked_fill_(~mask, -torch.inf)
    return scores.softmax(dim=-1).square_().sum(dim=(2, 3))


def encode_control(v0, fused, item):
    """Use the standard codes, optionally replacing just the stored scale."""
    mean, u, h = item['mean'], item['U'], item['H']
    centered = fused if mean is None else fused - mean
    packed, scale = encode(v0, centered, {**item, 'B': u})
    if item['polish']:
        residual = centered.float()
        if u is not None:
            residual = residual - predict_value(v0.float(), u)
        if h is not None:
            residual = residual @ h
        codes = item['levels'][unpack(packed, item['bits']).long()]
        scale = ((residual * codes).sum(dim=-1, keepdim=True)
                 / codes.square().sum(dim=-1, keepdim=True)).half()
    return packed, scale


def polish(plan):
    """Keep code assignments fixed and fit the scale of each encoded row."""
    return {write: {**item, 'polish': True} for write, item in plan.items()}


def move_plan(plan, device):
    return {write: {key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in item.items()}
            for write, item in plan.items()}


def restore_control(x, az, item):
    result = restore(x, az, {'B': item['D'], 'H': item['H']})
    mean = item['mean']
    if mean is not None:
        result = result + mean.repeat_interleave(x.shape[1] // mean.shape[0], dim=0)
    return result


@torch.inference_mode()
def calibrate(net, rows, stats, bits, batch=8, device='cuda'):
    """Fit controls on unmodified trajectories and return a CPU plan per mode."""
    device = torch.device(device)
    disable_tf32(device)
    d, hkv = net.dh, net.hkv
    repeats = net.h // hkv
    base = make_plan({write: stats[write] for write in READERS}, 'matrix', bits)
    encoding = {
        mode: move_plan({write: {'U': base[write]['B'] if mode == 'split' else None,
                                 'H': base[write]['H'], 'levels': base[write]['levels'],
                                 'bits': bits, 'mean': None, 'polish': False}
                         for write in READERS}, device)
        for mode in ('post', 'split')
    }

    def empty_gram():
        return torch.zeros((hkv, 2 * d, 2 * d), dtype=torch.float64, device=device)

    grams = {mode: {write: empty_gram() for write in READERS}
             for mode in ('post', 'split', 'source_shuffle', 'weighted')}
    sums = {write: torch.zeros((hkv, 1, d), dtype=torch.float64, device=device) for write in READERS}
    decoded = {mode: None for mode in encoding}

    def collect(loop, q, k, values, mask, window, native):
        original = native(q, k, values, mask)
        if loop not in WRITE_FOR:
            return original
        write = WRITE_FOR[loop]
        v0, fused = values.split(d, dim=-1)
        if loop == write:
            sums[write].add_(fused.sum(dim=(0, 2), dtype=torch.float64).unsqueeze(1))
            grams['source_shuffle'][write].add_(pair_gram(v0.roll(1, dims=0), fused))
            for mode, plan in encoding.items():
                item = plan[write]
                decoded[mode] = decode(*encode_control(v0, fused, item), item)

        weight = column_energy(q, k, mask).sqrt().unsqueeze(-1)
        grams['weighted'][write].add_(pair_gram(v0 * weight, fused * weight))
        y = original[..., d:]
        for mode, plan in encoding.items():
            x, az = native(q, k, torch.cat((v0, decoded[mode]), dim=-1), mask).split(d, dim=-1)
            residual = y - restore(x, az, {'B': None, 'H': plan[write]['H']})
            per_head = pair_gram(x, residual)
            grams[mode][write].add_(per_head.unflatten(0, (hkv, repeats)).sum(dim=1))
        return original

    previous = net.attention_transform
    try:
        net.attention_transform = collect
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(rows), batch):
                ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
                net(ids)
    finally:
        net.attention_transform = previous

    fitted = {mode: {write: regression(gram.cpu(), True)[0].float() for write, gram in records.items()}
              for mode, records in grams.items()}
    plans = {mode: {} for mode in MODES}
    for write, item in base.items():
        b = item['B']
        source = stats[write]['source'].cpu().double()
        xx = source[:, :d, :d].diagonal(dim1=-2, dim2=-1)
        xy = source[:, :d, d:].diagonal(dim1=-2, dim2=-1)
        diagonal = torch.diag_embed(xy / (xx + 1e-5 * xx.mean(dim=-1, keepdim=True))).float()
        predictors = {
            'direct': (None, None),
            'post': (None, fitted['post'][write]),
            'matrix': (b, b),
            'split': (b, fitted['split'][write]),
            'mean': (None, None),
            'source_shuffle': (fitted['source_shuffle'][write],) * 2,
            'weighted': (fitted['weighted'][write],) * 2,
            'diagonal': (diagonal, diagonal),
        }
        for mode, (u, correction) in predictors.items():
            plans[mode][write] = {'U': u, 'D': correction, 'H': item['H'], 'levels': item['levels'],
                                  'bits': bits, 'polish': False,
                                  'mean': (sums[write].cpu() / rows.size).float() if mode == 'mean' else None}
    return plans


@torch.inference_mode()
def control_forward(net, ids, plan):
    """Encode once per selected write, then apply its shared read correction."""
    plan = move_plan(plan, ids.device)
    decoded = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal decoded
        write = WRITE_FOR.get(loop)
        if write not in plan:
            return native(q, k, values, mask)
        item = plan[write]
        v0, fused = values.split(net.dh, dim=-1)
        if loop == write:
            decoded = decode(*encode_control(v0, fused, item), item)
        x, az = native(q, k, torch.cat((v0, decoded), dim=-1), mask).split(net.dh, dim=-1)
        return torch.cat((x, restore_control(x, az, item)), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
