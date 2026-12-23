"""Same-position affine and per-token residual controls for V6 values."""

import math

import torch

from value_quant import decode, encode, normal_levels, restore, signed_hadamard
from v6cache import SOURCE
from v6score import disable_tf32


WRITES = (4, 6)
# Positive E4M3FN encodings, including subnormals and the finite exponent-15 range.
FP8_POSITIVE = torch.tensor([
    math.ldexp(code, -9) if code < 8 else math.ldexp(1 + (code & 7) / 8, (code >> 3) - 7)
    for code in range(127)
] + [math.nan], dtype=torch.float32, device='cpu')
FP8_EDGES = torch.cat(((FP8_POSITIVE[:126] + FP8_POSITIVE[1:127]) * 0.5,
                       torch.tensor([math.inf], dtype=torch.float32, device='cpu')))


def fp8_encode(values):
    """Store saturating, round-to-nearest-even E4M3FN as raw uint8 codes."""
    values = values.float()
    magnitude = values.abs().clamp_max(448)
    edges = FP8_EDGES.to(values.device)
    low = torch.bucketize(magnitude.contiguous(), edges)
    code = low + ((magnitude == edges[low]) & ((low & 1) != 0))
    return (code | (values.signbit().to(torch.int64) << 7)).to(torch.uint8).contiguous()


def fp8_decode(codes):
    table = FP8_POSITIVE.to(codes.device)
    magnitude = table[(codes & 127).long()]
    return torch.where((codes & 128) != 0, -magnitude, magnitude)


@torch.inference_mode()
def affine(net, rows, batch=16, device='cuda', bits=3):
    """Fit a centered scalar and vector intercept per head on the native trajectory."""
    device = torch.device(device)
    disable_tf32(device)
    d, heads = net.dh, net.hkv
    moments = {write: torch.zeros((heads, 2 * d + 2), dtype=torch.float64, device=device)
               for write in WRITES}

    def attend(loop, q, k, values, mask, window, native):
        if loop in moments:
            v0, fused = values.split(d, dim=-1)
            x, y = v0.half().double(), fused.double()
            sums = torch.cat((x.sum(dim=(0, 2)), y.sum(dim=(0, 2)),
                              x.square().sum(dim=(0, 2, 3)).unsqueeze(-1),
                              (x * y).sum(dim=(0, 2, 3)).unsqueeze(-1)), dim=-1)
            moments[loop].add_(sums)
        return native(q, k, values, mask)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(rows), batch):
                ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
                net(ids)
    finally:
        net.attention_transform = previous

    levels = torch.tensor(normal_levels(bits), dtype=torch.float32, device='cpu')
    h = signed_hadamard(d)
    plan = {}
    for write, sums in moments.items():
        sx, sy, xx, xy = sums.cpu().split((d, d, 1, 1), dim=-1)
        mean_x, mean_y = sx / rows.size, sy / rows.size
        covariance = xy - (sx * mean_y).sum(dim=-1, keepdim=True)
        variance = xx - (sx * mean_x).sum(dim=-1, keepdim=True)
        a = covariance / variance
        c = (mean_y - a * mean_x).unsqueeze(1).float().contiguous()
        a = a.unsqueeze(-1).float().contiguous()
        plan[write] = {'U': a, 'D': a, 'mean': c, 'H': h, 'levels': levels,
                       'bits': bits, 'polish': False}
    return plan


def metadata_value(stored, meta):
    if meta == 'half':
        return stored.float()
    if meta == 'byte':
        return fp8_decode(stored)
    raise ValueError(f'Unknown per-token metadata format {meta!r}')


def encode_ls(v0, fused, item, meta):
    """Encode a residual using the already FP16-rounded V0 supplied by the reader."""
    x, y = v0.float(), fused.float()
    energy = x.square().sum(dim=-1, keepdim=True)
    alpha = (x * y).sum(dim=-1, keepdim=True) / energy.masked_fill(energy == 0, 1)
    if meta == 'half':
        alpha = alpha.half().contiguous()
    elif meta == 'byte':
        alpha = fp8_encode(alpha)
    else:
        raise ValueError(f'Unknown per-token metadata format {meta!r}')
    residual = y - x * metadata_value(alpha, meta)
    packed, scale = encode(x, residual, {**item, 'B': None})
    if meta == 'byte':
        scale = fp8_encode(scale)
    return packed, scale, alpha


@torch.inference_mode()
def per_token(net, ids, plan, meta='half'):
    """Read V0, its tokenwise prediction, and the quantized residual together."""
    v0 = fused = prediction = rounded_key = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal v0, fused, prediction, rounded_key
        write = SOURCE[loop]
        if loop == 0:
            v0 = values.half().float()
            rounded_key = k.half().float()
            return native(q, rounded_key, v0, mask)
        if loop == write:
            rounded_key = k.half().float()
            fresh = values[..., net.dh:]
            if write in plan:
                item = plan[write]
                packed, scale, alpha = encode_ls(v0, fresh, item, meta)
                prediction = v0 * metadata_value(alpha, meta)
                fused = decode(packed, metadata_value(scale, meta), item)
            else:
                fused = fresh.half().float()
        if write not in plan:
            return native(q, rounded_key, torch.cat((v0, fused), dim=-1), mask)
        x, predicted, az = native(q, rounded_key, torch.cat((v0, prediction, fused), dim=-1), mask).split(net.dh, dim=-1)
        reconstructed = predicted + restore(x, az, {'B': None, 'H': plan[write]['H']})
        return torch.cat((x, reconstructed), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
