"""Triton 3.0 single-query attention over FP16 or three-bit value caches."""

from importlib.util import find_spec

import torch

from value_quant import decode


TILE = 32

if find_spec('triton') is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _plane_values(pointer, d, stride, active):
        base = pointer + (d // 8) * 3 * stride
        bit = d % 8
        p0 = tl.load(base, active, other=0).to(tl.int32)
        p1 = tl.load(base + stride, active, other=0).to(tl.int32)
        p2 = tl.load(base + 2 * stride, active, other=0).to(tl.int32)
        return ((p0 >> bit) & 1) | (((p1 >> bit) & 1) << 1) | (((p2 >> bit) & 1) << 2)

    @triton.jit(do_not_specialize=['T', 'N'])
    def _unpack3(P, S, L, Out, T, N, pb, ph, pt, sb, sh, st, ls,
                 H: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        dim = tl.arange(0, D)
        batch, head, token = row // (H * T), (row // T) % H, row % T
        active = row < N
        pointers = P + batch * pb + head * ph + token * pt
        codes = _plane_values(pointers[:, None], dim[None, :], 1, active[:, None])
        scale = tl.load(S + batch * sb + head * sh + token * st, active, other=0).to(tl.float32)
        levels = tl.load(L + codes * ls)
        tl.store(Out + row[:, None] * D + dim[None, :], levels * scale[:, None], active[:, None])

    @triton.jit(do_not_specialize=['T', 'NT'])
    def _read_tiles(Q, K, V0, F, S, L, Partial, T, NT,
                    qb, qh, qd, kb, kh, kt, kd, vb, vh, vt, vd,
                    fb, fh, ft, fd, sb, sh, st, ls,
                    D: tl.constexpr, BT: tl.constexpr, INV_SQRT: tl.constexpr,
                    PACKED: tl.constexpr):
        query_head, tile = tl.program_id(0), tl.program_id(1)
        batch, head = query_head // 8, query_head % 8
        kv_head = head // 2
        token = tile * BT + tl.arange(0, BT)
        dim = tl.arange(0, D)
        active = token < T
        query = tl.load(Q + batch * qb + head * qh + dim * qd)
        key_row = K + batch * kb + kv_head * kh + token * kt
        key = tl.load(key_row[:, None] + dim[None, :] * kd, active[:, None], other=0).to(tl.float32)
        score = tl.sum(key * query[None, :], axis=1) * INV_SQRT
        score = tl.where(active, score, -float('inf'))
        maximum = tl.max(score, axis=0)
        weight = tl.exp(score - maximum)
        denom = tl.sum(weight, axis=0)

        v0_row = V0 + batch * vb + kv_head * vh + token * vt
        shallow = tl.load(v0_row[:, None] + dim[None, :] * vd, active[:, None], other=0).to(tl.float32)
        f_row = F + batch * fb + kv_head * fh + token * ft
        if PACKED:
            codes = _plane_values(f_row[:, None], dim[None, :], fd, active[:, None])
            scale = tl.load(S + batch * sb + kv_head * sh + token * st, active, other=0).to(tl.float32)
            fused = tl.load(L + codes * ls) * scale[:, None]
        else:
            fused = tl.load(f_row[:, None] + dim[None, :] * fd, active[:, None], other=0).to(tl.float32)

        row = Partial + (query_head * NT + tile) * (2 + 2 * D)
        tl.store(row, maximum)
        tl.store(row + 1, denom)
        tl.store(row + 2 + dim, tl.sum(weight[:, None] * shallow, axis=0))
        tl.store(row + 2 + D + dim, tl.sum(weight[:, None] * fused, axis=0))

    @triton.jit(do_not_specialize=['NT'])
    def _merge_tiles(Partial, Out, NT, D: tl.constexpr, MERGE: tl.constexpr):
        head = tl.program_id(0)
        tile = tl.arange(0, MERGE)
        dim = tl.arange(0, 2 * D)
        active = tile < NT
        row = Partial + (head * NT + tile) * (2 + 2 * D)
        maxima = tl.load(row, active, other=-float('inf'))
        sums = tl.load(row + 1, active, other=0)
        weight = tl.exp(maxima - tl.max(maxima, axis=0))
        numerator = tl.load(row[:, None] + 2 + dim[None, :], active[:, None], other=0)
        result = tl.sum(numerator * weight[:, None], axis=0) / tl.sum(sums * weight, axis=0)
        tl.store(Out + head * (2 * D) + dim, result)
else:
    triton = None


def _check_layout(tensor, name):
    if tensor.layout != torch.strided or any(stride < 0 for stride in tensor.stride()):
        raise ValueError(f'{name} requires a strided tensor with nonnegative strides')


def _check_tensor(tensor, name, shape, dtype, device):
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(f'{name} must have shape {shape}, dtype {dtype}, and device {device}')
    _check_layout(tensor, name)


def _check_packed(packed, scale, levels, shape, device):
    b, h, t, d = shape
    _check_tensor(packed, 'packed', (b, h, t, 3 * d // 8), torch.uint8, device)
    _check_tensor(scale, 'scale', (b, h, t, 1), torch.float16, device)
    _check_tensor(levels, 'levels', (8,), torch.float32, device)


def _check_read(q, k, v0, f, scale, levels):
    b, h, query_length, d = q.shape
    if b == 0 or h != 8 or query_length != 1 or d not in (32, 128) or k.shape[-2] == 0:
        raise ValueError('Expected a nonempty single-query batch with eight Q heads and head width 32 or 128')
    shape = (b, 4, k.shape[-2], d)
    _check_tensor(q, 'q', (b, 8, 1, d), torch.float32, q.device)
    _check_tensor(k, 'k', shape, torch.float16, q.device)
    _check_tensor(v0, 'v0', shape, torch.float16, q.device)
    if (scale is None) != (levels is None):
        raise ValueError('Packed reads require both scale and levels')
    if scale is None:
        _check_tensor(f, 'f', shape, torch.float16, q.device)
    else:
        _check_packed(f, scale, levels, shape, q.device)
    return shape


def _require_cuda(tensor):
    if tensor.device.type != 'cuda':
        raise ValueError('The Triton operator requires CUDA tensors')
    if triton is None:
        raise ModuleNotFoundError('The CUDA operators require Triton')


def unpack3(packed, scale, levels):
    """Materialize decoded values. Batch and head strides may include unused capacity."""
    _require_cuda(packed)
    b, h, t, width = packed.shape
    d = width * 8 // 3
    if min(b, h, t) == 0 or d not in (32, 128) or width != 3 * d // 8:
        raise ValueError('Expected nonempty three-bit planes for head width 32 or 128')
    _check_packed(packed, scale, levels, (b, h, t, d), packed.device)
    if packed.stride()[-2:] != (width, 1) or scale.stride()[-2:] != (1, 1):
        raise ValueError('unpack3 requires adjacent byte lanes and adjacent time rows')
    count = b * h * t
    with torch.cuda.device(packed.device):
        output = torch.empty((b, h, t, d), dtype=torch.float32, device=packed.device)
        _unpack3[(triton.cdiv(count, 8),)](packed, scale, levels, output, t, count,
                                         *packed.stride()[:3], *scale.stride()[:3], levels.stride(0),
                                         H=h, D=d, ROWS=8, num_warps=4)
    return output


def read_one(q, k, v0, f, scale=None, levels=None):
    """Return [AV0 | AF] or [AV0 | AZ] from an already sliced KV prefix."""
    _require_cuda(q)
    b, _, t, d = _check_read(q, k, v0, f, scale, levels)
    packed = scale is not None
    tiles = triton.cdiv(t, TILE)
    merge = triton.next_power_of_2(tiles)
    scales, codebook = (scale, levels) if packed else (f, f)
    with torch.cuda.device(q.device):
        partial = torch.empty((b * 8, tiles, 2 + 2 * d), dtype=torch.float32, device=q.device)
        output = torch.empty((b, 8, 1, 2 * d), dtype=torch.float32, device=q.device)
        _read_tiles[(b * 8, tiles)](q, k, v0, f, scales, codebook, partial, t, tiles,
                                   q.stride(0), q.stride(1), q.stride(3),
                                   *k.stride(), *v0.stride(), *f.stride(),
                                   *scales.stride()[:3], codebook.stride(0),
                                   D=d, BT=TILE, INV_SQRT=d ** -0.5, PACKED=packed,
                                   num_warps=4, enable_fp_fusion=False)
        _merge_tiles[(b * 8,)](partial, output, tiles, D=d, MERGE=merge, num_warps=4)
    return output


def reference_read(q, k, v0, f, scale=None, levels=None):
    """FP32 Torch reference with KV heads shared across two queries by broadcasting."""
    b, hkv, _, d = _check_read(q, k, v0, f, scale, levels)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=q.device.type, enabled=False):
            query = q.reshape(b, hkv, 2, d)
            key = k.float().transpose(-2, -1)
            weights = ((query @ key) * (d ** -0.5)).softmax(dim=-1)
            values = f.float() if scale is None else decode(f, scale, {'bits': 3, 'levels': levels})
            return torch.cat((weights @ v0.float(), weights @ values), dim=-1).reshape(b, 8, 1, 2 * d)
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
