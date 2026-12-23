"""Stream V6 values with budget plans and optional three-bit CUDA readers."""

import torch

import budget
import value_quant as vq
import v6cache
from bench_cache import cache_report, combine_differences, differences
from packed_read import read_one, unpack3


FP16 = torch.float16
MODES = ('torch', 'unpack', 'fused')


class StreamCache(v6cache.V6Cache):
    def plan_bytes(self):
        return budget.nbytes(self.plan)


def create(net, batch, capacity, device, plan=None, dtype=FP16):
    base = v6cache.create(net, batch, capacity, device, plan=plan, dtype=dtype)
    return StreamCache(base.capacity, base.dtype, base.buffers, base.plan)


@torch.inference_mode()
def append(net, ids, cache, mode='torch'):
    """Append a chunk without retaining decoded history between calls."""
    if mode not in MODES:
        raise ValueError(f'Unknown cache read mode {mode!r}')
    plan = {} if cache.plan is None else cache.plan
    if mode == 'fused' and (cache.dtype != FP16 or any(item['bits'] != 3 for item in plan.values())):
        raise ValueError('Fused reads require FP16 cache slots and three-bit compressed writes')
    start, length = cache.t, ids.shape[1]
    end = start + length
    if end > cache.capacity:
        raise ValueError(f'Append ends at {end}, beyond cache capacity {cache.capacity}')

    cos, sin = net.cos, net.sin
    next_cos, next_sin = cos.narrow(-2, start, length), sin.narrow(-2, start, length)
    previous = net.attention_transform
    local_start = max(0, start - (net.swa_window - 1))
    fused_token = mode == 'fused' and length == 1
    buffers = cache.buffers
    v0_buffer = buffers['V0']
    masks, pending_rings = {}, {}
    ring_k = ring_f = decoded = None

    def append_ring(name, value):
        chunk = value.to(cache.dtype)
        pending_rings[name] = chunk
        return v6cache.ring_with_chunk(buffers[name], start, chunk)

    def attention(loop, q, k, values, mask, window, native):
        nonlocal ring_k, ring_f, decoded
        write = v6cache.SOURCE[loop]
        k_name, f_name = f'K{write}', f'F{write}'
        item = plan.get(write)
        use_fused = fused_token and loop >= 4
        if loop == 0:
            v0_buffer[..., start:end, :].copy_(values)
        if loop == write:
            if write <= 2:
                ring_k = append_ring(k_name, k)
            else:
                buffers[k_name][..., start:end, :].copy_(k)
            if write != 0:
                fresh = values[..., net.dh:]
                if item is not None:
                    packed, scale = budget.encode(v0_buffer[..., start:end, :].float(), fresh, item)
                    codes = buffers[f'{f_name}_packed']
                    scales = buffers[f'{f_name}_scale']
                    codes[..., start:end, :].copy_(packed)
                    scales[..., start:end, :].copy_(scale)
                    if not use_fused:
                        prefix, prefix_scale = codes[..., :end, :], scales[..., :end, :]
                        if mode != 'torch' and item['bits'] == 3:
                            decoded = unpack3(prefix, prefix_scale, item['levels'])
                        else:
                            decoded = vq.decode(prefix, prefix_scale, item)
                elif write <= 2:
                    ring_f = append_ring(f_name, fresh)
                else:
                    buffers[f_name][..., start:end, :].copy_(fresh)
                    decoded = None

        first = 0 if window is None else local_start
        v0 = v0_buffer[..., first:end, :]
        if use_fused:
            keys = buffers[k_name][..., first:end, :]
            if item is None:
                return read_one(q, keys, v0, buffers[f_name][..., first:end, :])
            codes = buffers[f'{f_name}_packed'][..., first:end, :]
            scales = buffers[f'{f_name}_scale'][..., first:end, :]
            read = read_one(q, keys, v0, codes, scales, item['levels'])
        else:
            if start:
                mask_key = (first, window)
                if mask_key not in masks:
                    distance = (torch.arange(start, end, device=ids.device)[:, None]
                                - torch.arange(first, end, device=ids.device)[None, :])
                    causal = distance >= 0
                    masks[mask_key] = causal if window is None else causal & (distance < window)
                mask = masks[mask_key]
            keys = ring_k if write <= 2 else buffers[k_name][..., first:end, :].float()
            v0 = v0.float()
            if loop == 0:
                return native(q, keys, v0, mask)
            if item is not None:
                fused = decoded[..., first:end, :]
            elif write <= 2:
                fused = ring_f
            else:
                fused = buffers[f_name][..., first:end, :].float()
            read = native(q, keys, torch.cat((v0, fused), dim=-1), mask)
            if item is None:
                return read
        x, az = read.split(net.dh, dim=-1)
        return torch.cat((x, budget.restore(x, az, item)), dim=-1)

    try:
        net.cos, net.sin = next_cos, next_sin
        net.attention_transform = attention
        with torch.autocast(device_type=ids.device.type, enabled=False):
            logits = net(ids)
    finally:
        net.attention_transform = previous
        net.cos, net.sin = cos, sin

    # Failed forwards leave the live rings and the allocation cursor untouched.
    for name, chunk in pending_rings.items():
        v6cache.write_ring(buffers[name], start, chunk)
    cache.t = end
    return logits


@torch.inference_mode()
def compare(net, ids, plan, decode=8, mode='unpack'):
    """Check full prefill and pair identically chunked runs on independent caches."""
    batch, length = ids.shape
    if not 0 < decode < length:
        raise ValueError('Comparison requires a nonempty prefill and tokenwise tail')
    reference_cache = create(net, batch, length, ids.device, plan)
    candidate_cache = create(net, batch, length, ids.device, plan)
    torch_full = append(net, ids, reference_cache)
    expected_full = budget.forward(net, ids, plan)
    torch.testing.assert_close(torch_full, expected_full, atol=0, rtol=0)
    full_torch = combine_differences([differences(expected_full, torch_full)])
    del expected_full
    other_full = append(net, ids, candidate_cache, mode=mode)
    torch.testing.assert_close(other_full, torch_full, atol=0, rtol=0)
    full_mode = combine_differences([differences(torch_full, other_full)])
    del torch_full, other_full, reference_cache, candidate_cache

    reference_cache = create(net, batch, length, ids.device, plan)
    candidate_cache = create(net, batch, length, ids.device, plan)
    boundary = length - decode
    chunks = (ids[:, :boundary], *ids[:, boundary:].split(1, dim=1))
    raw, steps = [], []
    start = 0
    for chunk in chunks:
        reference = append(net, chunk, reference_cache)
        candidate = append(net, chunk, candidate_cache, mode=mode)
        if mode != 'fused':
            torch.testing.assert_close(candidate, reference, atol=0, rtol=0)
        measured = differences(reference, candidate, kl=True)
        raw.append(measured)
        end = start + chunk.shape[1]
        steps.append({'start': start, 'end': end, **combine_differences([measured]),
                      'kl_mean': measured['kl_mean']})
        start = end
        del reference, candidate

    buffers = {name: torch.count_nonzero(tensor != candidate_cache.buffers[name]).item()
               for name, tensor in reference_cache.buffers.items()}
    if mode != 'fused' and any(buffers.values()):
        raise AssertionError(f'Cache storage differs in {mode} mode: {buffers}')
    total = combine_differences(raw)
    total['kl_mean'] = sum(item['kl_mean'] * item['position_count'] for item in raw) / total['position_count']
    return {'mode': mode, 'full_prefill': {'torch_vs_budget': full_torch, 'mode_vs_torch': full_mode},
            'steps': steps, 'total': total, 'buffer_different': buffers,
            'reference_cache': cache_report(reference_cache, length),
            'candidate_cache': cache_report(candidate_cache, length)}
