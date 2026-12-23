"""Incremental V6 and Latest inference with sliding and packed value caches."""

from dataclasses import dataclass

import torch

from value_quant import decode, encode, restore


WRITES = (0, 1, 2, 4, 6)
SOURCE = (0, 1, 2, 2, 4, 4, 6, 6, 6, 6)


@dataclass
class V6Cache:
    capacity: int
    dtype: torch.dtype
    buffers: dict
    plan: dict | None
    t: int = 0

    def buffer_bytes(self):
        return {key: tensor.untyped_storage().nbytes() for key, tensor in self.buffers.items()}

    def nbytes(self):
        return sum(self.buffer_bytes().values())

    def logical_bytes(self):
        return sum(tensor[..., :self.t, :].numel() * tensor.element_size()
                   for tensor in self.buffers.values())

    def plan_bytes(self):
        storages = {}
        if self.plan is not None:
            for item in self.plan.values():
                for key in ('B', 'H', 'levels'):
                    tensor = item[key]
                    if tensor is not None:
                        storage = tensor.untyped_storage()
                        storages[storage.device, storage.data_ptr()] = storage.nbytes()
        return sum(storages.values())


def create(net, batch, capacity, device, plan=None, dtype=torch.float16):
    """Allocate fixed-capacity buffers. The caller supplies the plan on the target device."""
    ring = min(capacity, net.swa_window - 1)
    buffers = {}

    def allocate(name, length, width, storage_dtype):
        buffers[name] = torch.empty((batch, net.hkv, length, width), device=device, dtype=storage_dtype)

    allocate('V0', capacity, net.dh, dtype)
    for write in WRITES:
        length = ring if write <= 2 else capacity
        allocate(f'K{write}', length, net.dh, dtype)
        if write == 0:
            continue
        if plan is not None and write in plan:
            allocate(f'F{write}_packed', capacity, net.dh * plan[write]['bits'] // 8, torch.uint8)
            allocate(f'F{write}_scale', capacity, 1, torch.float16)
        else:
            allocate(f'F{write}', length, net.dh, dtype)
    return V6Cache(capacity, dtype, buffers, plan)


def ring_with_chunk(buffer, start, chunk):
    """Read the live ring chronologically, without changing its storage."""
    size = buffer.shape[-2]
    count = min(start, size)
    if count == 0:
        return chunk.float()
    first = (start - count) % size
    stop = min(size, first + count)
    return torch.cat((buffer[..., first:stop, :],
                      buffer[..., :count - (stop - first), :], chunk), dim=-2).float()


def write_ring(buffer, start, chunk):
    size, length = buffer.shape[-2], chunk.shape[-2]
    count = min(size, length)
    if count == 0:
        return
    first = (start + length - count) % size
    split = min(size - first, count)
    buffer[..., first:first + split, :].copy_(chunk[..., length - count:length - count + split, :])
    buffer[..., :count - split, :].copy_(chunk[..., length - count + split:, :])


def read_values(q, k, v0, fused, mask, native, item):
    if fused is None:
        return native(q, k, v0, mask)
    read = native(q, k, torch.cat((v0, fused), dim=-1), mask)
    if item is None:
        return read
    x, az = read.split(v0.shape[-1], dim=-1)
    return torch.cat((x, restore(x, az, item)), dim=-1)


@torch.inference_mode()
def step(net, ids, cache):
    """Append one chunk in place and return logits for its positions."""
    start, length = cache.t, ids.shape[1]
    end = start + length
    if end > cache.capacity:
        raise ValueError(f'Append ends at {end}, beyond cache capacity {cache.capacity}')

    cos, sin = net.cos, net.sin
    next_cos, next_sin = cos.narrow(-2, start, length), sin.narrow(-2, start, length)
    previous = net.attention_transform
    local_start = max(0, start - (net.swa_window - 1))
    v0_buffer = cache.buffers['V0']
    plan = {} if cache.plan is None else cache.plan
    masks = {}
    pending_rings = {}
    ring_k = ring_f = decoded = None

    def append_ring(name, value):
        chunk = value.to(cache.dtype)
        pending_rings[name] = chunk
        return ring_with_chunk(cache.buffers[name], start, chunk)

    def attend(loop, q, k, values, mask, window, native):
        nonlocal ring_k, ring_f, decoded
        write = SOURCE[loop]
        k_name, f_name = f'K{write}', f'F{write}'
        item = plan.get(write)
        if loop == 0:
            v0_buffer[..., start:end, :].copy_(values)
        if loop == write:
            if write <= 2:
                ring_k = append_ring(k_name, k)
            else:
                cache.buffers[k_name][..., start:end, :].copy_(k)
            if write != 0:
                fresh_f = values[..., net.dh:]
                if item is not None:
                    packed, scale = encode(v0_buffer[..., start:end, :].float(), fresh_f, item)
                    codes = cache.buffers[f'{f_name}_packed']
                    scales = cache.buffers[f'{f_name}_scale']
                    codes[..., start:end, :].copy_(packed)
                    scales[..., start:end, :].copy_(scale)
                    # Later readers may be global even when this write reads locally.
                    decoded = decode(codes[..., :end, :], scales[..., :end, :], item)
                elif write <= 2:
                    ring_f = append_ring(f_name, fresh_f)
                else:
                    cache.buffers[f_name][..., start:end, :].copy_(fresh_f)
                    decoded = None

        first = 0 if window is None else local_start
        if start:
            key = (first, window)
            if key not in masks:
                distance = (torch.arange(start, end, device=ids.device)[:, None]
                            - torch.arange(first, end, device=ids.device)[None, :])
                causal = distance >= 0
                masks[key] = causal if window is None else causal & (distance < window)
            mask = masks[key]

        history_k = ring_k if write <= 2 else cache.buffers[k_name][..., first:end, :].float()
        v0 = v0_buffer[..., first:end, :].float()
        if write == 0:
            fused = None
        elif item is not None:
            fused = decoded[..., first:end, :]
        elif write <= 2:
            fused = ring_f
        else:
            fused = cache.buffers[f_name][..., first:end, :].float()
        return read_values(q, history_k, v0, fused, mask, native, item)

    try:
        net.cos, net.sin = next_cos, next_sin
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            logits = net(ids)
    finally:
        net.attention_transform = previous
        net.cos, net.sin = cos, sin

    # Commit the rings only after the forward succeeds. Full-slot writes beyond t are not yet live.
    for name, chunk in pending_rings.items():
        write_ring(cache.buffers[name], start, chunk)
    cache.t = end
    return logits


@torch.inference_mode()
def materialized(net, ids, plan=None, dtype=torch.float16):
    """Reference replay over a full sequence, with no persistent cache or ring."""
    plan = {} if plan is None else plan
    v0 = fused = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal v0, fused
        write = SOURCE[loop]
        item = plan.get(write)
        if loop == 0:
            v0 = values.to(dtype).float()
        elif loop == write:
            fresh_f = values[..., net.dh:]
            fused = (fresh_f.to(dtype).float() if item is None
                     else decode(*encode(v0, fresh_f, item), item))
        return read_values(q, k.to(dtype).float(), v0, fused, mask, native, item)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
