"""Compare address truncation with replacing distant fused values in V6."""

import torch

from v6cache import SOURCE, materialized
from v6score import disable_tf32


GLOBAL_READERS = (4, 7, 9)
MODES = ('native', 'truncate', 'zero', 'identity', 'matrix')


def matched_history(total_tokens, head_dim):
    """Match the capacity of a full three-bit F slot with FP16 F rows."""
    return total_tokens * (3 * head_dim // 8 + 2) // (2 * head_dim)


def history_masks(length, history, sinks, device):
    positions = torch.arange(length, device=device)
    distance = positions[:, None] - positions[None, :]
    causal = distance >= 0
    keep = causal & ((positions[None, :] < sinks) | (distance <= history - sinks))
    return causal, keep


def read_limited(q, k, values, mask, native, causal, keep, mode, b=None):
    """Apply a per-query intervention on a native body attention read."""
    visible = causal if mask is None else mask & causal
    far = visible & ~keep
    original = native(q, k, values, mask)
    if not far.any():
        return original
    affected = far.any(dim=-1)[None, None, :, None]
    if mode == 'truncate':
        restricted = native(q, k, values, visible & keep)
        return torch.where(affected, restricted, original)

    hkv, d = k.shape[1], k.shape[-1]
    grouped_q = q.unflatten(1, (hkv, q.shape[1] // hkv))
    scores = (grouped_q @ k.unsqueeze(2).transpose(-2, -1)) * (d ** -0.5)
    weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
    far_weights = weights.masked_fill(~far, 0)
    v0, fused = values.split(d, dim=-1)
    delta = -(far_weights @ fused.unsqueeze(2))
    if mode != 'zero':
        prediction = far_weights @ v0.unsqueeze(2)
        if mode == 'matrix':
            prediction = prediction @ b.unsqueeze(1)
        delta = delta + prediction
    x, y = original.split(d, dim=-1)
    return torch.cat((x, torch.where(affected, y + delta.flatten(1, 2), y)), dim=-1)


@torch.inference_mode()
def forward(net, ids, mode, history=255, sinks=0, plan=None, writes=(4, 6)):
    """Replay the usual FP16 cache rounding and intervene only at selected readers."""
    if mode not in MODES:
        raise ValueError(f'Unknown distance mode {mode!r}')
    if not 0 <= sinks <= history:
        raise ValueError('Sinks must fit inside the nonnegative history budget')
    if net.training:
        raise ValueError('Distance replay requires eval mode')
    disable_tf32(ids.device)
    if mode == 'native' or not writes:
        return materialized(net, ids)

    causal, keep = history_masks(ids.shape[1], history, sinks, ids.device)
    v0 = fused = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal v0, fused
        key = k.half().float()
        if loop == 0:
            v0 = values.half().float()
            return native(q, key, v0, mask)

        write = SOURCE[loop]
        if loop == write:
            fused = values[..., net.dh:].half().float()
        rounded = torch.cat((v0, fused), dim=-1)
        if write not in writes or (mode == 'truncate' and (loop not in GLOBAL_READERS or window is not None)):
            return native(q, key, rounded, mask)
        predictor = plan[write]['B'] if mode == 'matrix' else None
        return read_limited(q, key, rounded, mask, native, causal, keep, mode, predictor)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous
