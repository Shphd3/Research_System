"""Measure local read and residual-write changes on the native V6 trajectory."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v6score import disable_tf32, load_net


SIDES = ('K', 'F')
FIELDS = ('write', 'side', 'head', 'readers', 'cos', 'common', 'concentration',
          'read_mse', 'write_mse')
GROUP_LENGTH = 32


def head_forward(net, ids, edits):
    """Skip the specified head writes within one causal model forward."""
    deleted = {}
    for side, write, head in edits:
        deleted.setdefault((side, write), []).append(head)
    saved_k = saved_f = v0 = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal saved_k, saved_f, v0
        if loop == 0:
            saved_k, saved_f, v0 = k, values, values
            return native(q, k, values, mask)
        if loop in net.ref_set:
            fused = values[..., net.dh:]
            k_heads = deleted.get(('K', loop), ())
            f_heads = deleted.get(('F', loop), ())
            if k_heads:
                k = k.clone()
                k[:, k_heads] = saved_k[:, k_heads]
            if f_heads:
                fused = fused.clone()
                fused[:, f_heads] = saved_f[:, f_heads]
            saved_k, saved_f = k, fused
        return native(q, saved_k, torch.cat((v0, saved_f), dim=-1), mask)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        return net(ids)
    finally:
        net.attention_transform = previous


def storage_sums(new, old):
    """Per-head sums for tokenwise cosine and the 32-position common energy ratio."""
    cosine = F.cosine_similarity(new, old, dim=-1).sum(dim=(0, 2), dtype=torch.float64)
    length = new.shape[-2]
    complete = length // GROUP_LENGTH
    blocks = new[..., :complete * GROUP_LENGTH, :].unflatten(-2, (complete, GROUP_LENGTH))
    common = blocks.mean(dim=-2).square().sum(dim=(0, 2, 3), dtype=torch.float64) * GROUP_LENGTH
    energy = new.square().sum(dim=(0, 2, 3), dtype=torch.float64)
    return torch.stack((cosine, common, energy))


def attention_concentration(q, k, mask):
    heads = k.shape[1]
    queries = q.unflatten(1, (heads, q.shape[1] // heads))
    scores = (queries @ k.unsqueeze(2).transpose(-1, -2)) * (k.shape[-1] ** -0.5)
    if mask is None:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    scores.masked_fill_(~mask, -torch.inf)
    probabilities = scores.softmax(dim=-1)
    return probabilities.square_().sum(dim=-1).mean(dim=2).sum(dim=(0, 2), dtype=torch.float64)


def reader_write(net, block, loop, xn):
    """Return the reader's per-query-head activations just before W_O."""
    gate = net.q_gates[loop - 1](xn).sigmoid().transpose(1, 2).unsqueeze(-1)
    output_gate = net.og_body[block](xn).unflatten(-1, (net.h, net.dh)).transpose(1, 2)
    scale = net.raw_scale[loop - 1].view(1, net.h, 1, net.dh)

    def before_wo(read):
        raw, src = read.split(net.dh, dim=-1)
        raw = gate * net.yn_raw(raw)
        src = ((1 - gate) * net.yn_src(src)) * output_gate
        return src + scale * raw

    return before_wo


def grouped_write_mse(delta, weight, kv_heads):
    """Apply the W_O columns of each GQA group before squaring its residual delta."""
    q_groups = delta.unflatten(1, (kv_heads, delta.shape[1] // kv_heads))
    grouped = q_groups.transpose(2, 3).flatten(-2)
    columns = weight.unflatten(1, (kv_heads, grouped.shape[-1]))
    residual = torch.einsum('bgti,ogi->bgto', grouped, columns)
    return residual.square().sum(dim=(0, 2, 3), dtype=torch.float64)


def accumulate_batch(net, ids, storage, changes):
    """Collect local counterfactuals while returning only native attention outputs."""
    xn = write = previous_k = previous_f = old_k = old_f = v0 = None

    def capture_xn(module, inputs, output):
        nonlocal xn
        xn = output

    def attend(loop, q, k, values, mask, window, native):
        nonlocal write, previous_k, previous_f, old_k, old_f, v0
        original = native(q, k, values, mask)
        if loop == 0:
            previous_k, previous_f, v0 = k, values, values
            return original
        if loop in net.ref_set:
            write = loop
            fused = values[..., net.dh:]
            old_k, old_f = previous_k, previous_f
            storage[write][0].add_(storage_sums(k, old_k))
            storage[write][1].add_(storage_sums(fused, old_f))
            previous_k, previous_f = k, fused

        block = net.body_layer_map[loop - 1]
        before_wo = reader_write(net, block, loop, xn)
        native_write = before_wo(original)
        weight = net.body_wo[block].weight
        changes[write][:, 0].add_(attention_concentration(q, k, mask))
        for side, (candidate_k, candidate_v) in enumerate(((old_k, values),
                                                          (k, torch.cat((v0, old_f), dim=-1)))):
            candidate = native(q, candidate_k, candidate_v, mask)
            read_delta = (candidate - original).unflatten(1, (net.hkv, net.h // net.hkv))
            changes[write][side, 1].add_(read_delta.square().sum(dim=(0, 2, 3, 4), dtype=torch.float64))
            changes[write][side, 2].add_(grouped_write_mse(before_wo(candidate) - native_write,
                                                         weight, net.hkv))
        return original

    previous_hook = net.attention_transform
    handles = [norm.register_forward_hook(capture_xn) for norm in net.n1]
    try:
        net.attention_transform = attend
        net(ids)
    finally:
        net.attention_transform = previous_hook
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def predict(net, rows, batch, device='cuda'):
    device = torch.device(device)
    disable_tf32(device)
    writes = sorted(net.ref_set)
    reader_counts = dict(zip(writes, np.diff([*writes, net.n_loops]), strict=True))
    storage = {write: torch.zeros((2, 3, net.hkv), dtype=torch.float64, device=device) for write in writes}
    changes = {write: torch.zeros_like(storage[write]) for write in writes}
    for start in range(0, len(rows), batch):
        ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, enabled=False):
            accumulate_batch(net, ids, storage, changes)

    tokens = rows.size
    for write in writes:
        readers = int(reader_counts[write])
        for index, side in enumerate(SIDES):
            cosine, common, energy = storage[write][index].cpu().numpy()
            concentration, read_mse, write_mse = changes[write][index].cpu().numpy()
            metrics = np.stack((cosine / tokens, common / energy,
                                concentration / (tokens * readers), read_mse / tokens,
                                write_mse / tokens))
            if not np.isfinite(metrics).all():
                raise FloatingPointError(f'Non-finite metrics at write={write}, side={side}')
            for head, values in enumerate(metrics.T):
                yield (write, side, head, readers, *values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(args.ckpt, device=device)
    rows = np.load(args.rows, mmap_mode='r')[:args.limit]
    results = list(predict(net, rows, args.batch, device=device))
    with args.out.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(results)


if __name__ == '__main__':
    main()
