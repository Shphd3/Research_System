"""Established EVAL positions and reference SAE frequency bins."""

from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F


def load_panel(path):
    frozen = Path(path)
    raw = np.load(frozen / "EVAL_tokens.npy", mmap_mode="r")
    sparse = torch.load(frozen / "EVAL_codes.pt", map_location="cpu", weights_only=False)
    p = torch.load(frozen / "frozen.pt", map_location="cpu", weights_only=False)["p"].double()
    edges = torch.quantile(p[p > 0].log(), torch.linspace(0, 1, 11, dtype=torch.float64))
    bins = torch.bucketize(p.clamp_min(1e-30).log(), edges[1:-1], right=True)
    bins[p == 0] = -1
    return raw, sparse, bins.numpy()


@torch.inference_mode()
def frozen_eval(model, assets, rank, world, device, output):
    was_training = model.training
    model.eval()
    before = [block.moe.load_bias.clone() for block in model.blocks]
    raw, sparse, bins = assets
    width, sequences = 2048, 1024
    local = sequences // world
    results = np.zeros((local, 11, 2), dtype=np.float64)
    offsets = np.arange(width)
    for j in range(0, local, 2):
        start = rank * local + j
        indices = np.arange(start, start + 2)[:, None] * width + offsets
        x = torch.as_tensor(raw[indices], device=device, dtype=torch.long)
        y = torch.as_tensor(raw[indices + 1], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, hidden = model.forward_features(x)
            ce = torch.cat([
                F.cross_entropy(F.linear(h, model.output_weight).float(), t, reduction="none")
                for h, t in zip(hidden.flatten(0, 1).split(128), y.flatten().split(128))
            ])
        losses = ce.reshape(2, width).cpu().numpy().astype(np.float64)
        results[j:j+2, 0, 0] = losses.sum(axis=1)
        results[j:j+2, 0, 1] = width
        right = (start + 2) * width
        feature = sparse["indices"][start * width:right].long().numpy().reshape(2, width, -1)
        active = sparse["values"][start * width:right].float().numpy().reshape(feature.shape) > 0
        family = bins[feature]
        for i in range(2):
            selected = active[i] & (family[i] >= 0)
            groups = family[i][selected]
            weights = np.broadcast_to(losses[i, :, None], selected.shape)[selected]
            results[j+i, 1:, 0] = np.bincount(groups, weights=weights, minlength=10)
            results[j+i, 1:, 1] = np.bincount(groups, minlength=10)
        if rank == 0 and (j + 2) % 128 == 0:
            print(f"Frozen EVAL on rank 0: {j+2}/{local} sequences", flush=True)
    assert all(torch.equal(old, block.moe.load_bias) for old, block in zip(before, model.blocks))
    model.train(was_training)
    if world > 1:
        buffer = torch.as_tensor(results, device=device)
        buffers = [torch.empty_like(buffer) for _ in range(world)]
        dist.all_gather(buffers, buffer)
        results = torch.cat(buffers).cpu().numpy()
    if not np.isfinite(results).all():
        raise FloatingPointError("Frozen EVAL produced nonfinite results.")
    totals = results.sum(0)
    if int(totals[0, 1]) != 2_097_152 or int(totals[1, 1]) != 567_585:
        raise ValueError(f"The fixed-panel position counts changed: {totals[:, 1]}")
    if rank == 0:
        np.savez_compressed(output, results=results)
    return dict(
        eval_sequences=sequences, valid_tokens=int(totals[0, 1]),
        lowest_bin_activations=int(totals[1, 1]), overall_nll=float(totals[0, 0]/totals[0, 1]),
        lowest_bin_nll=float(totals[1, 0]/totals[1, 1]), panel=str(output),
        bin_counts=totals[:, 1].astype(int).tolist(), bin_nll=(totals[:, 0]/totals[:, 1]).tolist(),
    )
