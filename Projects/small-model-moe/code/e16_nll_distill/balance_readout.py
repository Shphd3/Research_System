"""Test an affine SAE readout whose hard-load offset is set only on DEV."""
import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from core import CONFIGS, E, PREVIOUS, RNG, frozen_panels, gpu, history, load_teacher_head, routes, selected_nll, take, write_atomic
from eval_nll import model_from, nll_fit
from evaluate import shuffle_rows
from molecule import csr_gpu


def read_scores(z, state):
    scale = state["scaling"].cpu().numpy().astype(np.float32)
    normalized = z.multiply(1 / scale).tocsr()
    return csr_gpu(normalized) @ state["weights"] + state["bias"]


def dev_offset(scores, k):
    centered = scores - scores.mean(1, keepdim=True)
    scale = (centered.amax(1) - centered.amin(1)).median().clamp_min(1.e-6)
    offset = torch.zeros(E, device=scores.device)
    for _ in range(1200):
        ids = (scores + offset).topk(k, dim=1).indices
        load = ids.ravel().bincount(minlength=E) / (len(scores) * k / E)
        if (load - 1).abs().max() < .025:
            break
        offset += .10 * scale * (1 - load)
        offset -= offset.mean()
    if (load < .8).any() or (load > 1.2).any():
        raise ValueError(f"Calibrated DEV hard load failed: {load.tolist()}")
    return offset, load


@torch.no_grad()
def run(out):
    d, v, _, _, bridge = frozen_panels()
    zv = sparse.load_npz(out / "EVAL_sae.npz")
    zd = sparse.load_npz(out / "DEV_sae.npz")[bridge]
    vv = take(v, slice(None))
    with np.load(PREVIOUS / "EVAL_function.npz") as p:
        original = np.isin(v["positions"], p["positions"])
    head = load_teacher_head()
    for k, rank in CONFIGS:
        for selection in (False, True):
            label = f"k{k}_r{rank}"
            suffix = "_route_selected" if selection else ""
            stem = label + suffix
            route = torch.load(out / f"{stem}_sae_linear.pt", weights_only=True, map_location="cuda")
            dev, ev = read_scores(zd, route), read_scores(zv, route)
            offset, dev_load = dev_offset(dev, k)
            fit = nll_fit(out, k, rank, "route_selected" if selection else "main")
            net = model_from(history(k, rank)["main"], fit)
            order = gpu(shuffle_rows(v["site"], v["rare"], v["content"], original, RNG + k))
            out_file = out / f"{stem}_arms.npz"
            with np.load(out_file) as parts:
                result = dict(parts)
            for uniform in (False, True) if k == 2 else (False,):
                label = "_calibrated_uniform" if uniform else "_calibrated"
                ids, alpha = routes(ev + offset, k, soft=not uniform)
                result["sae" + label] = selected_nll(head, net, vv, alpha).cpu().numpy()
                result["random" + label] = selected_nll(head, net, vv, alpha[order]).cpu().numpy()
                result["sae" + label + "_ids"] = ids.cpu().numpy()
                result["random" + label + "_ids"] = ids[order].cpu().numpy()
                print(stem, label, "DEV load", dev_load.tolist(), "rare NLL",
                      round(float(result["sae" + label][v["rare"]].mean()), 6), flush=True)
            write_atomic(out_file, **result, calibrated_DEV_load=dev_load.cpu().numpy(),
                         calibrated_offset=offset.cpu().numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    torch.set_num_threads(4)
    run(out)
