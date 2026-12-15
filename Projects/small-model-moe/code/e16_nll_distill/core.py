"""Frozen teacher cache interface and rank-constrained L27 replacements."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
import torch
from torch import nn

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "e16_topk_distill"))
from replay import EXP, PREVIOUS, MODEL_MANIFEST, SEQ, SEED, digest, native_nll
from inputs import load_model, read_codes
from evaluate import tensor_panel, evaluate, write_atomic
from function import gpu, reduced_rank, scopes

PARENT = EXP / "1129_e16_topk_distill"
CONFIGS = ((1, 128), (2, 64))
E = 8
RNG = SEED + 1130
CHUNK = 384
TEMPS = (.1, .25, .5)


def frozen_panels():
    d, v = (tensor_panel(PARENT / f"{name}_panel.npz") for name in ("DEV", "EVAL"))
    if len(v["positions"]) != 131072 or v["rare"].sum() != 21728 or v["native_max_abs"][0] != 0:
        raise ValueError("Original weighted EVAL panel disagrees")
    with np.load(PREVIOUS / "DEV_layout.npz") as raw:
        _, folds = scopes(d["positions"], raw["docs"])
    # Partition the original bridge by whole source documents, and keep all
    # original expert-fitting rows in their original folds.
    eligible = folds == 2
    docs = np.unique(d["doc"][eligible])
    chosen = np.random.default_rng(RNG).permutation(docs)
    valid = eligible & np.isin(d["doc"], chosen[:max(1, len(docs) // 4)])
    bridge = eligible & ~valid
    memberships = (folds == 0, folds == 1, valid, bridge)
    for i, first in enumerate(memberships):
        for second in memberships[:i]:
            if np.intersect1d(d["doc"][first], d["doc"][second]).size:
                raise ValueError("Document leakage across splits")
    return d, v, folds, valid, bridge


def take(panel, at):
    return {name: panel[name][at] for name in ("hidden", "teacher", "residual", "targets")}


def make_cache(out):
    summary = json.loads((PARENT / "sha256_manifest.json").read_text())
    for f in ("DEV_panel.npz", "EVAL_panel.npz", "native.npz", "summary.csv"):
        if digest(PARENT / f) != summary["artifacts"][f]:
            raise ValueError(f"Frozen parent SHA256 differs for {f}")
    for split in ("DEV", "EVAL"):
        with np.load(PARENT / f"{split}_panel.npz") as a:
            positions = a["positions"]
        z = read_codes(split)[positions].tocsr()
        if z.shape != (len(positions), 30000) or z.getnnz(axis=1).max() > 32:
            raise ValueError("Unexpected SAE shape or sparsity")
        sparse.save_npz(out / f"{split}_sae.npz", z)
        print(f"{split}: {z.shape}, {z.nnz} positive SAE activations", flush=True)
    d, v, folds, valid, bridge = frozen_panels()
    write_atomic(out / "folds.npz", folds=folds, temperature_validation=valid, bridge=bridge)
    print("Frozen DEV", {i: int((folds == i).sum()) for i in (-1, 0, 1, 2)},
          "temperature validation", int(valid.sum()), "bridge train", int(bridge.sum()),
          "EVAL", len(v["positions"]), flush=True)


def load_teacher_head():
    model, _ = load_model(MODEL_MANIFEST)
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("The teacher must be frozen")
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise ValueError("The frozen vocabulary head is not tied")
    return model


class Reduced(nn.Module):
    def __init__(self, factors):
        super().__init__()
        a, b = (p.clone() for p in factors)
        # Equalize the scale of the two factors without changing the linear operator.
        scale = (b.norm(dim=1) / a.norm(dim=0).clamp_min(1e-8)).sqrt().clamp_min(1e-6)
        self.left = nn.Parameter(a * scale)
        self.right = nn.Parameter(b / scale[:, None])

    def forward(self, x):
        return (x @ self.left) @ self.right


class Experts(nn.Module):
    def __init__(self, start):
        super().__init__()
        self.register_buffer("mu_x", start["mu_x"].clone())
        self.register_buffer("mu_y", start["mu_y"].clone())
        self.shared = Reduced(start["shared"])
        self.experts = nn.ModuleList(Reduced(v) for v in start["experts"])

    def components(self, h):
        x = h - self.mu_x
        return self.shared(x) + self.mu_y, torch.stack([m(x) for m in self.experts], dim=1)

    def forward(self, h, alpha):
        base, expert = self.components(h)
        return base + (expert * alpha[:, :, None]).sum(1)


class Global(nn.Module):
    def __init__(self, panel):
        super().__init__()
        x, y = panel["hidden"], panel["teacher"]
        self.register_buffer("mu_x", x.mean(0))
        self.register_buffer("mu_y", y.mean(0))
        self.map = Reduced(reduced_rank(x - self.mu_x, y - self.mu_y, 192))

    def forward(self, h):
        return self.map(h - self.mu_x) + self.mu_y


def balanced_price(cost, tau):
    bias = torch.zeros(cost.shape[1], device=cost.device)
    for _ in range(250):
        p = (-(cost + bias) / tau).softmax(1)
        ratio = p.mean(0) * p.shape[1]
        if (ratio - 1).abs().max() < .005:
            break
        bias += tau * ratio.clamp_min(1e-8).log()
        bias -= bias.mean()
    if (ratio < .8).any() or (ratio > 1.2).any():
        raise ValueError(f"Soft balance failure: {ratio.tolist()}")
    return bias, ratio


def routes(score, k, soft=True):
    ids = score.topk(k, dim=1).indices
    coeff = score.gather(1, ids).softmax(1) if soft else torch.full_like(ids, 1 / k, dtype=score.dtype)
    return ids, torch.zeros_like(score).scatter_(1, ids, coeff)


def chunk_ce(head, residual, output, target):
    return native_nll(head, residual, output, target)


@torch.no_grad()
def singleton_nll(head, net, panel):
    results = []
    for a in range(0, len(panel["hidden"]), CHUNK):
        s = slice(a, a + CHUNK)
        shared, branches = net.components(panel["hidden"][s])
        rr, tt = panel["residual"][s], panel["targets"][s]
        results.append(torch.stack([chunk_ce(head, rr, shared + branches[:, j], tt) for j in range(E)], dim=1))
    v = torch.cat(results)
    if not torch.isfinite(v).all():
        raise ValueError("Nonfinite singleton NLL")
    return v


@torch.no_grad()
def selected_nll(head, net, panel, alpha=None):
    result = []
    for a in range(0, len(panel["hidden"]), CHUNK):
        s = slice(a, a + CHUNK)
        y = net(panel["hidden"][s]) if alpha is None else net(panel["hidden"][s], alpha[s])
        result.append(chunk_ce(head, panel["residual"][s], y, panel["targets"][s]))
    return torch.cat(result)


def history(k, r):
    path = PARENT / f"k{k}_r{r}_raw.pt"
    return torch.load(path, weights_only=True, map_location="cuda")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    make_cache(args.out)
