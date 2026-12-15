"""Frozen gradient geometry and reversible one-step QKV interventions on R4."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from evidence import make_batch, make_panel
from frozen import cpu, interval, put, r4_load, sha256


NAMES = tuple("layer.w_" + c + ".weight" for c in ("q", "k", "v"))


def batches(records, pad, size=6):
    for start in range(0, len(records), size):
        yield make_batch(records[start:start + size], pad, labels=1)


def answer_loss(model, ids, use, weights=None):
    if weights is None:
        logits = model(ids, 4)
    else:
        logits = functional_call(model, weights, (ids, 4))
    rows, columns = use.nonzero(as_tuple=True)
    ce = F.cross_entropy(logits[rows, columns].float(), ids[rows, columns + 1], reduction="none")
    item = torch.zeros(len(ids), device=ids.device).scatter_add_(0, rows, ce) / use.sum(1)
    return item


def choose_by_fact(panel, split, n, seed, exclude=frozenset()):
    groups = defaultdict(list)
    for row in panel:
        if row["split"] == split and row["group"] not in exclude:
            groups[row["fact"]].append(row)
    found = []
    used = set()
    for i in np.random.default_rng(seed).permutation(len(groups)):
        rows = list(groups.values())[i]
        group = rows[0]["group"]
        if group in used or len(rows) != 2:
            continue
        found.extend(rows)
        used.add(group)
        if len(used) >= n:
            break
    return found, used


def collect(model, parameters, records, pad):
    gradients = []
    for ids, _, use, _ in batches(records, pad, size=2):
        part = answer_loss(model, ids, use)
        grad = torch.autograd.grad(part.mean(), parameters)
        flat = torch.cat([v.flatten() for v in grad]).float()
        if not torch.isfinite(flat).all():
            raise FloatingPointError("nonfinite R4 gradient")
        gradients.append(flat)
    return torch.stack(gradients)


def pack(template, delta, dose):
    step = delta / delta.norm().clamp_min(1e-12) * dose
    parts = step.split([p.numel() for p in template])
    return {key: p.detach() - d.view_as(p) for key, p, d in zip(NAMES, template, parts)}


def evaluate(model, records, pad, changes):
    with torch.inference_mode():
        vals = {key: [] for key in changes}
        for ids, _, use, _ in batches(records, pad):
            for key, weights in changes.items():
                vals[key].append(cpu(answer_loss(model, ids, use, weights)))
    return {k: np.concatenate(v).reshape(-1, 2) for k, v in vals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    model, state = r4_load(args.checkpoint)
    weights = tuple(dict(model.named_parameters())[k] for k in NAMES)
    for name, p in model.named_parameters():
        p.requires_grad_(name in NAMES)
    all_rows, pad, dropped = make_panel("R4")
    common_fit, used = choose_by_fact(all_rows, "common_fit", 20, 810)
    tail_fit, used_tail = choose_by_fact(all_rows, "tail_fit", 20, 1016, used)
    common_eval, used_eval = choose_by_fact(all_rows, "common_eval", 60, 4161, used | used_tail)
    tail_eval, _ = choose_by_fact(all_rows, "tail_eval", 40, 5322, used | used_tail | used_eval)
    if min(map(len, (common_fit, tail_fit, common_eval, tail_eval))) < 20:
        raise ValueError("Too few independent Wikipedia groups")
    gc = collect(model, weights, common_fit, pad)
    gt = collect(model, weights, tail_fit, pad)
    normalized = F.normalize(gc, dim=-1)
    gram = normalized @ normalized.T
    spectrum, frame = torch.linalg.eigh(gram)
    span = ((frame[:, -8:] / spectrum[-8:].clamp_min(1e-9).sqrt()).T @ normalized)
    coordinates = gt @ span.T
    tail, common = gt.mean(0), gc.mean(0)
    projected = (tail @ span.T) @ span
    orthogonal = tail - projected
    size = torch.cat([v.detach().flatten() for v in weights]).norm()
    changes = {"original": None}
    for scale in (1e-4, 3e-4):
        for key, g in (("tail_raw", tail), ("tail_orthogonal", orthogonal),
                       ("tail_common_component", projected), ("common", common)):
            changes[key + f"_{scale:.0e}"] = pack(weights, g, dose=scale * size)
    summary = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
               "checkpoint_state": state, "source_sha256": sha256(__file__),
               "counts": [len(x) for x in (common_fit, tail_fit, common_eval, tail_eval)],
               "dose_weight_base_norm": float(size), "rank": 8, "metric": "answer token average CE",
               "kappa_per_tail_gradient": interval(cpu(coordinates.square().sum(-1) / gt.square().sum(-1))),
               "kappa_of_tail_mean": float(projected.square().sum() / tail.square().sum()),
               "cos_tail_to_common_mean": float(F.cosine_similarity(tail, common, dim=0)),
               "cos_per_fact_to_common_mean": interval(cpu(F.cosine_similarity(gt, common.unsqueeze(0)))),
               "gram_parity_max": float((span @ span.T - torch.eye(8, device=span.device)).abs().max()),
               "device": torch.cuda.get_device_name(), "precision": "fp32", "completed": True}
    for label, records in (("common_eval", common_eval), ("tail_eval", tail_eval)):
        actual = evaluate(model, records, pad, changes)
        base = actual["original"]
        summary[label] = {arm: {**interval(loss - base), "items_harmed": int((loss > base).sum())}
                          for arm, loss in actual.items() if arm != "original"}
        for scale in (1e-4, 3e-4):
            suffix = f"_{scale:.0e}"
            summary[label]["orthogonal_minus_raw" + suffix] = interval(
                actual["tail_orthogonal" + suffix] - actual["tail_raw" + suffix])
        np.savez_compressed(args.output / f"{label}_by_fact.npz", **actual)
    panels = {"common_fit": common_fit, "tail_fit": tail_fit, "common_eval": common_eval, "tail_eval": tail_eval}
    put(args.output / "H07_frozen_r4.json", summary)
    put(args.output / "panels.json", {k: [{f: x[f] for f in ("group", "fact", "stratum", "split", "order")}
                                         for x in v] for k, v in panels.items()})
    print("R4 gradient replay complete", flush=True)


if __name__ == "__main__":
    main()
