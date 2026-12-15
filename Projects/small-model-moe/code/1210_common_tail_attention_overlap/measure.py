#!/usr/bin/env python3
"""Measure the two v1 quantities and the paired finite interventions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from overlap_metrics import (
    common_eigen, describe, exact_update_directions, gaussian_bases, gram_matrix,
    kappa_stats, means_operator, paired_interval, paired_logits_a, random_kappa, svd_bases,
)
from qualify import qualify
from runtime import FrozenLM, QueryReplay, gradient_rows, make_batch


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def save(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def announce(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


@torch.no_grad()
def native_losses(model, rows, size, pad):
    losses = [
        model.losses(make_batch(part, pad)).cpu()
        for part in batches(rows, size)
    ]
    return torch.cat(losses).numpy()


@torch.no_grad()
def choose_common(model, rows, size, pad, cap):
    passed = defaultdict(list)
    ranks = {}
    for part in batches(rows, size):
        batch = make_batch(part, pad)
        logits = model.logits(batch)
        gaps = logits[batch["index"], batch["targets"]] - logits[batch["index"], batch["distractor_id"]]
        for row, gap in zip(part, gaps.cpu().tolist(), strict=True):
            passed[(row["split"], row["fact"])].append(gap > 0)
            ranks[row["split"], row["fact"], row["order"]] = gap
    selected = defaultdict(list)
    chosen = set()
    for row in rows:
        role, fact = row["split"], row["fact"]
        if (role, fact) in chosen:
            continue
        cell = (role, row["stratum"])
        if len(passed[role, fact]) == 2 and all(passed[role, fact]) and len(selected[cell]) < cap:
            selected[cell].append(fact)
            chosen.add((role, fact))
    return {
        "facts": {role: sorted(fact for part, fact in chosen if part == role)
                  for role in ("common_fit", "common_eval")},
        "selected_per_cell": {"/".join(k): len(v) for k, v in sorted(selected.items())},
        "rows_considered": len(rows),
        "both_orders_pass": sum(len(v) == 2 and all(v) for v in passed.values()),
        "margin_by_first_token": [{"split": k[0], "fact": k[1], "order": k[2], "gap": v}
                                  for k, v in ranks.items()],
    }


@torch.no_grad()
def read_attention(model, layer, rows, size, pad, probe):
    data_by_batch = []
    losses = []
    with model.attention(layer, probe):
        for part in batches(rows, size):
            probe.batch = make_batch(part, pad)
            losses.append(model.losses(probe.batch).cpu())
            data_by_batch.append(probe.data)
    return data_by_batch, torch.cat(losses).numpy()


def measure_a(model, layer, common, targets, size, pad, settings, seed, out):
    captures, _ = read_attention(model, layer, common, size, pad, QueryReplay("capture"))
    q_fit, k_fit = [torch.cat([x[i] for x in captures]) for i in range(2)]
    q_basis, k_basis = svd_bases(q_fit), svd_bases(k_fit)
    pairs, target_nll = read_attention(model, layer, targets, size, pad, QueryReplay("candidates"))
    q, k_evidence, k_distractor = [torch.cat([x[i] for x in pairs]) for i in range(3)]
    scale = pairs[0][3]
    measured = {}
    arrays = {}
    for rank in settings["ranks"]:
        if rank > min(q_basis.shape[-1], k_basis.shape[-1]):
            continue
        a = paired_logits_a(q, k_evidence, k_distractor, q_basis[:, :, :rank], k_basis[:, :, :rank], scale).numpy()
        measured[str(rank)] = describe(a)
        arrays[f"a_r{rank}"] = a

    rank = settings["primary_rank"]
    full, full_nll = read_attention(model, layer, targets, size, pad, QueryReplay("full"))
    full_mass = torch.cat([x[1] for x in full]).numpy()
    with_removal, removed_nll = read_attention(
        model, layer, targets, size, pad,
        QueryReplay("remove", q_basis[:, :, :rank].cuda(), k_basis[:, :, :rank].cuda()),
    )
    removed_mass = torch.cat([x[1] for x in with_removal]).numpy()
    a_from_removal = torch.cat([x[0] for x in with_removal]).numpy()
    if not np.allclose(a_from_removal, arrays[f"a_r{rank}"], atol=2e-5, rtol=2e-5):
        raise ArithmeticError("The replay and direct QK common-score implementations differ")
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    control_mass, control_nll = [], []
    for _ in range(settings["random_projections"]):
        random_q = gaussian_bases(q_basis.shape, rank, generator).cuda()
        random_k = gaussian_bases(k_basis.shape, rank, generator).cuda()
        control, losses = read_attention(model, layer, targets, size, pad, QueryReplay("remove", random_q, random_k))
        control_mass.append(torch.cat([x[1] for x in control]).numpy())
        control_nll.append(losses)
    rand_mass = np.stack(control_mass).mean(axis=0)
    rand_nll = np.stack(control_nll).mean(axis=0)
    stats = {
        "remove_common_delta_mass": (removed_mass - full_mass).mean(axis=1),
        "remove_common_delta_nll": removed_nll - full_nll,
        "remove_random_delta_mass": (rand_mass - full_mass).mean(axis=1),
        "remove_random_delta_nll": rand_nll - full_nll,
        "common_minus_random_mass": (removed_mass - rand_mass).mean(axis=1),
        "common_minus_random_nll": removed_nll - rand_nll,
    }
    primary = {
        key: paired_interval(targets, values, rng, settings["bootstrap_replicates"])
        for key, values in stats.items()
    }
    np.savez_compressed(
        out / "a_per_query.npz", **arrays, **stats, native_nll=target_nll,
        full_nll=full_nll, removed_nll=removed_nll, full_mass=full_mass, removed_mass=removed_mass,
        fact=np.asarray([x["fact"] for x in targets]),
        pair=np.asarray([x["group"] for x in targets]),
        stratum=np.asarray([x["stratum"] for x in targets]),
        order=np.asarray([x["order"] for x in targets]),
    )
    payload = {
        "primary_rank": rank, "query_count": len(targets), "query_heads": int(q.shape[1]),
        "base_nll": float(full_nll.mean()), "base_evidence_mass": float(full_mass.mean()),
        "replay_max_nll_difference": float(np.abs(full_nll - target_nll).max()),
        "a_distribution": measured, "paired_interventions": primary,
    }
    save(out / "a.json", payload)
    announce("a_complete", rank=rank, n=len(targets), a=measured[str(rank)], effects=primary)
    return payload


def measure_kappa(model, layer, rows, split, settings, seed, out, counts, pad):
    n_common, n_fit, n_eval = split
    dimension = sum(x.weight.numel() for x in model.projections(layer))
    bank = torch.empty((len(rows), dimension), dtype=torch.float32)
    losses = np.empty(len(rows))
    index = 0
    for part in batches(rows, settings["batch_size"]):
        grads, nll, _ = gradient_rows(model, layer, make_batch(part, pad))
        after = index + len(part)
        bank[index:after] = grads
        losses[index:after] = nll.numpy()
        index = after
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite target NLL during gradient collection")
    announce("gradients_collected", common=n_common, tail_fit=n_fit, tail_eval=n_eval, dimension=dimension)
    gram = gram_matrix(bank, settings["gram_chunk"])
    if not np.isfinite(gram).all():
        raise FloatingPointError("Nonfinite gradient Gram")
    eigenvalue, vectors = common_eigen(gram, n_common)
    ranks = [r for r in settings["ranks"] if r <= len(eigenvalue)]
    rank = settings["primary_rank"]
    if rank not in ranks:
        raise ValueError(f"Only {len(eigenvalue)} supported Common directions")
    strata = sorted(counts)
    weights = np.asarray([counts[r] for r in strata], dtype=float)
    weights /= weights.sum()
    report = {
        "ambient_parameters": dimension, "common_gradient_rows": n_common,
        "common_numerical_rank": len(eigenvalue), "primary_rank": rank,
        "strata": strata, "weights": weights.tolist(), "tail": {},
    }
    rng = np.random.default_rng(seed)
    for label, tail_slice in (
        ("fit", slice(n_common, n_common + n_fit)), ("eval", slice(n_common + n_fit, len(rows)))
    ):
        cross = gram[:n_common, tail_slice]
        tail = gram[tail_slice, tail_slice]
        means = means_operator(rows[tail_slice], strata)
        stats, averaged_gram, denom = kappa_stats(tail, cross, means, eigenvalue, vectors, weights, ranks)
        report["tail"][label] = {
            "rows": len(tail), "per_stratum_rows": dict(Counter(x["stratum"] for x in rows[tail_slice])),
            "weighted_total_norm_sq": denom, "ranks": stats,
            "random": random_kappa(averaged_gram, weights, dimension, ranks, rng,
                                   settings["random_gradient_replicates"]),
        }
    report["common_trace_coverage_at_primary_rank"] = float(eigenvalue[:rank].sum() / eigenvalue.sum())
    save(out / "kappa.json", report)
    np.savez_compressed(
        out / "gradient_gram.npz", gram=gram, eigenvalue=eigenvalue, fitted_nll=losses,
        split=np.asarray([x["split"] for x in rows]), stratum=np.asarray([x["stratum"] for x in rows]),
        fact=np.asarray([x["fact"] for x in rows]), group=np.asarray([x["group"] for x in rows]),
        order=np.asarray([x["order"] for x in rows]),
    )
    announce("kappa_complete", rank=rank, fit=report["tail"]["fit"]["ranks"][str(rank)],
             eval=report["tail"]["eval"]["ranks"][str(rank)])
    direction, common_part = exact_update_directions(
        bank, n_common, n_fit, means_operator(rows[n_common:n_common + n_fit], strata),
        gram[:n_common, n_common:n_common + n_fit], eigenvalue, vectors, rank, settings["gram_chunk"],
    )
    return report, direction, common_part


def measure_steps(model, layer, common, tail, report, gradients, common_part, size, pad, steps, out, seed):
    common_baseline = native_losses(model, common, size, pad)
    tail_by_relation = {r: [row for row in tail if row["stratum"] == r] for r in report["strata"]}
    tail_baseline = {r: native_losses(model, rows, size, pad) for r, rows in tail_by_relation.items()}
    param_norm = sum(float(p.weight.float().square().sum()) for p in model.projections(layer)) ** 0.5
    arrays = {
        "common_baseline": common_baseline,
        "common_group": np.asarray([row["group"] for row in common]),
    }
    results = {}
    rng = np.random.default_rng(seed)
    for dose in steps:
        public_effect, tail_effect = defaultdict(list), defaultdict(list)
        per_relation = {}
        for i, relation in enumerate(report["strata"]):
            fit = gradients[i]
            projected = fit - common_part[i]
            fitted_norm, projected_norm = float(fit.norm()), float(projected.norm())
            eta = dose * param_norm / fitted_norm
            test_rows = tail_by_relation[relation]
            for condition, direction in (
                ("raw", fit), ("projected", projected), ("norm_matched_raw", fit * (projected_norm / fitted_norm))
            ):
                with model.displacement(layer, direction * -eta):
                    public_diff = native_losses(model, common, size, pad) - common_baseline
                    tail_diff = native_losses(model, test_rows, size, pad) - tail_baseline[relation]
                public_effect[condition].append(public_diff)
                tail_effect[condition].append(tail_diff)
                prefix = f"{dose:.0e}_{i}_{condition}"
                arrays[f"{prefix}_common"] = public_diff
                arrays[f"{prefix}_tail"] = tail_diff
            arrays[f"tail_group_{i}"] = np.asarray([row["group"] for row in test_rows])
            per_relation[relation] = {
                "eta": eta, "raw_displacement_norm": eta * fitted_norm,
                "projected_displacement_norm": eta * projected_norm,
                "first_order_raw_fit_nll_delta": -eta * fitted_norm**2,
                "first_order_projected_fit_nll_delta": -eta * projected_norm**2,
            }
        weights = np.asarray(report["weights"])
        def summarize(public, tails):
            merged_public = weights @ np.stack(public)
            public_stats = paired_interval(common, merged_public, rng, 1200)
            tail_samples = []
            tail_means = []
            for i, r in enumerate(report["strata"]):
                groups = defaultdict(list)
                for row, value in zip(tail_by_relation[r], tails[i], strict=True):
                    groups[row["group"]].append(value)
                means = np.asarray([np.mean(values) for values in groups.values()])
                picks = rng.integers(0, len(means), (1200, len(means)))
                tail_samples.append(means[picks].mean(axis=1))
                tail_means.append(means.mean())
            tail_stats = {
                "mean": float(weights @ tail_means),
                "ci95": np.quantile(weights @ np.stack(tail_samples), [0.025, 0.975]).tolist(),
                "pairs": len({x["group"] for x in tail}),
            }
            return {"common_delta_nll": public_stats, "tail_delta_nll": tail_stats}

        comparisons = {cond: summarize(public_effect[cond], tail_effect[cond]) for cond in public_effect}
        for cond in ("raw", "norm_matched_raw"):
            comparisons[f"projected_minus_{cond}"] = summarize(
                [x - y for x, y in zip(public_effect["projected"], public_effect[cond], strict=True)],
                [x - y for x, y in zip(tail_effect["projected"], tail_effect[cond], strict=True)],
            )
        results[str(dose)] = {"comparisons": comparisons, "stratum": per_relation}
        announce("step_complete", dose=dose, comparisons=comparisons)
    restored = float(np.max(np.abs(native_losses(model, common, size, pad) - common_baseline)))
    if restored > 1e-5:
        raise ArithmeticError(f"Restored checkpoint outputs differ by {restored}")
    save(out / "one_step.json", {
        "relative_steps": results, "restored_max_delta_nll": restored,
        "common_baseline_nll": float(common_baseline.mean()),
        "tail_baseline_nll": {k: float(v.mean()) for k, v in tail_baseline.items()},
    })
    np.savez_compressed(out / "step_per_query.npz", **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    spec = config["checkpoints"][args.model]
    settings = config["analysis"]
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.time()
    panel_manifest = json.loads((args.panel / "manifest.json").read_text())
    panel_bytes = (args.panel / "panel.jsonl").read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest() != panel_manifest["panel_sha256"]:
        raise ValueError("Panel fingerprint differs")
    rows = [json.loads(line) for line in panel_bytes.splitlines()]
    roles = {name: [x for x in rows if x["split"] == name] for name in ("common_fit", "common_eval", "tail_fit", "tail_eval")}
    role_docs = {role: {x[side]["page_id"] for x in data for side in ("target", "competitor")}
                 for role, data in roles.items()}
    if sum(map(len, role_docs.values())) != len(set().union(*role_docs.values())):
        raise ValueError("Wikipedia pages leaked across roles")
    model = FrozenLM(config, spec)
    pad, size = 151643, settings["batch_size"]
    announce("model_loaded", model=args.model, asset=spec["asset"], pid=os.getpid(), device=torch.cuda.get_device_name())
    if (common_from := spec.get("common_from")) is not None:
        selection = json.loads((args.out.parent / common_from / "common_selection.json").read_text())
        selection["common_facts_inherited_from"] = common_from
    else:
        selection = choose_common(
            model, roles["common_fit"] + roles["common_eval"], size, pad,
            config["panel"]["common_selected_pairs"] * 2,
        )
    save(args.out / "common_selection.json", selection)
    for role in ("common_fit", "common_eval"):
        facts = set(selection["facts"][role])
        roles[role] = [x for x in roles[role] if x["fact"] in facts]
        if len(facts) < settings["primary_rank"] * 2:
            raise ValueError(f"Insufficient stable high-popularity {role} facts: {len(facts)}")
    announce("panel_ready", sizes={k: len(v) for k, v in roles.items()}, stable_counts=selection["selected_per_cell"])
    for layer in spec["layers"]:
        out = args.out / f"L{layer}"
        out.mkdir()
        checks = qualify(model, layer, roles["tail_eval"][:2], pad)
        save(out / "qualification.json", checks)
        announce("layer_qualified", layer=layer, checks=checks)
        if not checks["pass"]:
            raise ArithmeticError(f"Native replay or gradient qualification failed at L{layer}")
        measure_a(model, layer, roles["common_fit"], roles["tail_eval"], size, pad, settings, config["seed"], out)
        names = ("common_fit", "tail_fit", "tail_eval")
        report, gradients, common_part = measure_kappa(
            model, layer, [x for name in names for x in roles[name]], [len(roles[name]) for name in names],
            settings, config["seed"], out, panel_manifest["weight_counts"], pad,
        )
        measure_steps(model, layer, roles["common_eval"], roles["tail_eval"], report, gradients,
                      common_part, size, pad, settings["relative_steps"], out, config["seed"])
        del gradients, common_part
        torch.cuda.empty_cache()
    save(args.out / "receipt.json", {
        "status": "COMPLETED", "asset": spec["asset"], "model": args.model, "spec": spec,
        "layers": spec["layers"], "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "dtype": str(model.weight.dtype), "wall_seconds": time.time() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(), "panel_sha256": panel_manifest["panel_sha256"],
        "common_selection_sha256": hashlib.sha256((args.out / "common_selection.json").read_bytes()).hexdigest(),
        "pid": os.getpid(),
    })
    announce("complete", model=args.model, seconds=time.time() - start)


if __name__ == "__main__":
    main()
