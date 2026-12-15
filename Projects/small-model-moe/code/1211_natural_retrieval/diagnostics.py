"""Frozen-checkpoint mechanism diagnostics for 32-position retrieval."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

sys.path.append(str(Path(__file__).resolve().parent.parent / "1210_common_tail_attention_overlap"))
from overlap_metrics import (common_eigen, describe, gaussian_bases, kappa_stats,
                             paired_interval, random_kappa, svd_bases)

RANKS = (2, 4, 8, 16, 32)
PRIMARY_RANK = 8
GROUPS = [(1 + task, job) for job in range(12) for task in range(2)]
ZIPF = 1 / np.arange(1, 13, dtype=np.float64)
ZIPF /= ZIPF.sum()
GROUP_WEIGHTS = np.repeat(ZIPF / 2, 2)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def mean(x):
    return float(x.mean())


def concatenate(rows):
    return {k: torch.cat([row[k] for row in rows]) for k in rows[0]}


def sample_panel(gen, public, per_tail):
    common = concatenate([gen.group_batch(public // 4, 0, surname=s) for s in range(4)])
    tails = [gen.group_batch(per_tail, kind, job=job) for kind, job in GROUPS]
    return common, tails


@torch.no_grad()
def project(model, batch):
    q = model.q(batch["q"])
    k = model.k(batch["x"])
    return q, k, torch.einsum("bd,bjd->bj", q, k) / math.sqrt(q.shape[-1])


@torch.no_grad()
def risks(model, logits, batch):
    z = batch["z"]
    a = logits.softmax(-1)
    y = batch["y"][:, None]
    hit = a.gather(1, y).squeeze(-1)
    value = model.v.weight.double()
    dim = value.shape[0]
    identity = torch.eye(dim, device=value.device, dtype=value.dtype)
    expected = (
        (hit.double()[:, None, None] * value - identity).square().sum((1, 2))
        + a.double().scatter(1, y, 0).square().sum(1) * value.square().sum()
    ) / (2 * dim)
    output = model.v(torch.einsum("bj,bjv->bv", a, z))
    correct = z[torch.arange(len(z), device=z.device), batch["y"]]
    return {
        "expected": expected,
        "sample": (output - correct).square().mean(1) / 2,
        "weight": hit,
        "top1": (logits.argmax(1) == batch["y"]).float(),
        "bit_accuracy": ((output > 0) == (correct > 0)).float().mean(1),
        "code_accuracy": ((output > 0) == (correct > 0)).all(1).float(),
    }


def interval(x, rng, weights=None):
    x = np.asarray(x)
    if weights is None:
        return paired_interval([{"group": i} for i in range(len(x))], x, rng, 1200)
    picks = rng.integers(0, x.shape[1], (len(weights), 1200, x.shape[1]))
    draws = np.take_along_axis(x[:, None, :], picks, axis=2).mean(2)
    return {"mean": float(weights @ x.mean(1)),
            "ci95": np.quantile(weights @ draws, [.025, .975]).tolist(),
            "pairs": int(x.size)}


def describe_panel(v, task, job):
    result = {}
    for kind in (1, 2):
        ids = task == kind
        block = describe(v[ids])
        if np.ndim(v) == 1:
            # Query is the resampling unit.
            block["weighted_mean"] = float(sum(ZIPF[j] * v[ids & (job == j)].mean() for j in range(12)))
        result[str(kind)] = block
    return result


def score_gap(logits, targets):
    hit = logits.gather(1, targets)
    return (logits - hit).scatter(1, targets, -torch.inf).logsumexp(1)


def residual_scores(q, k, qb, kb):
    qr = q - (q @ qb) @ qb.T
    kr = k - (k @ kb) @ kb.T
    return torch.einsum("bd,bjd->bj", qr, kr) / math.sqrt(q.shape[-1])


def two_mask(logits, y, competitor):
    masked = logits.new_full(logits.shape, -torch.inf)
    return masked.scatter(1, y, logits.gather(1, y)).scatter(1, competitor, logits.gather(1, competitor))


@torch.no_grad()
def measure_a(model, fit, tails, cache, split, output, seed):
    q_fit, k_fit, _ = project(model, fit)
    k_fit = k_fit[torch.arange(len(k_fit), device=k_fit.device), fit["y"]]
    q_fit, k_fit = q_fit.double(), k_fit.double()
    qbase, kbase = [svd_bases(t[:, None, :])[0] for t in (q_fit, k_fit)]
    numerical_ranks = []
    for matrix in (q_fit, k_fit):
        sv = torch.linalg.svdvals(matrix)
        numerical_ranks.append(int((sv > sv[0] * 1e-6).sum()))
    batch = concatenate(tails)
    q, k, scores = project(model, batch)
    qbase, kbase = qbase.to(q), kbase.to(k)
    targets = batch["y"][:, None]
    task = batch["kind"].cpu().numpy()
    job = batch["job"].cpu().numpy()
    doc_ids = np.asarray(cache.record_ids[split])
    surname_by_record = np.full(len(cache.records), -1)
    surname_by_record[doc_ids.ravel()] = np.repeat(np.arange(4), doc_ids.shape[1] * doc_ids.shape[2])
    surname_match = surname_by_record[batch["rid"].cpu().numpy()] == batch["surname"].cpu().numpy()[:, None]
    surname_match[np.arange(len(task)), batch["y"].cpu().numpy()] = False
    if not surname_match.any(axis=1).all():
        raise ValueError("Tail query lacks a wrong record with the reference surname")
    competitor = torch.as_tensor(surname_match.argmax(axis=1), device=q.device)[:, None]

    baseline = risks(model, scores, batch)
    base_twop = risks(model, two_mask(scores, targets, competitor), batch)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    arr = {"kind": task, "job": job, "y": targets.cpu().numpy().ravel(),
           "two_competitor": competitor.cpu().numpy().ravel(),
           "baseline_risk": baseline["expected"].cpu().numpy(),
           "baseline_weight": baseline["weight"].cpu().numpy()}
    by_rank = {}
    for rank in RANKS:
        actual_q, actual_k = min(rank, numerical_ranks[0]), min(rank, numerical_ranks[1])
        residual = residual_scores(q, k, qbase[:, :actual_q], kbase[:, :actual_k])
        public_scores = scores - residual
        values = public_scores - public_scores.gather(1, targets)
        eff = score_gap(scores, targets) - score_gap(residual, targets)
        two = values.gather(1, competitor).squeeze(1)
        expected_two = (
            score_gap(two_mask(scores, targets, competitor), targets)
            - score_gap(two_mask(residual, targets, competitor), targets)
        )
        if not torch.allclose(two, expected_two, atol=2e-5, rtol=2e-5):
            raise ArithmeticError("Two-position A does not match the LSE reduction")
        is_wrong = torch.ones_like(values, dtype=torch.bool).scatter(1, targets, False)
        arr[f"a_j_r{rank}"] = values.masked_fill(~is_wrong, torch.nan).cpu().numpy()
        arr[f"a_eff_r{rank}"] = eff.cpu().numpy()
        arr[f"a_twop_r{rank}"] = two.cpu().numpy()
        by_rank[str(rank)] = {
            "actual_rank_q": actual_q, "actual_rank_k": actual_k,
            "effective_gap": describe_panel(arr[f"a_eff_r{rank}"], task, job),
            "per_competing_position": describe_panel(values[is_wrong].reshape(len(batch["y"]), -1).cpu().numpy(), task, job),
            "two_position_gap": describe_panel(arr[f"a_twop_r{rank}"], task, job),
        }
        if rank != PRIMARY_RANK:
            continue
        remove = risks(model, residual, batch)
        remove_twop = risks(model, two_mask(residual, targets, competitor), batch)
        random_results = []
        for _ in range(3):
            shapes = [(1, q.shape[-1], r) for r in (actual_q, actual_k)]
            rb = [gaussian_bases(shape, shape[-1], generator)[0].to(q) for shape in shapes]
            random_results.append(risks(model, residual_scores(q, k, *rb), batch))
        effects = {}
        for kname in ("expected", "sample", "weight", "top1"):
            random = torch.stack([r[kname] for r in random_results]).mean(0)
            for prefix, delta in (
                ("remove_common", remove[kname] - baseline[kname]),
                ("remove_random", random - baseline[kname]),
                ("common_minus_random", remove[kname] - random),
                ("two_position_remove_common", remove_twop[kname] - base_twop[kname]),
            ):
                key = f"{prefix}_{kname}"
                arr[key] = delta.cpu().numpy()
                effects[key] = {}
                for kind in (1, 2):
                    cond = arr[key][task == kind]
                    grouped = np.stack([arr[key][(task == kind) & (job == j)] for j in range(12)])
                    effects[key][str(kind)] = {
                        "balanced": interval(cond, rng),
                        "natural": interval(grouped, rng, ZIPF),
                    }
        by_rank[str(rank)]["effects"] = effects
    np.savez_compressed(output / "a_per_query.npz", **arr)
    report = {
        "primary_rank": PRIMARY_RANK, "numerical_ranks_qk": numerical_ranks,
        "fit_queries": len(fit["y"]), "heldout_queries": len(task),
        "two_position_competitor": "lowest index of a wrong candidate sharing the reference surname",
        "baseline": {key: {str(t): mean(val[batch["kind"] == t]) for t in (1, 2)}
                     for key, val in baseline.items()}, "ranks": by_rank,
    }
    save_json(output / "a.json", report)
    return report


@torch.no_grad()
def gradient_parts(model, batch, cotangent=None):
    """Return factors of exact per-example gradients of sampled code loss."""
    q, k, scores = project(model, batch)
    a = scores.softmax(1)
    zin = batch["z"]
    pooled = torch.einsum("bj,bjv->bv", a, zin)
    output = model.v(pooled)
    if cotangent is None:
        target = zin[torch.arange(len(zin), device=zin.device), batch["y"]]
        cotangent = (output - target) / zin.shape[-1]
    da = torch.einsum("bjv,bv->bj", zin, cotangent @ model.v.weight)
    ds = a * (da - (da * a).sum(1, keepdim=True)) / math.sqrt(q.shape[-1])
    dq = torch.einsum("bj,bjd->bd", ds, k)
    dx = torch.einsum("bj,bjd->bd", ds, batch["x"])
    return [(dq, batch["q"]), (q, dx), (cotangent, pooled)]


def gradient(model, batch, rows=False, cotangent=None):
    parts = gradient_parts(model, batch, cotangent)
    if rows:
        return torch.cat([(a[:, :, None] * b[:, None, :]).flatten(1) for a, b in parts], 1)
    return torch.cat([(a.T @ b).flatten() for a, b in parts]) / len(batch["y"])


def gradient_means(model, groups):
    return torch.stack([gradient(model, group) for group in groups])


def numerical_gradient_audit(model, batch):
    q, k, wv = model.q.weight, model.k.weight, model.v.weight
    x = {n: batch[n][:4] for n in batch}
    qx, kx = model.q(x["q"]), model.k(x["x"])
    scores = torch.einsum("bd,bjd->bj", qx, kx) / math.sqrt(qx.shape[-1])
    target = x["z"][torch.arange(len(qx), device=qx.device), x["y"]]
    output = model.v(torch.einsum("bj,bjv->bv", scores.softmax(1), x["z"]))
    objective = (output - target).square().mean() / 2
    expected = torch.cat([w.flatten() for w in torch.autograd.grad(objective, (q, k, wv))])
    measured = gradient(model, x)
    torch.testing.assert_close(measured, expected, atol=3e-6, rtol=5e-4)
    return float((expected - measured).abs().max())


def common_gradient_bank(model, fit, cotangent=None):
    return torch.cat([
        gradient(model, {k: v[sl] for k, v in fit.items()}, rows=True,
                 cotangent=None if cotangent is None else cotangent[sl])
        for i in range(0, len(fit["y"]), 32) for sl in [slice(i, i + 32)]
    ])


def weighted_mean(rows):
    return torch.as_tensor(GROUP_WEIGHTS, device=rows.device, dtype=rows.dtype) @ rows


def measure_kappa(model, fit, tail_groups, output, seed):
    long_means = gradient_means(model, tail_groups)
    common = common_gradient_bank(model, fit)
    common_rms = float(common.square().sum(1).mean().sqrt())
    tail_rms = float(long_means.square().sum(1).mean().sqrt())
    bank_kind = "public_code_loss"
    method_reports = {}

    def gram_analysis(bank):
        c = bank.double()
        long = long_means.double()
        matrix = c @ c.T
        e, u = common_eigen(matrix.double().cpu().numpy(), len(c))
        if not len(e):
            return {"status": "no_positive_eigenspace"}, None, None
        cross = (c @ long.T).double().cpu().numpy()
        tail = (long @ long.T).double().cpu().numpy()
        ranks = [r for r in RANKS if r <= len(e)]
        stats, mean_gram, denom = kappa_stats(tail, cross, np.eye(len(long)), e, u, GROUP_WEIGHTS, ranks)
        random = random_kappa(mean_gram, GROUP_WEIGHTS, c.shape[1], ranks, np.random.default_rng(seed), 256)
        for r in ranks:
            stats[str(r)]["public_energy_coverage"] = float(e[:r].sum() / e.sum())
            stats[str(r)]["random"] = random[str(r)]
        report = {"numerical_rank": len(e), "ambient_parameters": c.shape[1],
                  "tail_weighted_energy": denom, "ranks": stats,
                  "unavailable_ranks": [r for r in RANKS if r not in ranks]}
        usable = min(PRIMARY_RANK, len(e))
        scaled = torch.tensor(u[:, :usable] / np.sqrt(e[:usable])[None], device=c.device, dtype=c.dtype)
        basis = torch.linalg.qr(c.T @ scaled, mode="reduced").Q.to(bank.dtype)
        gram = {"common_gram": matrix.cpu().numpy(), "cross": cross, "tail_gram": tail,
                "eigenvalues": e, "basis": basis.cpu().numpy()}
        return report, basis, gram

    report, basis, gram = gram_analysis(common)
    method_reports[bank_kind] = report
    if gram:
        np.savez_compressed(output / "gradient_gram_public_loss.npz", **gram)
    if common_rms < 1e-4 * tail_rms or report.get("numerical_rank", 0) < PRIMARY_RANK:
        bank_kind = "public_output_jacobian_rademacher_sketch"
        rng = np.random.default_rng(seed + 1)
        n_dv = fit["z"].shape[-1]
        direction = rng.choice((-1., 1.), size=(len(common), n_dv)) / math.sqrt(n_dv)
        common = common_gradient_bank(model, fit, torch.as_tensor(direction, device=common.device, dtype=common.dtype))
        report, basis, gram = gram_analysis(common)
        method_reports[bank_kind] = report
        if gram:
            np.savez_compressed(output / "gradient_gram_public_jacobian.npz", **gram)
    iref = weighted_mean(long_means)
    ref_kappa = None if basis is None else float((basis.T @ iref).square().sum() / iref.square().sum())
    report = {"projection_method": bank_kind, "common_gradient_rms": common_rms,
              "stratum_gradient_rms": tail_rms, "reference_direction_kappa": ref_kappa,
              "strata": GROUPS, "weights": GROUP_WEIGHTS.tolist(), "primary_rank": PRIMARY_RANK,
              "fit_queries": len(common), "tail_queries_per_stratum": len(tail_groups[0]["y"]),
              "methods": method_reports,
              "projector_actual_rank": None if basis is None else basis.shape[1],
              }
    save_json(output / "kappa.json", report)
    np.savez_compressed(output / "tail_gradients.npz", strata=GROUPS, gradients=long_means.cpu().numpy(),
                        reference=iref.cpu().numpy())
    return basis, iref, long_means


def parameters(model):
    return [model.q.weight, model.k.weight, model.v.weight]


@torch.no_grad()
def replace_parameters(model, target):
    # Copy into the existing tensors to preserve the frozen checkpoint object.
    start = 0
    for param in parameters(model):
        end = start + param.numel()
        param.copy_(target[start:end].view_as(param))
        start = end
    if start != len(target):
        raise ValueError("QKV displacement dimension mismatch")


def evaluate(model, public, tails):
    def loss(batch):
        return risks(model, project(model, batch)[2], batch)["expected"].cpu().numpy()
    return {"public": loss(public), "tail": np.stack([loss(part) for part in tails])}


def summarize_deltas(before, after, rng):
    public = after["public"] - before["public"]
    tail = after["tail"] - before["tail"]
    return {
        "public_delta": interval(public, rng),
        "tail_delta_balanced": interval(tail.ravel(), rng),
        "tail_delta_natural": interval(tail, rng, GROUP_WEIGHTS),
        "tail_by_stratum": tail.mean(1).tolist(),
    }, {"public": public, "tail": tail}


@torch.no_grad()
def measure_steps(model, basis, reference, public, tails, recovery_gen, output, seed):
    rng = np.random.default_rng(seed)
    theta = parameters_to_vector(parameters(model)).clone()
    baseline = evaluate(model, public, tails)
    arrays = {f"baseline_{key}": val for key, val in baseline.items()}
    if not float(reference.norm()) > 0:
        save_json(output / "steps.json", {"status": "zero_reference_gradient"})
        return
    results = {}
    update_names = ("raw", "projected", "norm_matched_raw")
    for dose in (1e-4, 1e-3):
        eta = dose * float(theta.norm() / reference.norm())
        directions = {"raw": reference}
        if basis is not None:
            projected = reference - basis @ (basis.T @ reference)
            directions["projected"] = projected
            directions["norm_matched_raw"] = reference * (projected.norm() / reference.norm())
        block = {}
        measured = {}
        for name, g in directions.items():
            delta = -eta * g
            replace_parameters(model, theta + delta)
            actual = parameters_to_vector(parameters(model)) - theta
            observed = evaluate(model, public, tails)
            measured[name] = observed
            effects, raw = summarize_deltas(baseline, observed, rng)
            block[name] = {
                "nominal_lr": eta, "actual_dtheta_norm": float(actual.norm()),
                "first_order_delta": float(reference @ actual),
                "eta_eff": float(-(reference @ actual) / reference.square().sum()),
                **effects,
            }
            arrays.update({f"{dose:g}_{name}_{key}": val for key, val in raw.items()})
        for cmp in update_names[::2]:
            if cmp in measured and "projected" in measured:
                difference, raw = summarize_deltas(measured[cmp], measured["projected"], rng)
                block[f"projected_minus_{cmp}"] = difference
                arrays.update({f"{dose:g}_projected_minus_{cmp}_{k}": v for k, v in raw.items()})
        if "projected" in block:
            block["projected_to_raw_first_order"] = (
                block["projected"]["first_order_delta"] / block["raw"]["first_order_delta"]
            )

        common_batches = [recovery_gen.batch(256, tail_fraction=0.0) for _ in range(16)]
        recovery = {}
        for mode, start in (("public_only", theta), ("tail_then_public", theta - eta * reference)):
            replace_parameters(model, start)
            vals = {0: evaluate(model, public, tails)}
            for i, public_batch in enumerate(common_batches, start=1):
                g = gradient(model, public_batch)
                replace_parameters(model, parameters_to_vector(parameters(model)) - eta * g)
                if i in (1, 4, 16):
                    vals[i] = evaluate(model, public, tails)
            recovery[mode] = vals
        ret = {}
        for i in (0, 1, 4, 16):
            original = recovery["public_only"][i]
            combined = recovery["tail_then_public"][i]
            common_gain, c_arr = summarize_deltas(baseline, original, rng)
            combined_gain, mix_arr = summarize_deltas(baseline, combined, rng)
            marginal, marginal_arr = summarize_deltas(original, combined, rng)
            direct_gain = -block["raw"]["tail_delta_natural"]["mean"]
            frac = -marginal["tail_delta_natural"]["mean"] / direct_gain if direct_gain > 0 else None
            ret[str(i)] = {
                "public_only": common_gain, "tail_then_public": combined_gain,
                "marginal_tail_progress": marginal, "tail_progress_retained_fraction": frac,
                "public_restored_to_initial_risk": combined_gain["public_delta"]["mean"] <= 0,
                "public_recovered_from_tail_step": combined_gain["public_delta"]["mean"] <= block["raw"]["public_delta"]["mean"],
            }
            for mode_name, payload in (("only", c_arr), ("combined", mix_arr), ("marginal", marginal_arr)):
                arrays.update({f"{dose:g}_recovery_{i}_{mode_name}_{k}": v for k, v in payload.items()})
        results[str(dose)] = {"interventions": block, "public_recovery": ret}
    replace_parameters(model, theta)
    if not torch.equal(parameters_to_vector(parameters(model)), theta):
        raise ArithmeticError("Intervention did not restore QKV parameters")
    np.savez_compressed(output / "step_per_query.npz", **arrays)
    report = {"status": "executed", "steps": results, "public_queries": len(public["y"]),
              "tail_queries_per_stratum": len(tails[0]["y"]), "public_recovery_batch": 256,
              "reference_grad_norm": float(reference.norm()), "parameter_norm": float(theta.norm()),
              "baseline_public_expected_risk": mean(baseline["public"]),
              "baseline_tail_expected_risk": float(GROUP_WEIGHTS @ baseline["tail"].mean(1))}
    save_json(output / "steps.json", report)


def aggregate(parts, mask=None, denominator=None):
    if mask is None:
        n = len(parts[0][0])
        selected = parts
    else:
        selected = [(a[mask], b[mask]) for a, b in parts]
        n = len(selected[0][0])
    scale = max(1, n) if denominator is None else denominator
    return torch.cat([(a.T @ b).flatten() for a, b in selected]) / scale


def snr_summary(x, u):
    xd = x.double()
    mg = xd.mean(0)
    projection = xd @ u.double()
    mean_energy = float(mg.square().sum())
    scatter = float((xd - mg).square().sum(1).mean())
    return {
        "n_replicates": len(x), "signal_norm_sq": mean_energy,
        "noise_trace": scatter, "snr_squared": mean_energy / scatter if scatter > 0 else None,
        "along_tail_mean": mean(projection), "along_tail_variance": float(projection.var(unbiased=False)),
        "along_tail_squared_snr": mean(projection)**2 / float(projection.var(unbiased=False))
        if float(projection.var(unbiased=False)) else None,
    }, mg.cpu().numpy(), projection.cpu().numpy(), xd.norm(dim=1).cpu().numpy()


@torch.no_grad()
def measure_snr(model, gen, reference, output, fractions, sizes):
    if not float(reference.norm()) > 0:
        save_json(output / "snr.json", {"status": "zero_reference_gradient"})
        return
    arr, results = {}, {}
    u = reference / reference.norm()
    dim = len(u)
    for fraction in fractions:
        for B in sizes:
            num = 48 if B == 256 else 32
            key, stats = f"tail_{fraction:g}_B{B}", {}
            variants = ("public_only", "tail_only", "mixed_shared", "mixed_public_global",
                        "mixed_tail_global", "mixed_tail_local", "mixed_public_local")
            gradients = {k: torch.empty((num, dim), dtype=u.dtype, device=u.device) for k in variants}
            n_tail = np.empty(num, dtype=int)
            for i in range(num):
                for name, ratio in (("public_only", 0.0), ("tail_only", 1.0)):
                    gradients[name][i] = gradient(model, gen.batch(B, tail_fraction=ratio))
                b = gen.batch(B, tail_fraction=fraction)
                parts = gradient_parts(model, b)
                public_mask = b["kind"] == 0
                n_tail[i] = int((~public_mask).sum())
                for name, mask, denominator in (
                    ("mixed_shared", None, B), ("mixed_public_global", public_mask, B),
                    ("mixed_tail_global", ~public_mask, B), ("mixed_tail_local", ~public_mask, None),
                    ("mixed_public_local", public_mask, None),
                ):
                    gradients[name][i] = aggregate(parts, mask, denominator)
            arr[f"{key}_n_tail"] = n_tail
            for variant, g in gradients.items():
                report, mu, projection, norm = snr_summary(g, u)
                stats[variant] = report
                arr[f"{key}_{variant}_mean_grad"] = mu
                arr[f"{key}_{variant}_along_tail"] = projection
                arr[f"{key}_{variant}_per_batch_norm"] = norm
            results[key] = {"batch_size": B, "target_tail_fraction": fraction,
                            "mean_batch_tail_count": mean(n_tail), "tail_empty_fraction": mean(n_tail == 0),
                            "common_empty_fraction": mean(n_tail == B), "estimates": stats}
    arr["reference_direction"] = u.cpu().numpy()
    np.savez_compressed(output / "snr_per_batch.npz", **arr)
    save_json(output / "snr.json", {
        "status": "executed", "reference_norm": float(reference.norm()),
        "noise_denominator": "mean squared Euclidean deviation across independent batches",
        "coordinates": "retrieval QKV at frozen shared checkpoint",
        "mixed_local_empty_batch": "zero vector when the branch receives no samples",
        "scans": results,
    })


@torch.no_grad()
def measure_semantics(model, cache, output, split):
    ids = np.asarray(cache.record_ids[split])
    # At each source sentence, vary exactly one semantic field, holding the
    # slot in the paraphrase table, and the other field, fixed.
    contrasts = []
    for (s, j, t), original in np.ndenumerate(ids):
        for s_alt in range(ids.shape[0]):
            if s_alt == s:
                continue
            for j_alt in range(ids.shape[1]):
                if j_alt != j:
                    contrasts.append((original, ids[s_alt, j, t], ids[s, j_alt, t]))
    indexes = torch.as_tensor(np.asarray(contrasts), device=cache.records.device)
    rows = cache.records[indexes].float()
    data = {"input": rows, "projected_key": model.k(rows)}
    report = {}
    arr = {"record_triplets": indexes.cpu().numpy()}
    for name, vec in data.items():
        dc = vec[:, 1] - vec[:, 0]
        dr = vec[:, 2] - vec[:, 0]
        norm_c = dc.norm(dim=1)
        norm_r = dr.norm(dim=1)
        valid = (norm_c > 0) & (norm_r > 0)
        cosine = (dc[valid] * dr[valid]).sum(1) / (norm_c[valid] * norm_r[valid])
        arr[f"{name}_valid"] = valid.cpu().numpy()
        arr[f"{name}_cosine"] = cosine.cpu().numpy()
        report[name] = {
            "valid_triplets": int(valid.sum()), "cosine": describe(cosine.cpu().numpy()),
            "abs_cosine_mean": mean(cosine.abs()), "squared_cosine_mean": mean(cosine.square()),
            "mean_norm_surname": mean(norm_c), "mean_norm_job": mean(norm_r),
        }
    np.savez_compressed(output / "semantic_pairs.npz", **arr)
    save_json(output / "semantic_pairs.json", {"split": split, **report})


@torch.no_grad()
def public_template_swap(model, cache, generator, output, checkpoint):
    batch = concatenate([generator.group_batch(256, 0, surname=s, materialize=False) for s in range(4)])
    q_table, k_table = model.project(cache.queries, cache.records)
    maps = {}
    for field, lookup, width in (("rid", cache.record_ids, len(cache.records)),
                                 ("qid", cache.query_ids, len(cache.queries))):
        ids = np.arange(width)
        ids[lookup["train"].ravel()] = lookup["dev"].ravel()
        maps[field] = torch.as_tensor(ids, device=q_table.device)
    results = []
    for qdev in (False, True):
        for kdev in (False, True):
            rids = maps["rid"][batch["rid"]] if kdev else batch["rid"]
            qids = maps["qid"][batch["qid"]] if qdev else batch["qid"]
            scores = torch.einsum("bd,bjd->bj", q_table[qids], k_table[rids]) / math.sqrt(q_table.shape[-1])
            metric = risks(model, scores, batch)
            results.append({
                "query_template": "dev" if qdev else "train",
                "record_template": "dev" if kdev else "train",
                "matched_queries": len(scores), "risk": mean(metric["expected"]),
                "top1": mean(metric["top1"]),
            })
    save_json(output, {
        "checkpoint": str(checkpoint), "same_structured_queries_codes_and_permutation": True,
        "only_id_lookup_templates_replaced": True, "conditions": results,
    })


def run(args):
    from data import FeatureCache, Generator
    from train import Retrieval
    torch.set_float32_matmul_precision("highest")
    cache = FeatureCache(args.data, representation=args.representation, device=args.device)
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if args.branch is not None:
        payload = payload["branches"][args.branch]
    model = Retrieval(payload["width"], dk=payload["dk"], dv=payload["dv"]).to(args.device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    make = lambda split, offset: Generator(cache, split=split, seed=args.seed + offset)
    if args.template_swap_only:
        public_template_swap(
            model, cache, Generator(cache, split="train", seed=87116621),
            args.out / f"paired_public_template_shift_{args.representation}.json", args.checkpoint,
        )
        return
    fit_gen = make("train", 0)
    fit_a = concatenate([fit_gen.group_batch(128, 0, surname=s) for s in range(4)])
    _, a_tail = sample_panel(make(args.split, 1), 256, 64)
    audit_err = numerical_gradient_audit(model, a_tail[0])
    save_json(args.out / "diagnostic_manifest.json", {
        "checkpoint": str(args.checkpoint), "checkpoint_status": args.checkpoint_status, "representation": args.representation,
        "data": str(args.data), "seed": args.seed, "holdout_split": args.split,
        "max_absolute_gradient_audit_error": audit_err, "sections": args.sections,
        "independent_seed_offsets": {"QK_public_fit": 0, "A_holdout": 1, "gradient_fit": 2,
                                     "step_reference": 3, "step_holdout": 4, "recovery_batches": 5,
                                     "SNR_batches": 6, "SNR_reference": 7},
    })
    if "a" in args.sections:
        measure_a(model, fit_a, a_tail, cache, args.split, args.out, args.seed)
        print("E04 A finished", flush=True)
    if "semantic" in args.sections:
        measure_semantics(model, cache, args.out, args.split)
        print("E04 semantic pairs finished", flush=True)
    if {"kappa", "steps"} & set(args.sections):
        common, long_rows = sample_panel(make("train", 2), 256, 48)
        basis, _, _ = measure_kappa(model, common, long_rows, args.out, args.seed + 2)
        print("E04 kappa finished", flush=True)
        if "steps" in args.sections:
            # Projection basis, reference update, and causal holdout use
            # disjoint sampled queries, with separately reproducible streams.
            ref_gen = make("train", 3)
            ref = weighted_mean(gradient_means(model, [ref_gen.group_batch(48, k, job=j) for k, j in GROUPS]))
            public, tails = sample_panel(make(args.split, 4), 256, 128)
            measure_steps(model, basis, ref, public, tails, make("train", 5), args.out, args.seed + 4)
            print("E04 steps and public recovery finished", flush=True)
    if "snr" in args.sections:
        ref_gen = make("train", 7)
        ref = weighted_mean(gradient_means(model, [ref_gen.group_batch(48, k, job=j) for k, j in GROUPS]))
        measure_snr(model, make("train", 6), ref, args.out, args.tail_fractions, args.batch_sizes)
        print("E04 SNR finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-status", default="accepted_common", choices=("accepted_common", "development_unqualified"))
    parser.add_argument("--branch", type=int)
    parser.add_argument("--representation", default="natural", choices=("natural", "orthogonal"))
    parser.add_argument("--split", default="dev", choices=("dev", "test", "paraphrase"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=87110301, type=int)
    parser.add_argument("--sections", nargs="+", default=["a", "semantic", "kappa", "steps", "snr"],
                        choices=("a", "semantic", "kappa", "steps", "snr"))
    parser.add_argument("--tail-fractions", nargs="+", type=float, default=[0.05])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[64, 256, 1024])
    parser.add_argument("--template-swap-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
