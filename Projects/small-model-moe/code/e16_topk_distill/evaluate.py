"""Evaluate full-vocabulary native NLL after replacing only the final MLP."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from replay import EXP, PREVIOUS, MODEL_MANIFEST, SEED, SEQ, digest, native_nll
from inputs import load_model, read_codes
from function import gpu, predict, reduced_rank, scopes
from molecule import csr_gpu
from composition import (CONFIGS, COEF_PENALTY, E, SHARED, coefficient_system, mix, option_table,
                         route_coefficients, route_panel, select)

BINS = EXP / "20261110_a5_gain_checks/data/EVAL_bin_weights.npy"
BINS_SHA = "3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99"


def tensor_panel(path):
    with np.load(path) as f:
        a = dict(f)
    a["hidden"], a["teacher"] = gpu(a["hidden"]), gpu(a["teacher"])
    a["residual"] = gpu(a["residual"]).view(torch.bfloat16)
    a["targets"] = gpu(a["targets"]).long()
    return a


@torch.no_grad()
def evaluate(model, residual, yy, targets):
    values = []
    for i in range(0, len(yy), 512):
        part = slice(i, i + 512)
        values.append(native_nll(model, residual[part], yy[part], targets[part]).cpu().numpy())
    out = np.concatenate(values)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite native NLL")
    return out


def train_bridge(train, test, route, alpha, k):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler(with_mean=False).fit(train)
    tx = scaler.transform(train).astype(np.float32).tocsr()
    vx = scaler.transform(test).astype(np.float32).tocsr()
    ox, ot, vx = csr_gpu(tx), csr_gpu(tx.T.tocsr()), csr_gpu(vx)
    n, width = tx.shape
    labels = torch.zeros((n, E), device="cuda").scatter_(1, route, 1.)
    support = labels.mean(0)
    scale = ((alpha.square().sum(0) / labels.sum(0).clamp_min(1)).sqrt()).clamp_min(.05)
    target = alpha / scale
    q = torch.full((width, 1), 1 / np.sqrt(width), device="cuda")
    for _ in range(14):
        q = ot @ (ox @ q) / n
        q /= q.norm().clamp_min(1.e-8)
    lip = float((ox @ q).square().sum() / n + 1)
    weight = torch.zeros((width, 2 * E), device="cuda")
    intercept = torch.cat((support.clamp(.001, .999).logit(), (alpha * labels).sum(0) /
                          labels.sum(0).clamp_min(1) / scale))
    fw, fb = weight, intercept
    ridge = 3.e-4
    for step in range(1, 241):
        logits, value = (ox @ fw + fb).split(E, dim=1)
        sgrad = logits.sigmoid() - labels
        vgrad = (value - target) * labels
        grad = torch.cat((sgrad, vgrad), dim=1)
        new_w = fw - (ot @ grad / n + ridge * fw) / (1.2 * lip)
        new_b = fb - grad.mean(0) / (1.2 * lip)
        momentum = (step - 1) / (step + 2)
        fw, fb = new_w + momentum * (new_w - weight), new_b + momentum * (new_b - intercept)
        weight, intercept = new_w, new_b
    train_scores = (ox @ weight + intercept)[:, :E]
    test_scores, test_coef = (vx @ weight + intercept).split(E, dim=1)
    # Fixed DEV-only offsets calibrate the marginal frequencies of the SAE head.
    bias = torch.zeros(E, device="cuda")
    for temperature in (.4, .15, .05):
        for _ in range(45):
            soft_load = ((train_scores + bias) / temperature).sigmoid().mean(0)
            bias += (support - soft_load) * (2 * temperature)
    learned_load = ((train_scores + bias).topk(k, dim=1).indices.flatten().bincount(minlength=E)
                    / (len(train_scores) * k / E))
    hit = (test_scores + bias).topk(k, dim=1).indices
    low = torch.stack([torch.quantile(alpha[labels[:, j].bool(), j], .005) for j in range(E)])
    high = torch.stack([torch.quantile(alpha[labels[:, j].bool(), j], .995) for j in range(E)])
    clip = (test_coef * scale).clamp(min=low, max=high)
    pred = torch.zeros_like(clip).scatter_(1, hit, clip.gather(1, hit))
    assert torch.isfinite(pred).all()
    return hit, pred, dict(weight=weight.cpu(), bias=(intercept[:E] + bias).cpu(),
                           coefficient_bias=intercept[E:].cpu(), input_scale=torch.as_tensor(scaler.scale_),
                           coefficient_scale=scale.cpu(), low=low.cpu(), high=high.cpu(),
                           bridge_load=learned_load.cpu())


def fixed_combination(model, bridge, mask, fit, k, mode):
    """Fit global coefficients for every subset, then select a subset by DEV native NLL."""
    xx = bridge["hidden"][mask] - fit["mu_x"]
    yy = bridge["teacher"][mask]
    base = predict(xx, fit["shared"]) + fit["mu_y"]
    yres = yy - base
    branches = torch.stack([predict(xx, f) for f in fit["experts"]], dim=1)
    w = torch.ones(len(yy), device="cuda")
    if mode == "relative":
        w = (yy.square().sum(1) + fit["normalization_floor"]).reciprocal() * fit["normalization_center"]
    wf = w.sqrt()[:, None, None]
    flat = (branches * wf).transpose(0, 1).reshape(E, -1)
    gram = flat @ flat.T
    corr = flat @ (yres * wf[:, 0]).flatten()
    subsets, _, _ = option_table(k)
    systems = gram[subsets[:, :, None], subsets[:, None, :]].clone()
    systems.diagonal(dim1=1, dim2=2).add_(COEF_PENALTY * gram.diag().mean().clamp_min(1.))
    coef = coefficient_system(systems, corr[subsets])
    global_alpha = torch.zeros((len(subsets), E), device="cuda").scatter(1, subsets, coef)
    gen = np.random.default_rng(SEED + 404)
    draw = np.sort(gen.choice(len(xx), min(2048, len(xx)), replace=False))
    branch_draw, base_draw = branches[draw], base[draw]
    residual = bridge["residual"][mask][draw]
    target = bridge["targets"][mask][draw]
    results = []
    for i in range(0, len(subsets), 4):
        block = global_alpha[i:i + 4]
        merged = (torch.einsum("ce,ned->cnd", block, branch_draw) + base_draw[None]).flatten(0, 1)
        ce = evaluate(model, residual.repeat(len(block), 1), merged, target.repeat(len(block)))
        results.extend(ce.reshape(len(block), len(draw)).mean(1))
    best = int(np.argmin(results))
    return int(best), global_alpha[best], dict(positions=len(draw), tested_subsets=len(subsets),
                                              selected_DEV_nll=float(results[best]))


def shuffle_rows(site, rare, content, pool, seed):
    rng = np.random.default_rng(seed)
    strata = (site + 1).astype(int) * 8 + rare.astype(int) * 4 + content.astype(int) * 2 + pool
    result = np.arange(len(site))
    for s in np.unique(strata):
        at = np.flatnonzero(strata == s)
        result[at] = rng.permutation(at)
    return result


def routes_for(fit, panel, k, mode, balanced=False):
    xx, base, table, costs, all_alpha = route_panel(panel["hidden"], panel["teacher"], fit, k, mode)
    route, _ = select(costs, table, k, balanced)
    coef = route_coefficients(route, all_alpha, table[0])
    return xx, base, table, costs, all_alpha, table[0][route], coef


def membership(ids):
    mask = torch.zeros((len(ids), E), dtype=torch.float32, device=ids.device)
    return mask.scatter_(1, ids, 1)


def stable_refits(bundle, d, bridge, v, k, mode):
    left, right = bundle["fit_a"], bundle["fit_b"]
    bd = {key: d[key][bridge] for key in ("hidden", "teacher")}
    ta = membership(routes_for(left, bd, k, mode)[5])
    tb = membership(routes_for(right, bd, k, mode)[5])
    row, col = linear_sum_assignment(-(ta.T @ tb).cpu().numpy())
    align = np.zeros(E, dtype=int)
    align[col] = row
    a = routes_for(left, v, k, mode)
    b = routes_for(right, v, k, mode)
    ma, mb = membership(a[5]), membership(gpu(align)[b[5]])
    return (ma * mb).sum(1).cpu().numpy(), a[6].abs().argmax(1).cpu().numpy(), align[
        b[6].abs().argmax(1).cpu().numpy()]


def ranks_on_sample(fit, ids, coef, positions):
    gen = np.random.default_rng(SEED + 324)
    per_seq = gen.integers(0, 96, size=1024)
    selected = []
    for seq in range(0, 1024, 4):
        at = np.flatnonzero(positions // SEQ == seq)
        selected.append(at[per_seq[seq] % len(at)])
    idx = np.array(selected)
    effective, stable, numerical, residual_effective = [], [], [], []
    le = torch.stack([f[0] for f in fit["experts"]])
    re = torch.stack([f[1] for f in fit["experts"]])
    for start in range(0, len(idx), 32):
        at = idx[start:start + 32]
        route = ids[at]
        a = coef[at].gather(1, route)
        n = len(at)
        left_expert = le[route].transpose(1, 2).reshape(n, 1024, -1)
        right_expert = (re[route] * a[:, :, None, None]).reshape(n, -1, 1024)
        left = torch.cat((fit["shared"][0][None].expand(n, -1, -1), left_expert), dim=-1)
        right = torch.cat((fit["shared"][1][None].expand(n, -1, -1), right_expert), dim=1)

        def spectrum(l, r):
            l_tri = torch.linalg.qr(l, mode="r").R
            r_tri = torch.linalg.qr(r.transpose(1, 2), mode="r").R
            return torch.linalg.svdvals(l_tri @ r_tri.transpose(1, 2))

        sigma = spectrum(left, right)
        sigma_sq = sigma.square()
        participation = sigma_sq.sum(1).square() / sigma_sq.square().sum(1)
        residual_sigma = spectrum(left_expert, right_expert).square()
        res_rank = residual_sigma.sum(1).square() / residual_sigma.square().sum(1).clamp_min(1.e-12)
        effective.extend(participation.cpu().numpy())
        residual_effective.extend(res_rank.cpu().numpy())
        stable.extend((sigma_sq.sum(1) / sigma_sq[:, 0]).cpu().numpy())
        numerical.extend((sigma >= sigma[:, :1] * .01).sum(1).cpu().numpy())
    return idx, dict(participation_rank=np.array(effective), stable_rank=np.array(stable),
                     rank_above_1pct=np.array(numerical), residual_participation_rank=np.array(residual_effective))


def write_atomic(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def run(out):
    model, _ = load_model(MODEL_MANIFEST)
    d, v = (tensor_panel(out / f"{s}_panel.npz") for s in ("DEV", "EVAL"))
    with np.load(PREVIOUS / "DEV_layout.npz") as ld:
        folds, np_folds = scopes(d["positions"], ld["docs"])
    train, bridge = (folds == 0) | (folds == 1), folds == 2
    for split, p in (("DEV", d), ("EVAL", v)):
        old = PREVIOUS / f"{split}_function.npz"
        with np.load(old) as a:
            p["original"] = np.isin(p["positions"], a["positions"])
    zf = read_codes("DEV")[d["positions"][np_folds == 2]].tocsr()
    zv = read_codes("EVAL")[v["positions"]].tocsr()
    native = evaluate(model, v["residual"], v["teacher"], v["targets"])
    write_atomic(out / "native.npz", nll=native)
    for k, rank in CONFIGS:
        for mode in ("raw", "relative"):
            name = f"k{k}_r{rank}_{mode}"
            out_file = out / f"{name}_eval.npz"
            if out_file.exists():
                print(f"{name}: reusing completed evaluation", flush=True)
                continue
            print(f"{name}: native NLL and readout", flush=True)
            fit_path = out / f"{name}.pt"
            bundle = torch.load(fit_path, map_location="cuda", weights_only=True)
            fit = bundle["main"]
            xx, base, table, costs, all_a, oracle_ids, oracle_coef = routes_for(fit, v, k, mode)
            balanced_ids_idx, _ = select(costs, table, k, True)
            balanced_ids = table[0][balanced_ids_idx]
            bal_coef = route_coefficients(balanced_ids_idx, all_a, table[0])
            frozen_ids_idx, _ = select(costs, table, k, True, prices=fit["price"])
            frozen_ids = table[0][frozen_ids_idx]
            frozen_coef = route_coefficients(frozen_ids_idx, all_a, table[0])
            del costs, all_a
            fixed_idx, fa, fixed_receipt = fixed_combination(model, d, bridge, fit, k, mode)
            di = {key: d[key][bridge] for key in ("hidden", "teacher")}
            _, _, dt, dc, dcoef, _, _ = routes_for(fit, di, k, mode)
            bridge_ids, _ = select(dc, dt, k, True)
            d_alpha = route_coefficients(bridge_ids, dcoef, dt[0])
            pred_ids, pred_coef, bridge_state = train_bridge(zf, zv, dt[0][bridge_ids], d_alpha, k)
            torch.save(bridge_state, out / f"{name}_bridge.pt")
            vi = shuffle_rows(v["site"], v["rare"], v["content"], v["original"], SEED + 884 + 13 * k + rank)
            check_strata = np.stack((v["site"], v["rare"], v["content"], v["original"]))
            np.testing.assert_array_equal(check_strata, check_strata[:, vi])
            active_rank = SHARED + k * rank
            center_x, center_y = d["hidden"][train].mean(0), d["teacher"][train].mean(0)
            dx, dy = d["hidden"][train] - center_x, d["teacher"][train] - center_y
            global_map = reduced_rank(dx, dy, active_rank)
            dense_map = reduced_rank(dx, dy, 1024)
            panels = dict(oracle=oracle_coef, balanced_oracle=bal_coef, dev_price_oracle=frozen_coef, sae=pred_coef,
                          random=bal_coef[vi], fixed=fa[None].expand(len(xx), -1))
            metrics = {}
            for arm, coef in panels.items():
                approx = base + mix(xx, coef, fit["experts"])
                metrics[arm] = evaluate(model, v["residual"], approx, v["targets"])
                metrics[arm + "_mse"] = (approx - v["teacher"]).square().mean(1).cpu().numpy()
            for arm, factors in (("global", global_map), ("dense_full", dense_map)):
                approx = predict(v["hidden"] - center_x, factors) + center_y
                metrics[arm] = evaluate(model, v["residual"], approx, v["targets"])
                metrics[arm + "_mse"] = (approx - v["teacher"]).square().mean(1).cpu().numpy()
            common, dom_a, dom_b = stable_refits(bundle, d, bridge, v, k, mode)
            idx, rank_data = ranks_on_sample(fit, oracle_ids, oracle_coef, v["positions"])
            write_atomic(out_file, **metrics, **rank_data, rank_indices=idx,
                         oracle_ids=oracle_ids.cpu().numpy(), balanced_ids=balanced_ids.cpu().numpy(),
                         frozen_price_ids=frozen_ids.cpu().numpy(), sae_ids=pred_ids.cpu().numpy(),
                         oracle_alpha=oracle_coef.cpu().numpy(), balanced_alpha=bal_coef.cpu().numpy(),
                         sae_alpha=pred_coef.cpu().numpy(), random_ids=balanced_ids[vi].cpu().numpy(),
                         refit_overlap=common, refit_dom_a=dom_a, refit_dom_b=dom_b,
                         fixed_ids=table[0][fixed_idx].cpu().numpy(), bridge_ids=dt[0][bridge_ids].cpu().numpy())
            (out / f"{name}_evaluation.json").write_text(json.dumps(fixed_receipt, indent=2))
            print(f"{name} rare mean NLL: " + " ".join(f"{a} {metrics[a][v['rare']].mean():.5f}"
                    for a in ("oracle", "balanced_oracle", "sae", "fixed", "random")), flush=True)
    unbalanced = torch.load(out / "unbalanced_k1_r64.pt", map_location="cuda", weights_only=True)
    _, _, _, _, _, uu, _ = routes_for(unbalanced, v, 1, "raw")
    prior = torch.load(PREVIOUS / "E8_r64_functional_fit.pt", map_location="cuda", weights_only=True)
    xp = v["hidden"] - prior["x_mean"]
    yr = v["teacher"] - prior["y_mean"] - predict(xp, prior["shared"])
    errors = torch.stack([(yr - predict(xp, sub)).square().mean(1) for sub in prior["experts"]], dim=1)
    write_atomic(out / "unbalanced_load.npz", fresh=uu.cpu().numpy(), previous=errors.argmin(1).cpu().numpy()[:, None])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.out)
