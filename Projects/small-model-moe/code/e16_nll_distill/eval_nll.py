"""Distill frozen-head expert score distributions and replay all paired EVAL arms."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from core import (CHUNK, CONFIGS, E, PARENT, PREVIOUS, RNG, Experts, Global, chunk_ce, frozen_panels, gpu,
                  history, load_teacher_head, routes, selected_nll, singleton_nll, take, write_atomic)
from evaluate import evaluate, membership, shuffle_rows
from molecule import csr_gpu


def nll_fit(out, k, rank, which):
    fit = torch.load(out / f"k{k}_r{rank}_{which}.pt", weights_only=True, map_location="cuda")
    return fit


def model_from(start, fit):
    net = Experts(start)
    net.load_state_dict(fit["state"])
    return net


def train_routes(raw_x, target, tests, valid_target):
    scaler = StandardScaler(with_mean=False).fit(raw_x)
    scaled = scaler.transform(raw_x).astype(np.float32)
    if sparse.issparse(scaled):
        x, xt = csr_gpu(scaled.tocsr()), csr_gpu(scaled.T.tocsr())

        def transform(t):
            return csr_gpu(scaler.transform(t).astype(np.float32).tocsr())
    else:
        x = gpu(scaled)
        xt = x.T

        def transform(t):
            return gpu(scaler.transform(t).astype(np.float32))

    n, width = x.shape
    q = torch.full((width, 1), 1 / np.sqrt(width), device="cuda")
    for _ in range(18):
        q = xt @ (x @ q) / n
        q /= q.norm().clamp_min(1e-8)
    bound = .60 * (float((x @ q).square().sum() / n) + 1)
    validation_x = transform(tests[0])
    trials = []
    trained = []
    for ridge in (3.e-4, .003, .03, .3, 3., 30.):
        step_size = 1 / (bound + ridge)
        w = torch.zeros((width, E), device="cuda")
        b = target.mean(0).clamp_min(1.e-8).log()
        fw, fb = w, b
        for step in range(1, 241):
            grad = (x @ fw + fb).softmax(1) - target
            new_w = fw - step_size * (xt @ grad / n + ridge * fw)
            new_b = fb - step_size * grad.mean(0)
            momentum = (step - 1) / (step + 2)
            fw, fb = new_w + momentum * (new_w - w), new_b + momentum * (new_b - b)
            w, b = new_w, new_b
        val_kl = float(kl_per_token(validation_x @ w + b, valid_target).mean())
        if not np.isfinite(val_kl):
            raise ValueError("Nonfinite DEV validation KL")
        trained.append((w, b, ridge))
        trials.append(dict(l2=ridge, validation_kl=val_kl))
    best = min(range(len(trials)), key=lambda j: trials[j]["validation_kl"])
    w, b, ridge = trained[best]
    train_kl = kl_per_token(x @ w + b, target)
    result = tuple(transform(v) @ w + b for v in tests)
    return result, dict(weights=w.cpu(), bias=b.cpu(), scaling=torch.as_tensor(scaler.scale_),
                        training_kl=float(train_kl.mean()), iterations=step, l2=ridge, l2_scan=trials)


def kl_per_token(logits, target):
    return (torch.special.xlogy(target, target) - target * logits.log_softmax(1)).sum(1)


def subset_table(k, dtype, device):
    ids = torch.as_tensor(list(combinations(range(E), k)), device=device)
    return ids, F.one_hot(ids, E).sum(1).to(dtype)


@torch.no_grad()
def pair_cost(head, net, panel, score, pair_ids):
    output = []
    for start in range(0, len(score), CHUNK):
        part = slice(start, start + CHUNK)
        base, branch = net.components(panel["hidden"][part])
        rr, tt = panel["residual"][part], panel["targets"][part]
        costs = []
        for subset in pair_ids:
            w = score[part][:, subset].softmax(1)
            mix = (branch[:, subset] * w.unsqueeze(-1)).sum(1)
            costs.append(chunk_ce(head, rr, base + mix, tt))
        output.append(torch.stack(costs, dim=1))
    return torch.cat(output)


def oracle_choices(head, net, panel, fit, k, single=None):
    cost = singleton_nll(head, net, panel) if single is None else single
    score = -(cost + fit["price"]) / fit["tau"]
    options, member = subset_table(k, cost.dtype, cost.device)
    cost = cost if k == 1 else pair_cost(head, net, panel, score, options)
    best = cost.argmin(1)
    balanced = (cost + member @ fit["price"] / k).argmin(1)
    def at(i):
        ids = options[i]
        alpha = torch.zeros_like(score).scatter_(1, ids, score.gather(1, ids).softmax(1))
        loss = cost.gather(1, i[:, None]).squeeze(1)
        # Order the selected set by mix coefficient for the dominant-expert ARI.
        return ids.gather(1, alpha.gather(1, ids).argsort(dim=1, descending=True, stable=True)), alpha, loss
    return at(best), at(balanced)


@torch.no_grad()
def fixed_route(head, net, panel, k):
    options = list(combinations(range(E), k))
    if k == 1:
        candidates = np.eye(E, dtype=np.float32)
    else:
        grid = (.125, .25, .375, .5, .625, .75, .875)
        candidates = np.zeros((len(options) * len(grid), E), dtype=np.float32)
        for i, (a, b) in enumerate(options):
            for j, u in enumerate(grid):
                candidates[i * len(grid) + j, [a, b]] = [u, 1 - u]
    candidate = gpu(candidates)
    batches = []
    for start in range(0, len(panel["hidden"]), CHUNK):
        part = slice(start, start + CHUNK)
        base, branch = net.components(panel["hidden"][part])
        rr, tt = panel["residual"][part], panel["targets"][part]
        cost = []
        for alfa in candidate:
            approx = base + (branch * alfa[None, :, None]).sum(1)
            cost.append(chunk_ce(head, rr, approx, tt).sum())
        batches.append(torch.stack(cost))
    ce = torch.stack(batches).sum(0) / len(panel["hidden"])
    winner = int(ce.argmin())
    return candidate[winner], dict(candidates=len(candidate), fitted_DEV_NLL=float(ce[winner]),
                                   DEV_positions=len(panel["hidden"]),
                                   coefficients=candidate[winner].cpu().tolist())


def load_saved(parent_file, key):
    with np.load(PARENT / parent_file) as f:
        return f[key]


def main_arms(out, selection=False):
    d, v, folds, valid, bridge = frozen_panels()
    head = load_teacher_head()
    train = take(d, (folds == 0) | (folds == 1))
    dv, bd, vv = take(d, valid), take(d, bridge), take(v, slice(None))
    if not (out / "common_eval.npz").is_file():
        evaluate_common(out, head, train, vv)
    sources = [sparse.load_npz(out / f"{split}_sae.npz") for split in ("DEV", "EVAL")]
    zd, zv = sources
    # Same EVAL panel and strata as the parent, with both route and mixture weights permuted together.
    with np.load(PREVIOUS / "EVAL_function.npz") as p:
        original = np.isin(v["positions"], p["positions"])
    for k, rank in CONFIGS:
        label = f"k{k}_r{rank}"
        final_file = out / (f"{label}_route_selected_arms.npz" if selection else f"{label}_arms.npz")
        if final_file.is_file():
            print(f"Reusing completed {label} EVAL arms (DEV route selection: {selection})", flush=True)
            continue
        evaluate_config(out, head, dv, bd, vv, zd[bridge], zd[valid], zv, v, original, k, rank, selection)


def evaluate_common(out, head, train, vv):
    global_fit = torch.load(out / "global.pt", weights_only=True, map_location="cuda")
    global_net = Global(train)
    global_net.load_state_dict(global_fit["state"])
    global_nll = selected_nll(head, global_net, vv).cpu().numpy()
    native = evaluate(head, vv["residual"], vv["teacher"], vv["targets"])
    before = load_saved("native.npz", "nll")
    if not np.array_equal(before, native):
        np.testing.assert_allclose(before, native, rtol=0, atol=5.e-5)
    legacy = load_saved("k1_r64_relative_eval.npz", "sae")
    mse = load_saved("k1_r128_raw_eval.npz", "global")
    global_net.load_state_dict(global_fit["mse_state"])
    recheck = selected_nll(head, global_net, vv).cpu().numpy()
    if np.abs(recheck - mse).mean() > .001:
        raise ValueError("MSE global replay deviates from the frozen parent")
    write_atomic(out / "common_eval.npz", native=native, global_mse=mse, global_nll=global_nll, prior_mse_sae=legacy,
                 mse_replay_delta=recheck - mse)


def select_for_sae(out, head, dv, bd, z_train, z_valid, k, rank, start):
    from fit import EPOCHS, store

    label = f"k{k}_r{rank}"
    choices = []
    fitted_states = []
    for epoch in range(1, EPOCHS + 1):
        fitted = nll_fit(out, k, rank, f"epoch{epoch}")
        net = model_from(start, fitted)
        costs = singleton_nll(head, net, bd)
        p = (-(costs + fitted["price"]) / fitted["tau"]).softmax(1)
        valid_cost = singleton_nll(head, net, dv)
        p_valid = (-(valid_cost + fitted["price"]) / fitted["tau"]).softmax(1)
        (valid_score,), route_state = train_routes(z_train, p, (z_valid,), p_valid)
        _, alpha = routes(valid_score, k)
        loss = float(selected_nll(head, net, dv, alpha).mean())
        choices.append(dict(epoch=epoch, DEV_SAE_nll=loss, DEV_oracle_nll=fitted["validation"], l2=route_state["l2"]))
        fitted_states.append(fitted)
        print(f"{label} checkpoint {epoch} DEV SAE NLL {loss:.6f}", flush=True)
    chosen = min(range(len(choices)), key=lambda i: choices[i]["DEV_SAE_nll"])
    winner = fitted_states[chosen]
    store(out / f"{label}_route_selected.pt", winner)
    (out / f"{label}_DEV_route_selection.json").write_text(
        json.dumps(dict(selected=choices[chosen], trials=choices), indent=2) + "\n")
    return winner


def evaluate_config(out, head, dv, bd, vv, z_train, z_valid, zv, v, original, k, rank, selection):
    label = f"k{k}_r{rank}"
    stem = f"{label}_route_selected" if selection else label
    final_file = out / f"{stem}_arms.npz"
    print(f"Evaluating {stem}", flush=True)
    start = history(k, rank)["main"]
    fit = (select_for_sae(out, head, dv, bd, z_train, z_valid, k, rank, start) if selection else
           nll_fit(out, k, rank, "main"))
    net = model_from(start, fit)
    true_b = singleton_nll(head, net, bd)
    true_valid = singleton_nll(head, net, dv)
    single_eval = singleton_nll(head, net, vv)
    p_b, p_valid, p_eval = ((-(part + fit["price"]) / fit["tau"]).softmax(1)
                            for part in (true_b, true_valid, single_eval))
    route_axes = dict(SAE=(z_train, z_valid, zv),
                      hidden=(bd["hidden"].cpu().numpy(), dv["hidden"].cpu().numpy(),
                              vv["hidden"].cpu().numpy()))
    metrics, ids_out, alpha_by_head = {}, {}, {}
    for method, (train_x, valid_x, eval_x) in route_axes.items():
        (valid_score, eval_score), state = train_routes(train_x, p_b, (valid_x, eval_x), p_valid)
        state["DEV_validation_kl"] = float(kl_per_token(valid_score, p_valid).mean())
        state["EVAL_mean_soft_load"] = eval_score.softmax(1).mean(0).cpu()
        ids, coeff = routes(eval_score, k)
        tag = method.lower()
        ids_out[tag] = ids
        alpha_by_head[tag] = coeff
        print(f"{stem} {tag}: DEV KL {state['DEV_validation_kl']:.6f} with L2={state['l2']:g}", flush=True)
        torch.save(state, out / f"{stem}_{tag}_linear.pt")
        metrics[tag] = selected_nll(head, net, vv, coeff)
        metrics[tag + "_kl"] = kl_per_token(eval_score, p_eval)
        metrics[tag + "_target_mass"] = p_eval.gather(1, ids).sum(1)
        if k == 2:
            _, uniform = routes(eval_score, k, soft=False)
            alpha_by_head[tag + "_uniform"] = uniform
            metrics[tag + "_uniform"] = selected_nll(head, net, vv, uniform)
    vi = shuffle_rows(v["site"], v["rare"], v["content"], original, RNG + k)
    vv_idx = gpu(vi)
    strata = np.array([v["site"], v["rare"], v["content"], original])
    np.testing.assert_array_equal(strata, strata[:, vi])
    for method, alpha in alpha_by_head.items():
        suffix = {"sae": "", "sae_uniform": "_uniform", "hidden": "_hidden",
                  "hidden_uniform": "_hidden_uniform"}[method]
        ids_out["random" + suffix] = ids_out[method.split("_")[0]][vv_idx]
        metrics["random" + suffix] = selected_nll(head, net, vv, alpha[vv_idx])
    initial = out / "initial_l2"
    old_eval = initial / f"{stem}_arms.npz"
    same_fit = True
    if selection and (initial / f"{label}_DEV_route_selection.json").is_file():
        old_selection = json.loads((initial / f"{label}_DEV_route_selection.json").read_text())
        same_fit = old_selection["selected"]["epoch"] == fit["epoch"]
    if old_eval.is_file() and same_fit:
        with np.load(old_eval) as before:
            for arm in ("fixed", "oracle", "priced_oracle", "warm_start_nll_oracle"):
                if arm in before:
                    metrics[arm] = gpu(before[arm])
            for arm in ("oracle", "priced_oracle"):
                ids_out[arm] = gpu(before[arm + "_ids"])
        fixed_audit = json.loads((initial / f"{stem}_fixed.json").read_text())
    else:
        fixed, fixed_audit = fixed_route(head, net, dv, k)
        metrics["fixed"] = selected_nll(head, net, vv, fixed[None].expand(len(single_eval), -1))
        oracle, priced = oracle_choices(head, net, vv, fit, k, single_eval)
        ids_out["oracle"], _, metrics["oracle"] = oracle
        ids_out["priced_oracle"], _, metrics["priced_oracle"] = priced
    metrics["uniform_target_kl"] = kl_per_token(torch.zeros_like(p_eval), p_eval)
    metrics["target_entropy"] = -(torch.special.xlogy(p_eval, p_eval)).sum(1)
    native_target_ids, _ = routes(-(single_eval + fit["price"]) / fit["tau"], k)
    metrics["sae_hard_overlap"] = (ids_out["sae"][:, :, None] == native_target_ids[:, None, :]).sum((1, 2)) / k
    metrics["hidden_hard_overlap"] = (ids_out["hidden"][:, :, None] == native_target_ids[:, None, :]).sum((1, 2)) / k
    for arm in ("oracle", "sae"):
        if (metrics[arm] + 3.e-4 < metrics["oracle"]).any() and arm == "sae" and k == 1:
            raise ValueError("Top-1 oracle must dominate Top-1 SAE per position")
    if k == 1 and not selection and "warm_start_nll_oracle" not in metrics:
        pre = Experts(start)
        cold_cost = singleton_nll(head, pre, vv)
        metrics["warm_start_nll_oracle"] = cold_cost.min(1).values
    ids_out["mse_previous"] = gpu(load_saved(f"{label}_raw_eval.npz", "oracle_ids"))
    write_atomic(final_file, **{key: value.cpu().numpy() for key, value in metrics.items()},
                 **{f"{key}_ids": value.cpu().numpy() for key, value in ids_out.items()})
    (out / f"{stem}_fixed.json").write_text(json.dumps(fixed_audit, indent=2) + "\n")
    print(stem, {key: round(float(val[v["rare"]].mean()), 5) for key, val in metrics.items()
                  if key in ("sae", "hidden", "fixed", "random", "oracle", "sae_uniform")}, flush=True)


def stability(out):
    d, v, folds, _, _ = frozen_panels()
    head = load_teacher_head()
    align, eval_panel = take(d, folds == 2), take(v, slice(None))
    # Alignment is chosen on DEV. For k=2, compare independently NLL-minimizing
    # pairs at the same candidate-weight rule instead of assigning EVAL IDs by saliency.
    for k, rank in CONFIGS:
        name = f"k{k}_r{rank}"
        old = history(k, rank)
        folds_out = []
        for letter in ("a", "b"):
            fit = nll_fit(out, k, rank, f"fit_{letter}")
            net = model_from(old[f"fit_{letter}"], fit)
            dev_best, _ = oracle_choices(head, net, align, fit, k)
            test_best, _ = oracle_choices(head, net, eval_panel, fit, k)
            folds_out.append((dev_best[0], test_best[0]))
        a, va = folds_out[0]
        b, vb = folds_out[1]
        row, col = linear_sum_assignment(-(membership(a).T @ membership(b)).cpu().numpy())
        transform = np.zeros(E, dtype=np.int64)
        transform[col] = row
        aligned = gpu(transform)[vb]
        overlap = (va[:, :, None] == aligned[:, None, :]).sum((1, 2))
        write_atomic(out / f"{name}_stability.npz", refit_overlap=overlap.cpu().numpy(),
                     refit_dom_a=va[:, 0].cpu().numpy(), refit_dom_b=aligned[:, 0].cpu().numpy())
        print(f"Completed independent-document stability for {name}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("arms", "stability", "route-selected"), required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.mode in ("arms", "route-selected"):
        main_arms(args.out, selection=args.mode == "route-selected")
    else:
        stability(args.out)
