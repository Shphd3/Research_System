"""Fit conditional reduced-rank L27 models and measure whether a linear router preserves their gain."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
import torch

from inputs import DATA, SEED, SEQ, read_codes, tokenizer_and_masks
from metrics import adjusted_rand, aggregate, bootstrap, contingency, macro_f1, record, write_rows

SHARED_RANK = 64
RIDGE = .002
EM_STEPS = 5


def generator(*key):
    return np.random.default_rng(np.random.SeedSequence([SEED, *key]))


def gpu(x):
    return torch.as_tensor(x, device="cuda")


def reduced_rank(x, y, rank):
    xx = x.T @ x
    penalty = RIDGE * xx.diagonal().mean() + 1.e-6
    xx.diagonal().add_(penalty)
    xy = x.T @ y
    chol = torch.linalg.cholesky(xx)
    white = torch.linalg.solve_triangular(chol, xy, upper=False)
    if rank >= x.shape[1]:
        # Used only for the unrestricted dense comparator.
        return None, torch.cholesky_solve(xy, chol)
    gram = white.T @ white
    _, vectors = torch.linalg.eigh((gram + gram.T) * .5)
    right = vectors[:, -rank:].contiguous()
    return torch.cholesky_solve(xy @ right, chol), right.T.contiguous()


def predict(x, factors):
    left, right = factors
    return x @ right if left is None else (x @ left) @ right


def all_errors(x, residual, experts):
    errors = []
    for expert in experts:
        errors.append((residual - predict(x, expert)).square().mean(dim=1))
    return torch.stack(errors, dim=1)


def selected_output(x, labels, experts):
    result = torch.empty_like(x)
    for expert_id, expert in enumerate(experts):
        at = labels == expert_id
        result[at] = predict(x[at], expert)
    return result


def partition_residual(y, e, rng):
    probe = y[gpu(rng.choice(len(y), min(8192, len(y)), replace=False))]
    # Use only fitted examples to seed k-means in teacher-output residual space.
    centers = [probe[rng.integers(len(probe))]]
    distance = torch.full((len(probe),), torch.inf, device="cuda")
    for _ in range(1, e):
        distance = torch.minimum(distance, (probe - centers[-1]).square().sum(1))
        probability = distance.cpu().numpy().astype(np.float64)
        centers.append(probe[rng.choice(len(probe), p=probability / probability.sum())])
    centers = torch.stack(centers)
    for _ in range(5):
        label = ((-2 * y @ centers.T) + centers.square().sum(1)).argmin(1)
        for j in range(e):
            if (label == j).any():
                centers[j] = y[label == j].mean(0)
    return label


def experts_given(x, residual, labels, e, rank, default):
    return [
        reduced_rank(x[labels == j], residual[labels == j], rank)
        if int((labels == j).sum()) > rank else default
        for j in range(e)
    ]


def fit_em(x, y, e, rank, rng):
    shared = reduced_rank(x, y, SHARED_RANK)
    residual = y - predict(x, shared)
    labels = partition_residual(residual, e, rng)
    default = reduced_rank(x, residual, rank)
    changes = []
    for _ in range(EM_STEPS):
        experts = experts_given(x, residual, labels, e, rank, default)
        shared = reduced_rank(x, y - selected_output(x, labels, experts), SHARED_RANK)
        residual = y - predict(x, shared)
        labels_new = all_errors(x, residual, experts).argmin(1)
        changes.append(float((labels_new != labels).float().mean()))
        labels = labels_new
    experts = experts_given(x, residual, labels, e, rank, default)
    labels = all_errors(x, residual, experts).argmin(1)
    return shared, experts, labels, changes


def fit_scope(x, y, mask, e, rank, seed):
    xx, yy = x[mask], y[mask]
    xm, ym = xx.mean(0), yy.mean(0)
    shared, experts, route, changes = fit_em(xx - xm, yy - ym, e, rank, generator(seed))
    return xm, ym, shared, experts, route, changes


def errors_on(x, y, fit):
    xm, ym, shared, experts, _, _ = fit
    return all_errors(x - xm, y - ym - predict(x - xm, shared), experts)


def shuffle_groups(labels, strata, rng):
    result = labels.copy()
    for level in np.unique(strata):
        where = np.flatnonzero(strata == level)
        result[where] = labels[rng.permutation(where)]
    return result


def fit_linear(train, labels, test):
    from molecule import csr_gpu

    scaler = StandardScaler(with_mean=False)
    def design(mat):
        scaled = scaler.transform(mat).astype(np.float32)
        if sparse.issparse(scaled):
            return csr_gpu(scaled.tocsr())
        return gpu(scaled)

    scaler.fit(train)
    x, test_x = design(train), design(test)
    xt = x.transpose(0, 1)
    if sparse.issparse(train):
        xt = csr_gpu(scaler.transform(train).T.tocsr().astype(np.float32))
    labels = gpu(labels).long()
    e = int(labels.max().item()) + 1
    classes = torch.unique(labels)
    if len(classes) < 3:
        raise ValueError("Route collapsed to fewer than three training classes")
    targets = torch.nn.functional.one_hot(labels, e).float()
    freq = targets.mean(0)
    n = len(labels)
    q = torch.full((x.shape[1], 1), 1 / np.sqrt(x.shape[1]), device="cuda")
    for _ in range(12):
        z = x @ q
        q = xt @ z / n
        q /= q.norm().clamp_min(1e-8)
    z = x @ q
    # The softmax Hessian operator norm is bounded by one half.
    # Add room for the intercept and the finite power-iteration error.
    step = 1 / (.6 * (float(z.square().sum() / n) + 1) + .0001)
    penalty_l1, penalty_l2 = 1.e-5, 9.e-5
    w = torch.zeros((x.shape[1], e), device="cuda")
    b = freq.clamp_min(1 / n).log()
    forward_w, forward_b = w, b
    previous = None
    for j in range(1, 241):
        residual = (x @ forward_w + forward_b).softmax(1) - targets
        dw = xt @ residual / n + penalty_l2 * forward_w
        db = residual.mean(0)
        pre = forward_w - step * dw
        updated_w = pre.sign() * (pre.abs() - step * penalty_l1).clamp_min(0)
        updated_b = forward_b - step * db
        forward_w = updated_w + (j - 1) / (j + 2) * (updated_w - w)
        forward_b = updated_b + (j - 1) / (j + 2) * (updated_b - b)
        w, b = updated_w, updated_b
        if j % 40 == 0:
            obj = (torch.nn.functional.cross_entropy(x @ w + b, labels) +
                   penalty_l1 * w.abs().sum() + .5 * penalty_l2 * w.square().sum()).item()
            if not np.isfinite(obj):
                raise ValueError("Nonfinite linear head training objective")
            if previous is not None and abs(previous - obj) < 1e-6:
                break
            previous = obj
    logits = (test_x @ w + b)[:, classes]
    selected = classes[logits.topk(2, dim=1).indices].cpu().numpy()
    return (selected, classes.cpu().numpy(), w[:, classes].T.cpu().numpy() / scaler.scale_[None, :],
            b[classes].cpu().numpy(), dict(iterations=j, objective=obj))


def scopes(dev_positions, docs):
    groups = dev_positions // SEQ
    folds = np.digitize(groups, [384, 768])
    all_folds = np.digitize(np.arange(len(docs)) // SEQ, [384, 768])
    crossing = np.unique(docs[np.flatnonzero(np.diff(all_folds))])
    folds[np.isin(docs[dev_positions], crossing)] = -1
    for i in range(3):
        for j in range(i):
            if np.intersect1d(docs[dev_positions[folds == i]], docs[dev_positions[folds == j]]).size:
                raise ValueError("Documents cross DEV expert and bridge folds")
    return gpu(folds), folds


def report_metrics(rows, positions, labels, alternate_a, alternate_b, matched, oracle, base, predictions,
                   raw_errors, masks, e, key):
    for cohort, mask in masks.items():
        at = np.flatnonzero(mask)
        inv, w = bootstrap(positions[at] // SEQ)
        n, units = len(at), w.shape[1]

        def emit(metric, model, v, ref=""):
            record(rows, v, panel="DCLM L27", cohort=cohort, model=f"{key}/{model}", metric=metric,
                   n=n, units=units, reference=ref)

        denom = aggregate(np.ones(n), inv, w)
        target = aggregate(base["centered_energy"][at], inv, w)
        de = aggregate(base["dense"][at], inv, w)
        oo = aggregate(raw_errors[oracle][at], inv, w)
        random_error = aggregate(raw_errors["random_partition_oracle"][at], inv, w)
        for model, loss in raw_errors.items():
            sse = aggregate(loss[at], inv, w)
            emit("MSE", model, sse / denom)
            emit("R2", model, 1 - sse / target)
            emit("relative_MSE_reduction", model, 1 - sse / de, "dense")
            emit("relative_MSE_reduction", model, 1 - sse / random_error, "random_partition_oracle")
            if model in predictions:
                fixed = aggregate(raw_errors["fixed_DEV_expert"][at], inv, w)
                emit("relative_MSE_reduction", model, 1 - sse / fixed, "fixed_DEV_expert")
                fraction = np.divide(de - sse, de - oo, out=np.full_like(de, np.nan), where=np.abs(de - oo) > 1e-12)
                emit("retained_oracle_gain", model, fraction, "dense")
                emit("MSE_delta", model, (sse - oo) / denom, "oracle")
        truth = labels[at]
        counts = contingency(truth, np.zeros(n, dtype=int), inv, w, e, 1).squeeze(-1)
        loads = counts / denom[:, None]
        emit("effective_experts", oracle, 1 / (loads ** 2).sum(1))
        emit("min_load", oracle, loads.min(1))
        emit("max_load", oracle, loads.max(1))
        for j in range(e):
            emit(f"load_{j:02}", oracle, loads[:, j])
        pairs = contingency(alternate_a[at], alternate_b[at], inv, w, e, e)
        emit("refit_ARI", "independent_DEV_documents", adjusted_rand(pairs))
        aa = np.asarray(alternate_a[at])
        bb = np.asarray(alternate_b[at])
        emit("refit_matched_agreement", "independent_DEV_documents",
             aggregate(aa == matched[bb], inv, w) / denom)
        majority = base["majority_id"]
        majority_hit = aggregate(truth == majority, inv, w) / denom
        majority_cm = contingency(truth, np.full(n, majority), inv, w, e, e)
        emit("Top1", "majority_DEV", majority_hit)
        emit("Macro_F1", "majority_DEV", macro_f1(majority_cm))
        scores = {}
        for name, rank in predictions.items():
            top = rank[at]
            acc = aggregate(top[:, 0] == truth, inv, w) / denom
            acc2 = aggregate(np.any(top == truth[:, None], axis=1), inv, w) / denom
            cm = contingency(truth, top[:, 0], inv, w, e, e)
            scores[name] = (acc, acc2, macro_f1(cm))
            support = cm.sum(axis=2)
            recall = np.divide(np.diagonal(cm, axis1=1, axis2=2), support,
                               out=np.zeros(support.shape, np.float32), where=support > 0)
            for j in range(e):
                emit(f"recall_{j:02}", name, recall[:, j])
        for name, score in scores.items():
            for metric, value, null in zip(("Top1", "Top2", "Macro_F1"), score, scores["shuffled_SAE"]):
                emit(metric, name, value)
                if name != "shuffled_SAE":
                    emit(metric + "_delta", name, value - null, "shuffled_SAE")


def interpret(rows, conflict_rows, key, weights, classes, codes, h, pos, labels, pred, error, tokens, tokenizer, docs):
    correct = pred[:, 0] == labels
    sparse_codes = codes.tocsc()

    def snippet(i):
        t = int(pos[i])
        lo, hi = max(t - 16, t // SEQ * SEQ), min(t + 8, (t // SEQ + 1) * SEQ)
        return tokenizer.decode(tokens[lo:hi].tolist(), skip_special_tokens=True).replace("\n", " ").strip()

    weights_by_expert = {int(i): np.asarray(row) for i, row in zip(classes, weights)}
    for class_id, row in weights_by_expert.items():
        top = np.argsort(-row, kind="stable")[:10]
        for order, atom in enumerate(top, 1):
            column = sparse_codes.getcol(atom)
            available = (labels[column.indices] == class_id) & correct[column.indices]
            eligible = column.indices[available]
            ex = int(eligible[np.argmax(column.data[available])]) if len(eligible) else None
            rows.append(dict(model=key, expert=int(class_id), rank=order, atom=int(atom),
                             weight=float(row[atom]), exemplar_position=int(pos[ex]) if ex is not None else "",
                             text=snippet(ex) if ex is not None else ""))

    def strongest_terms(i, expert):
        row = codes.getrow(i)
        contribution = row.data * weights_by_expert[expert][row.indices]
        top = contribution.argsort()[::-1][:5]
        return "|".join(f"{row.indices[j]}:{contribution[j]:.3g}" for j in top)

    at = np.flatnonzero(correct)
    rng = generator(713)
    if len(at) > 5120:
        at = np.sort(rng.choice(at, 5120, replace=False))
    enc = torch.nn.functional.normalize(h[at], dim=1)
    similarities = enc @ enc.T
    doc = docs[pos[at]]
    valid = (labels[at, None] != labels[at]) & (doc[:, None] != doc)
    similarities.masked_fill_(~gpu(valid), -torch.inf)
    cosine, neighbors = similarities.max(1)
    used = set()
    for index in cosine.argsort(descending=True).cpu().numpy():
        a, b = int(at[index]), int(at[neighbors[index].item()])
        if a in used or b in used or not np.isfinite(cosine[index].item()):
            continue
        la, lb = labels[a], labels[b]
        used.update((a, b))
        conflict_rows.append(dict(model=key, position_a=int(pos[a]), position_b=int(pos[b]),
                                  centered_cosine=cosine[index].item(), expert_a=int(la), expert_b=int(lb),
                                  added_mse_a=float(error[a, lb] - error[a, la]),
                                  added_mse_b=float(error[b, la] - error[b, lb]),
                                  terms_a=strongest_terms(a, la), terms_b=strongest_terms(b, lb),
                                  text_a=snippet(a), text_b=snippet(b)))
        if len(used) >= 12:
            break


def run(out):
    cfg = torch.load(out / "nmf_models.pt", map_location="cuda", weights_only=True)
    tokenizer, _, _ = tokenizer_and_masks()
    eval_tokens = np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")
    from molecule import project, csr_gpu

    panels = {}
    for split in ("DEV", "EVAL"):
        with np.load(out / f"{split}_function.npz") as raw, np.load(out / f"{split}_layout.npz") as layout:
            positions = raw["positions"]
            panels[split] = dict(x=gpu(raw["hidden"]), y=gpu(raw["target"]), pos=positions,
                                 docs=layout["docs"], rare=layout["rare"][positions],
                                 content=layout["content"][positions], site=layout["labels"][positions],
                                 z=read_codes(split)[positions].tocsr())
    d, v = panels["DEV"], panels["EVAL"]
    dd, dd_np = scopes(d["pos"], d["docs"])
    x, y, vx, vy = d["x"], d["y"], v["x"], v["y"]
    bridge, refit_a, refit_b = dd == 2, dd == 0, dd == 1
    train = (dd == 0) | (dd == 1)
    np_bridge = dd_np == 2
    train_strata = 2 * (d["site"][(dd_np >= 0) & (dd_np < 2)] + 1) + d["rare"][(dd_np >= 0) & (dd_np < 2)]
    eval_strata = 2 * (v["site"] + 1) + v["rare"]
    bridge_strata = 2 * (d["site"][np_bridge] + 1) + d["rare"][np_bridge]
    vi = shuffle_groups(np.arange(len(vx)), eval_strata, generator(13))
    di = shuffle_groups(np.arange(int(bridge.sum())), bridge_strata, generator(29))
    rows, atoms, conflicts, audit = [], [], [], {}
    cut = cfg["keep"].cpu().numpy()
    dense_train, dense_eval = d["z"][np_bridge], v["z"]
    projected = {}
    bridge_tail, eval_tail = (csr_gpu(m[:, cut].tocsr()) for m in (dense_train, dense_eval))
    for k in (16, 32, 64):
        for kind, name in (("nmf", "NMF"), ("random", "RandomBundle")):
            basis = cfg[f"{kind}_{k}"]
            projected[f"{name}{k}"] = tuple(project(m, basis).cpu().numpy() for m in (bridge_tail, eval_tail))
    for e in (8, 16):
        for rank in (64, 128):
            key = f"E{e}_r{rank}"
            print(f"Fitting {key}", flush=True)
            fit = fit_scope(x, y, train, e, rank, e + rank)
            xm, ym, shared, experts, train_labels, changes = fit
            xx, yy = x[train] - xm, y[train] - ym
            vv, tt = vx - xm, vy - ym
            errors = errors_on(vx, vy, fit).cpu().numpy()
            labels = errors.argmin(1)
            bridge_labels = errors_on(x[bridge], y[bridge], fit).argmin(1).cpu().numpy()
            fit_a = fit_scope(x, y, refit_a, e, rank, e + rank + 100)
            fit_b = fit_scope(x, y, refit_b, e, rank, e + rank + 200)
            label_a = errors_on(vx, vy, fit_a).argmin(1).cpu().numpy()
            label_b = errors_on(vx, vy, fit_b).argmin(1).cpu().numpy()
            bridge_a = errors_on(x[bridge], y[bridge], fit_a).argmin(1).cpu().numpy()
            bridge_b = errors_on(x[bridge], y[bridge], fit_b).argmin(1).cpu().numpy()
            bridge_count = np.bincount(bridge_a * e + bridge_b, minlength=e * e).reshape(e, e)
            ra, rb = linear_sum_assignment(-bridge_count)
            matched = np.zeros(e, dtype=int)
            matched[rb] = ra
            res, eval_res = yy - predict(xx, shared), tt - predict(vv, shared)
            random_labels = gpu(shuffle_groups(train_labels.cpu().numpy(), train_strata, generator(e, rank)))
            random_experts = experts_given(xx, res, random_labels, e, rank, reduced_rank(xx, res, rank))
            randomized = all_errors(vv, eval_res, random_experts).cpu().numpy()
            full_dense = (predict(vv, reduced_rank(xx, yy, 1024)) - tt).square().mean(1).cpu().numpy()
            budget_rank = SHARED_RANK + e * rank
            dense = full_dense
            if budget_rank < 1024:
                dense = (predict(vv, reduced_rank(xx, yy, budget_rank)) - tt).square().mean(1).cpu().numpy()
            bridge_x = x[bridge] - xm
            bridge_y = y[bridge] - ym
            bridge_errors = all_errors(bridge_x, bridge_y - predict(bridge_x, shared), experts)
            fixed = int(bridge_errors.mean(0).argmin())
            majority_id = int(np.bincount(bridge_labels, minlength=e).argmax())
            base = dict(dense=dense, centered_energy=tt.square().mean(1).cpu().numpy(), majority_id=majority_id)
            eval_i = np.arange(len(labels))
            permuted = shuffle_groups(labels, eval_strata, generator(e, rank, 20))
            raw_errors = dict(dense=dense, full_dense=full_dense, oracle=errors.min(1),
                              fixed_DEV_expert=errors[:, fixed],
                              random_partition_oracle=randomized.min(1),
                              random_partition_random=randomized[eval_i, permuted],
                              oracle_experts_random_route=errors[eval_i, permuted],
                              active_rank_dense=(predict(vv, reduced_rank(xx, yy, SHARED_RANK + rank)) -
                                                 tt).square().mean(1).cpu().numpy())
            predictions = {}
            inputs = {"SAE": (dense_train, dense_eval), "hidden": ((x[bridge] - xm).cpu().numpy(), vv.cpu().numpy()),
                      "shuffled_SAE": (dense_train[di], dense_eval[vi])}
            inputs.update(projected)
            state, heads = {}, {}
            for head, (ht, hv) in inputs.items():
                pred, classes, weight, intercept, heads[head] = fit_linear(ht, bridge_labels, hv)
                predictions[head] = pred
                raw_errors[head] = errors[eval_i, pred[:, 0]]
                if head == "SAE":
                    state = dict(classes=torch.as_tensor(classes), weights=torch.as_tensor(weight),
                                 intercept=torch.as_tensor(intercept))
            report_metrics(rows, v["pos"], labels, label_a, label_b, matched, "oracle", base, predictions,
                           raw_errors, {"content": v["content"], "rare_target": v["rare"]}, e, key)
            interpret(atoms, conflicts, key, state["weights"], state["classes"], dense_eval, vv,
                      v["pos"], labels, predictions["SAE"], errors, eval_tokens, tokenizer, v["docs"])
            audit[key] = dict(experts=e, rank=rank, shared_rank=SHARED_RANK, em_change=changes,
                              expert_factor_parameter_count=2 * 1024 * (SHARED_RANK + e * rank),
                              per_token_expert_factor_parameter_count=2 * 1024 * (SHARED_RANK + rank),
                              dense_linear_factor_width=budget_rank,
                              full_dense_parameter_count=1024 ** 2, head_fit=heads,
                              fixed_DEV_expert=fixed, majority_DEV_expert=majority_id,
                              train_sizes=np.bincount(train_labels.cpu().numpy(), minlength=e).tolist(),
                              bridge_sizes=np.bincount(bridge_labels, minlength=e).tolist(),
                              eval_sizes=np.bincount(labels, minlength=e).tolist())
            torch.save(dict(x_mean=xm.cpu(), y_mean=ym.cpu(), shared=tuple(b.cpu() for b in shared),
                            experts=[tuple(b.cpu() for b in z) for z in experts], **state),
                       out / f"{key}_functional_fit.pt")
            write_rows(out / "function_metrics.csv", rows)
            write_rows(out / "expert_atoms.csv", atoms)
            if conflicts:
                write_rows(out / "split_cases.csv", conflicts)
            (out / "function_audit.json").write_text(json.dumps(audit, indent=2))
            print(f"{key} complete: dense {dense.mean():.5f}, oracle {errors.min(1).mean():.5f}, "
                  f"SAE Top-1 {np.mean(predictions['SAE'][:, 0] == labels):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.out)
