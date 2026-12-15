"""Fit DEV-only sparse NMF and compare its held-out semantic and CE-gradient behavior."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
import torch

from inputs import (DATA, DICTIONARY, MANIFEST, PRIOR, Replay, SEED, SEQ, arxiv_gradients, arxiv_layout, read_codes,
                    sample_sequences, tokenizer_and_masks)
from metrics import bootstrap, contingency, macro_f1, nmi_purity, record, write_rows
from conditional_capacity_hifer_gradients import measure

KS = (16, 32, 64)
N_ATOMS = 128
N_DOCS = 48
MIN_DOCS = 8


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence([SEED, *key]))


def csr_gpu(a):
    device = "cuda"
    return torch.sparse_csr_tensor(torch.as_tensor(a.indptr, device=device),
                                   torch.as_tensor(a.indices, device=device),
                                   torch.as_tensor(a.data, device=device),
                                   size=a.shape, device=device)


def normalize_rows(ht):
    return ht / ht.norm(dim=1, keepdim=True).clamp_min(1e-8)


def fit_nmf(matrix, k):
    """Multiplicative updates under Frobenius loss, followed by a fixed sparse support fit."""
    g = torch.Generator(device="cuda").manual_seed(SEED + k)
    z, zt = csr_gpu(matrix), csr_gpu(matrix.T.tocsr())
    v = normalize_rows(torch.rand((k, matrix.shape[1]), device="cuda", generator=g))
    u = torch.rand((matrix.shape[0], k), device="cuda", generator=g)
    observed_energy = float(np.dot(matrix.data, matrix.data))
    support = None
    trace = []
    for step in range(115):
        if step == 90:
            support = torch.zeros_like(v, dtype=torch.bool)
            support.scatter_(1, v.topk(N_ATOMS, dim=1).indices, True)
            v = normalize_rows(v.masked_fill(~support, 0))
            u = project(z, v)
        numerator = torch.sparse.mm(z, v.T.contiguous())
        u *= numerator / (u @ (v @ v.T)).clamp_min(1.e-8)
        v *= torch.sparse.mm(zt, u).T / ((u.T @ u) @ v).clamp_min(1.e-8)
        scale = v.norm(dim=1).clamp_min(1e-8)
        v /= scale[:, None]
        u *= scale
        if step % 15 == 0 or step == 114:
            residual = observed_energy - 2 * (u * torch.sparse.mm(z, v.T.contiguous())).sum() + (
                (u.T @ u) * (v @ v.T)).sum()
            trace.append((step, float(residual / observed_energy)))
    if (v.gt(0).sum(1) != N_ATOMS).any() or not torch.isfinite(v).all():
        raise ValueError("NMF supports collapsed")
    return v, trace


def project(z, v):
    """Infer coefficients with a fixed dictionary and nonnegative accelerated updates."""
    zv = torch.sparse.mm(z, v.T.contiguous())
    gram = v @ v.T
    lipschitz = float(gram.sum(dim=1).max())
    x = (zv / lipschitz).clamp_min(0)
    trial = x
    for j in range(1, 19):
        updated = (trial + (zv - trial @ gram) / lipschitz).clamp_min(0)
        trial = updated + (j - 1) / (j + 2) * (updated - x)
        x = updated
    return x


def activation(z, basis):
    chunks = [project(csr_gpu(z[start:start + 32768]), basis).cpu().numpy()
              for start in range(0, z.shape[0], 32768)]
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite molecule activation")
    return result


def random_bundle(v, freq, key):
    """Permute atom identities within narrow DEV frequency bins and retain weights/support."""
    gen = rng(key)
    order = np.lexsort((gen.random(len(freq)), freq))
    indices = np.arange(len(freq))
    blocks = np.array_split(order, int(np.ceil(len(order) / 64)))
    for block in blocks:
        indices[block] = gen.permutation(block)
    inverse = np.argsort(indices)
    return v[:, torch.as_tensor(inverse, device=v.device)], indices


def strongest(z):
    value = z.max(axis=1).toarray().ravel()
    maxid = np.asarray(z.argmax(axis=1)).ravel()
    return np.where(value > 0, maxid + 1, 0)


def fit(out):
    z = read_codes("DEV")
    with np.load(out / "DEV_layout.npz") as f:
        eligible = f["content"] | f["rare"]
        dev_docs = f["docs"]
    tokens_per_atom = np.bincount(z.indices, minlength=DICTIONARY)
    common = np.lexsort((np.arange(DICTIONARY), -tokens_per_atom))[:DICTIONARY // 20]
    keep = np.setdiff1d(np.arange(DICTIONARY), common)
    ids = sample_sequences(eligible, 64, rng(17))
    token_matrix = z[ids]
    zfit = token_matrix[:, keep].tocsr()
    matrices = dict(keep=torch.as_tensor(keep))
    audit = dict(fit_positions=len(ids), fit_sequences=int(len(np.unique(ids // SEQ))),
                 fit_source_documents=int(len(np.unique(dev_docs[ids]))), removed=len(common),
                 removed_min_count=int(tokens_per_atom[common].min()), supports_per_bundle=N_ATOMS,
                 random_control="one common column permutation within DEV count rank bins of at most 64")
    for k in KS:
        v, trace = fit_nmf(zfit, k)
        vr, perm = random_bundle(v, tokens_per_atom[keep], 100 + k)
        u = activation(zfit, v)
        # One control atom per molecule matched on activation frequency in the same DEV sample.
        # Molecule support is the top decile of positive scores, as in the gradient selection.
        active = np.maximum(1, np.count_nonzero(u > 0, axis=0) // 10)
        count = np.bincount(zfit.indices, minlength=len(keep))
        atoms = []
        for a in active:
            candidates = np.lexsort((rng(k, len(atoms)).random(len(count)), np.abs(count - a)))
            atoms.append(next(i for i in candidates if i not in atoms))
        matrices[f"nmf_{k}"], matrices[f"random_{k}"] = v.cpu(), vr.cpu()
        matrices[f"atoms_{k}"] = torch.as_tensor(keep[atoms])
        support = v.gt(0).cpu().numpy()
        freq = tokens_per_atom[keep]
        log_diff = np.abs(np.log1p(freq)[None, :] - np.log1p(freq[perm])[None, :])
        audit[str(k)] = dict(loss_trace=trace, median_abs_log_activity_count_diff=float(np.median(
            np.broadcast_to(log_diff, support.shape)[support])),
            max_abs_log_activity_count_diff=float(np.broadcast_to(log_diff, support.shape)[support].max()),
            matched_atomic_target_counts=active.tolist(), matched_atomic_counts=count[atoms].tolist())
        print(f"NMF K={k}: {trace[-1]}", flush=True)
    torch.save(matrices, out / "nmf_models.pt")
    (out / "nmf_audit.json").write_text(json.dumps(audit, indent=2))


def infer(out, which):
    model = torch.load(out / "nmf_models.pt", map_location="cuda", weights_only=True)
    keep = model["keep"].cpu().numpy()
    z = read_codes(which) if which in ("DEV", "EVAL") else sparse.load_npz(out / f"{which}_codes.npz")
    tail = z[:, keep].tocsr()
    values = {"top_atom": strongest(z)}
    for k in KS:
        for kind in ("nmf", "random"):
            values[f"{kind}_{k}"] = activation(tail, model[f"{kind}_{k}"])
        values[f"atoms_{k}"] = z[:, model[f"atoms_{k}"].cpu().numpy()].toarray()
        print(f"Projected {which} K={k}", flush=True)
    np.savez(out / f"{which}_molecules.npz", **values)


def onehot(x):
    return sparse.csr_matrix((np.ones(len(x), np.float32), (np.arange(len(x)), x)),
                             shape=(len(x), DICTIONARY + 1))


def clusters(u):
    if u.ndim == 1:
        return u
    return np.where(u.max(1) > 1e-8, u.argmax(1) + 1, 0)


def semantic_chunked(classes, cluster, inv, weights, nclasses):
    ncluster = np.unique(cluster, return_inverse=True)[1]
    results = []
    for i in range(0, len(weights), 32):
        table = contingency(ncluster, classes, inv, weights[i:i + 32], int(ncluster.max() + 1), nclasses)
        results.append(nmi_purity(table))
    return np.concatenate(results, axis=1)


def semantic(out, layouts):
    rows = []
    for panel, train_name, val_name, n_classes in (
            ("DCLM site", "DEV", "EVAL", 4), ("arXiv field", "arxiv_fit", "arxiv_test", 8)):
        train_layout, val_layout = layouts[train_name], layouts[val_name]
        train_panel = np.load(out / f"{train_name}_molecules.npz")
        val_panel = np.load(out / f"{val_name}_molecules.npz")
        for subset in ("content", "rare"):
            r_train = np.flatnonzero(train_layout[subset] & (train_layout["labels"] >= 0))
            r_test = np.flatnonzero(val_layout[subset] & (val_layout["labels"] >= 0))
            if panel.startswith("DCLM"):
                draw = sample_sequences(train_layout[subset] & (train_layout["labels"] >= 0),
                                        96, rng(19))
                r_train = draw
                unit, strata = r_test // SEQ, None
            else:
                unit, strata = val_layout["docs"][r_test], val_layout["labels"][r_test]
            y, yv = train_layout["labels"][r_train], val_layout["labels"][r_test]
            inv, weights = bootstrap(unit, strata)
            summaries = {}
            for method in train_panel.files:
                x, xv = train_panel[method][r_train], val_panel[method][r_test]
                if x.ndim == 1:
                    h, hv = onehot(x), onehot(xv)
                else:
                    scaler = StandardScaler(with_mean=False).fit(x)
                    h, hv = scaler.transform(x), scaler.transform(xv)
                clf = SGDClassifier(loss="log_loss", alpha=.001, max_iter=80, random_state=SEED,
                                    tol=1e-5, class_weight="balanced", average=True)
                clf.fit(h, y)
                pred = clf.predict(hv)
                nmi, purity = semantic_chunked(yv, clusters(xv), inv, weights, n_classes)
                f1 = macro_f1(contingency(yv, pred, inv, weights, n_classes, n_classes))
                summaries[method] = dict(NMI=nmi, purity=purity, probe_macro_F1=f1)
                print(f"{panel} {subset} {method} F1={f1[0]:.4f}", flush=True)
            for method, statistics in summaries.items():
                for name, interval in statistics.items():
                    args = dict(panel=panel, cohort=subset, model=method, n=len(yv), units=weights.shape[1])
                    record(rows, interval, metric=name, **args)
                    if method.startswith("nmf_"):
                        for ref in ("top_atom", method.replace("nmf_", "random_"), method.replace("nmf_", "atoms_")):
                            record(rows, interval - summaries[ref][name], metric=name + "_delta", reference=ref, **args)
            write_rows(out / "semantic_metrics.csv", rows)


def layout_all(out):
    tokenizer, content, rare = tokenizer_and_masks()
    result = {key: dict(np.load(out / f"{key}_layout.npz")) for key in ("DEV", "EVAL")}
    for key in ("fit", "test"):
        result[f"arxiv_{key}"] = arxiv_layout(tokenizer, content, rare, key)
    return result


def ranked(scores, docs, mask):
    at = np.flatnonzero(mask & (scores > 0))
    if not len(at):
        return at
    values = scores[at]
    start = np.r_[0, np.flatnonzero(np.diff(docs[at])) + 1]
    sizes = np.diff(np.r_[start, len(at)])
    peaks = np.maximum.reduceat(values, start)
    peak_positions = np.where(values == np.repeat(peaks, sizes), at, len(scores))
    highest = np.minimum.reduceat(peak_positions, start)
    return highest[np.argsort(-peaks, kind="stable")]


def grad_selections(layouts, out):
    selected = {}
    for panel in ("EVAL", "arxiv_test"):
        layout = layouts[panel]
        docs = layout["docs"]
        if panel == "EVAL":
            folds = np.arange(len(docs)) // (len(docs) // 2)
            crossing = docs[len(docs) // 2 - 1]
            if docs[len(docs) // 2] == crossing:
                crosses = np.flatnonzero((docs.reshape(-1, SEQ) == crossing).any(1))
                folds[np.isin(np.arange(len(docs)) // SEQ, crosses)] = -1
            valid = np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")[1:] != 151645
        else:
            per_doc = np.zeros(len(layout["sample_ids"]), dtype=int)
            for cls in range(8):
                ids = np.unique(docs[layout["labels"] == cls])
                per_doc[rng(cls).permutation(ids)[:len(ids) // 2]] = 1
            folds = per_doc[docs]
            valid = layout["targets"] != 151645
        if np.intersect1d(docs[folds == 0], docs[folds == 1]).size:
            raise ValueError("Gradient folds share documents")
        with np.load(out / f"{panel}_molecules.npz") as src:
            data = dict(src)
        records = []
        for subset in ("content", "rare"):
            eligible = layout[subset] & valid
            for k in KS:
                group = [f"nmf_{k}", f"random_{k}", f"atoms_{k}"]
                for col in range(k):
                    both_folds = []
                    for fold in (0, 1):
                        mask = eligible & (folds == fold)
                        arms = [ranked(data[method][:, col], docs, mask) for method in group]
                        # For continuous bundles, each document contributes only its highest-scoring token.
                        # Cap common support across the arms before CE replay.
                        size = min(N_DOCS, *(len(a) for a in arms))
                        both_folds.append([a[:size] for a in arms])
                    if min(len(f[0]) for f in both_folds) >= MIN_DOCS:
                        records.append((subset, k, col, both_folds))
        selected[panel] = records
        print(f"{panel}: {len(records)} retained gradient comparisons", flush=True)
    return selected


def cached_gradients(layouts, selected, out):
    for panel, records in selected.items():
        positions = np.unique(np.concatenate([arm for _, _, _, folds in records for fold in folds for arm in fold]))
        if panel == "EVAL":
            tokens = np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")
            values, _, _, seqs, direct_delta = measure(tokens, positions, 8, json.loads(MANIFEST.read_text()))
        else:
            values = arxiv_gradients(Replay(), layouts[panel], positions)
        if not np.isfinite(values).all():
            raise ValueError(f"{panel} nonfinite gradients")
        if panel == "EVAL":
            with np.load(PRIOR / "native_e16_final/native_e16_gradient_events.npz") as source:
                overlap, current, old = np.intersect1d(positions, source["positions"], return_indices=True)
                a, b = values[current], source["gradient"][old].astype(np.float32)
            norm_a, norm_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            denom = norm_a * norm_b
            cos = np.divide(np.einsum("ij,ij->i", a, b), denom,
                            out=np.full_like(denom, np.nan), where=denom > 0)
            finite = np.isfinite(cos)
            audit = dict(overlapping_positions=len(overlap), finite_pairs=int(finite.sum()),
                         median_cosine=float(np.nanmedian(cos)), q01_cosine=float(np.nanquantile(cos, .01)),
                         min_cosine=float(np.nanmin(cos)), compared_sequences=seqs,
                         single_vs_joint_target_max_abs=direct_delta,
                         disagreements=[
                             dict(position=int(t), cosine=float(c), old_norm=float(nb), new_norm=float(na))
                             for t, c, na, nb in zip(overlap, cos, norm_a, norm_b) if c < .95
                         ])
            (out / "native_gradient_validation.json").write_text(json.dumps(audit, indent=2))
            if finite.sum() < 20 or audit["median_cosine"] < .995 or audit["q01_cosine"] < .95:
                raise ValueError(f"Native CE gradient replay disagrees with the frozen probe: {audit}")
        np.savez(out / f"{panel}_gradient_events.npz", positions=positions, gradients=values)
        print(f"{panel}: {len(positions)} CE gradients", flush=True)


def grad_cosines(left, right, values, positions, weight, unit, all_units):
    mean = []
    for at in (left, right):
        inverse = np.searchsorted(all_units, unit(at))
        counts = weight[:, inverse]
        picked = values[np.searchsorted(positions, at)]
        mean.append(counts.astype(np.float32) @ picked)
    num = np.einsum("ij,ij->i", *mean)
    denom = np.linalg.norm(mean[0], axis=1) * np.linalg.norm(mean[1], axis=1)
    return np.divide(num, denom, out=np.full_like(num, np.nan), where=denom > 0)


def target_overlap(weights, units, all_units, left, right, targets):
    """Cross-half probability that two selected document events predict the same token ID."""
    t, encoded = np.unique(targets[np.r_[left, right]], return_inverse=True)
    enc_l, enc_r = np.split(encoded, [len(left)])
    wl, wr = (weights[:, np.searchsorted(all_units, units(at))] for at in (left, right))
    def histogram(w, enc):
        grouped = sparse.csr_matrix((np.ones(len(enc)), (np.arange(len(enc)), enc)), shape=(len(enc), len(t)))
        return (grouped.T @ w.T).T

    total = wl.sum(axis=1) * wr.sum(axis=1)
    matching = np.einsum("ij,ij->i", histogram(wl, enc_l), histogram(wr, enc_r))
    return np.divide(matching, total, out=np.full(len(total), np.nan), where=total > 0)


def summarize_grad(layouts, selected, out):
    rows, support_rows = [], []
    for panel, records in selected.items():
        with np.load(out / f"{panel}_gradient_events.npz") as raw:
            grads, positions = raw["gradients"], raw["positions"]
        targets = (np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")[1:] if panel == "EVAL"
                   else layouts[panel]["targets"])
        def unit(at):
            if panel == "EVAL":
                return at // SEQ
            return layouts[panel]["docs"][at]
        for subset in ("content", "rare"):
            for k in KS:
                eligible = [(idx, folds) for name, kk, idx, folds in records if name == subset and kk == k]
                if not eligible:
                    continue
                units = np.unique(np.concatenate([unit(a) for _, folds in eligible for fold in folds for a in fold]))
                _, weights = bootstrap(units)
                methods = (f"nmf_{k}", f"random_{k}", f"atoms_{k}")
                entries = {key: [] for key in methods}
                target_entries = {key: [] for key in methods}
                for index, folds in eligible:
                    for i, key in enumerate(methods):
                        l, r = folds[0][i], folds[1][i]
                        value = grad_cosines(l, r, grads, positions, weights, unit, units)
                        entries[key].append(value)
                        target_entries[key].append(target_overlap(weights, unit, units, l, r, targets))
                        support_rows.append(dict(panel=panel, cohort=subset, k=k, molecule=index,
                                                 arm=key, docs_left=len(l), docs_right=len(r), cosine=value[0]))
                estimates = {method: np.nanmedian(np.stack(v), axis=0) for method, v in entries.items()}
                for name, values in estimates.items():
                    common = dict(panel=panel, cohort=subset, model=name, n=len(eligible), units=len(units))
                    record(rows, values, metric="gradient_median_cosine", **common)
                    target_scores = np.nanmedian(np.stack(target_entries[name]), axis=0)
                    record(rows, target_scores, metric="gradient_same_target_pair_fraction", **common)
                    if name.startswith("nmf_"):
                        for ref in methods[1:]:
                            record(rows, values - estimates[ref], metric="gradient_median_cosine_delta",
                                   reference=ref, **common)
                        if panel == "EVAL":
                            record(rows, values - .033, metric="gradient_median_cosine_delta",
                                   reference="historical_0.033_fixed", **common)
    write_rows(out / "gradient_metrics.csv", rows)
    write_rows(out / "gradient_support.csv", support_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "infer", "infer-arxiv", "semantic", "grad", "grad-summary"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.mode == "fit":
        fit(args.out)
    elif args.mode in ("infer", "infer-arxiv"):
        splits = ("DEV", "EVAL", "arxiv_fit", "arxiv_test") if args.mode == "infer" else ("arxiv_fit", "arxiv_test")
        for split in splits:
            infer(args.out, split)
    else:
        layouts = layout_all(args.out)
        if args.mode == "semantic":
            semantic(args.out, layouts)
        else:
            selected = grad_selections(layouts, args.out)
            if args.mode == "grad":
                cached_gradients(layouts, selected, args.out)
            summarize_grad(layouts, selected, args.out)
