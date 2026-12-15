"""Held-out PCA of actual per-group SAE reconstructions, compared at fixed rank."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from structure_io import MODELS, ROOT, as_batch, binary, load_events, round_directory, save_csv

RANKS = (8, 16, 32, 64, 128, 256, 384, 512, 768)


def decoder_slice(x, decoder, ids):
    return x[:, ids] @ np.ascontiguousarray(decoder[ids], dtype=np.float32)


def covariance_basis(x, rank):
    cov = (x.T @ x).astype(np.float64)
    _, vectors = linalg.eigh(cov, subset_by_index=[len(cov)-rank, len(cov)-1],
                            driver="evr", check_finite=False, overwrite_a=True)
    return np.ascontiguousarray(vectors[:, ::-1], dtype=np.float32)


def select_rows(x, docs, seq, limit, seed):
    if x.shape[0] <= limit:
        return x, np.repeat(np.arange(len(docs)), seq), np.arange(x.shape[0])
    rng = np.random.default_rng(seed)
    slots = rng.permutation(seq)
    # Retain broad document support before allocating additional positions.
    available = np.arange(len(docs))[:, None] * seq + slots[None, :]
    idx = available[rng.permutation(len(docs))].T.reshape(-1)[:limit]
    idx.sort()
    return x[idx], idx // seq, idx


def randomized_partition(labels, x, seed):
    ids = np.flatnonzero(labels >= 0)
    freq = x.getnnz(axis=0)
    energy = np.asarray(x.power(2).sum(axis=0)).ravel()
    rng = np.random.default_rng(seed)
    random = labels.copy()
    for fa in np.array_split(ids[np.lexsort((energy[ids], freq[ids]))], 10):
        for ea in np.array_split(fa[np.argsort(energy[fa], kind="stable")], 5):
            random[ea] = rng.permutation(labels[ea])
    return random


def doc_energy(claims, doc, size):
    return np.bincount(doc, claims, minlength=size)


def assess(decoder, x, y, ydoc, docs, labels, global_basis, ranks, branch, collect=False):
    size = len(docs)
    centered = np.zeros(size)
    total = np.zeros(size)
    local = np.zeros((size, len(ranks)))
    global_comparison = np.zeros_like(local)
    group_stats = []
    group_basis, group_coords, group_ids = [], [], []
    group_active = []
    for gid in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == gid)
        train = decoder_slice(x, decoder, ids)
        test = decoder_slice(y, decoder, ids)
        use_train = x[:, ids].getnnz(axis=1) > 0
        use_test = y[:, ids].getnnz(axis=1) > 0
        ntrain, ntest = int(use_train.sum()), int(use_test.sum())
        if not ntest:
            continue
        tdoc = ydoc[use_test]
        b = test[use_test]
        norm_before = np.einsum("ij,ij->i", b, b)
        raw_total = doc_energy(norm_before, tdoc, size)
        total += raw_total
        if ntrain < 16:
            centered += raw_total
            group_stats.append(dict(branch=branch, group=int(gid), features=len(ids),
                                    train_active=ntrain, holdout_active=ntest, rank=0,
                                    centered_energy=raw_total.sum(), raw_energy=raw_total.sum(),
                                    captured=0, global_captured=0))
            continue
        a = train[use_train]
        mu = a.mean(axis=0, dtype=np.float64).astype(np.float32)
        a -= mu
        b -= mu
        fit_rank = min(ranks[-1], len(ids), ntrain-1, decoder.shape[1])
        basis = covariance_basis(a, fit_rank)
        coords = b @ basis
        captured = np.square(coords).cumsum(axis=1)
        globalc = np.square(b @ global_basis).cumsum(axis=1)
        norms = np.einsum("ij,ij->i", b, b)
        centered_group = doc_energy(norms, tdoc, size)
        centered += centered_group
        for rindex, rank in enumerate(ranks):
            part = doc_energy(captured[:, min(rank, fit_rank)-1], tdoc, size)
            glob = doc_energy(globalc[:, rank-1], tdoc, size)
            local[:, rindex] += part
            global_comparison[:, rindex] += glob
            group_stats.append(dict(branch=branch, group=int(gid), features=len(ids),
                                    train_active=ntrain, holdout_active=ntest, rank=rank,
                                    centered_energy=centered_group.sum(), raw_energy=raw_total.sum(),
                                    captured=part.sum(), global_captured=glob.sum()))
        if collect:
            group_ids.append(gid)
            group_basis.append(np.pad(basis[:, :16], ((0, 0), (0, max(0, 16-basis.shape[1])))))
            coord = np.zeros((len(use_test), 16), dtype=np.float32)
            coord[use_test, :min(16, coords.shape[1])] = coords[:, :16]
            group_coords.append(coord)
            group_active.append(use_test)
        del train, test, b, a, captured, globalc
    if centered.sum() == 0:
        raise ValueError("group PCA sees no finite reconstruction energy")
    return dict(centered=centered, total=total, captured=local, global_captured=global_comparison,
                per_group=group_stats, group_basis=group_basis, group_coords=group_coords,
                group_active=group_active, group_ids=group_ids)


def ratios(num, den, weights=None):
    if weights is None:
        return num.sum(axis=0) / den.sum()
    return (weights @ num) / (weights @ den)[:, None]


def run(model, scale, method, limit_train, limit_test, n_shuffle, b_reps, test_split):
    root_data = round_directory(scale)
    out = ROOT / "structure" / (scale if test_split == "fresh" else f"{scale}_{test_split}")
    out.mkdir(parents=True, exist_ok=True)
    decoder = np.load(ROOT / f"{model}_decoder.npy", mmap_mode="r")
    width, d_model = decoder.shape
    labels_file = ROOT / "routing" / scale / f"{model}_labels.npz"
    with np.load(labels_file) as z:
        labels = z[method].astype(np.int32)
        requested_discovery = z["discovery_docs"]
        requested_holdout = z["holdout_docs"]
    if len(labels) != width or np.intersect1d(requested_discovery, requested_holdout).size:
        raise ValueError("Labels and document split failed identity check")
    bx, bd, bs = load_events(root_data, model, "build", width)
    fx, fd, fs = load_events(root_data, model, test_split, width)
    if test_split != "fresh":
        requested_holdout = fd
    if np.intersect1d(requested_discovery, requested_holdout).size:
        raise ValueError("Holdout overlaps discovery")
    bx = as_batch(bx, bd, bs, requested_discovery)
    fx = as_batch(fx, fd, fs, requested_holdout)
    xf, _, train_idx = select_rows(bx, requested_discovery, bs, limit_train, 111)
    yf, yd, test_idx = select_rows(fx, requested_holdout, fs, limit_test, 222)
    ranks = sorted({min(d_model, rank) for rank in RANKS})
    ids = np.flatnonzero(labels >= 0)
    total_x = decoder_slice(xf, decoder, ids)
    training_mean = total_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    total_x -= training_mean
    global_basis = covariance_basis(total_x, ranks[-1])
    del total_x
    pr = assess(decoder, xf, yf, yd, requested_holdout, labels, global_basis, ranks, "observed", True)
    nulls = []
    for i in range(n_shuffle):
        nl = randomized_partition(labels, bx, 804+i)
        nulls.append(assess(decoder, xf, yf, yd, requested_holdout, nl, global_basis, ranks, f"random_{i}"))
    print(f"{model} {scale}/{method} per-group eigensystems done", flush=True)
    points = {
        "observed": ratios(pr["captured"], pr["centered"]),
        "global": ratios(pr["global_captured"], pr["centered"]),
        "random": np.mean([ratios(n["captured"], n["centered"]) for n in nulls], axis=0),
    }
    rng = np.random.default_rng(1203)
    n_docs = len(requested_holdout)
    w = rng.multinomial(n_docs, np.ones(n_docs) / n_docs, size=b_reps)
    replicas = {
        "observed": ratios(pr["captured"], pr["centered"], w),
        "global": ratios(pr["global_captured"], pr["centered"], w),
        "random": np.mean([ratios(n["captured"], n["centered"], w) for n in nulls], axis=0),
    }
    rows = []
    for scheme in points:
        for i,r in enumerate(ranks):
            delta = replicas["observed"][:, i] - replicas[scheme][:, i]
            lo, hi = np.percentile(replicas[scheme][:,i], [2.5,97.5])
            dlo, dhi = np.percentile(delta, [2.5,97.5])
            rows.append(dict(model=model, scale=scale, method=method, scheme=scheme, rank=r,
                             d_model=d_model, min_train_tokens=16, fitted_tokens=len(train_idx),
                             scored_tokens=len(test_idx), fitted_docs=len(np.unique(train_idx//bs)),
                             scored_docs=len(np.unique(yd)), assigned_features=len(ids),
                             groups=len(np.unique(labels[labels>=0])), retained=points[scheme][i],
                             lo=lo, hi=hi, gap_vs_observed=points["observed"][i]-points[scheme][i],
                             gap_lo=dlo, gap_hi=dhi))
    meta = {}
    for scheme, p in points.items():
        above = np.flatnonzero(p >= .9)
        meta[scheme] = dict(rank90_grid=int(ranks[above[0]]) if len(above) else None,
                            rank90_lower_bound=ranks[above[0]-1] if len(above) and above[0]>0 else
                            (ranks[-1] if not len(above) else 0), last_test_rank=ranks[-1])
    p = out / f"{model}_pca_{method}"
    save_csv(p.with_suffix(".csv"), rows)
    save_csv(p.with_name(p.name+"_groups.csv"), pr["per_group"] + sum([n["per_group"] for n in nulls], []))
    p.with_name(p.name+"_metadata.json").write_text(json.dumps(dict(
        rank90=meta, centering="Per-group mean fit on its active training positions, same mean used in the global basis comparison.",
        denominator="Sum of centered reconstruction energy across groups, including cross-feature terms within groups. Includes low-support groups as zero recovered energy; conditional on group activation.",
        uncertainty=f"n={b_reps} paired document resamples; conditional on fixed discovered groups, bases and held-out positions. The random arm averages {n_shuffle} fixed matched shuffles.",
        native_source=str(root_data), heldout_split=test_split, route_labels=str(labels_file),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+ "\n")
    np.savez_compressed(p.with_name(p.name+"_paired.npz"), docs=requested_holdout,
                        document_index=yd, test_positions=test_idx, train_positions=train_idx, ranks=ranks,
                        observed_centered=pr["centered"], observed_raw=pr["total"], observed=pr["captured"],
                        global_captured=pr["global_captured"], random_centered=[n["centered"] for n in nulls],
                        random_captured=[n["captured"] for n in nulls])
    if pr["group_basis"]:
        np.savez_compressed(p.with_name(p.name+"_rank16_coordinates.npz"),
                            basis=np.stack(pr["group_basis"]), coordinates=np.stack(pr["group_coords"]),
                            active=np.stack(pr["group_active"]), groups=np.asarray(pr["group_ids"]),
                            document_index=yd, docs=requested_holdout,
                            test_positions=test_idx)
    print(model, scale, method, meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--method", default="token_ppmi_doc")
    parser.add_argument("--fit", type=int, default=8192)
    parser.add_argument("--heldout", type=int, default=12288)
    parser.add_argument("--shuffle", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=800)
    parser.add_argument("--test-split", default="fresh", choices=["fresh", "fresh_independent"])
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        for model in args.models:
            run(model, args.scale, args.method, args.fit, args.heldout, args.shuffle, args.bootstrap,
                args.test_split)
