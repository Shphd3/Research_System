"""Hold-out test of Hengjie's audience crossing with disjoint SAE halves."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from structure_io import MODELS, ROOT, binary, load_events, round_directory, save_csv


def context_fit(build, holdout, count, seed, dimensions=48):
    """Fit only on the first dictionary half in discovery documents."""
    rng = np.random.default_rng(seed)
    freq = build.getnnz(axis=0)
    vocab = (freq >= 20) & (freq <= .25 * build.shape[0])
    idf = np.log(build.shape[0] / (1 + freq[vocab])).astype(np.float32)
    build = normalize(build[:, vocab].multiply(idf))
    holdout = normalize(holdout[:, vocab].multiply(idf))
    d = min(dimensions, build.shape[1] - 1)
    if d < 2:
        raise ValueError("Too few first-half context coordinates")
    fit_rows = np.flatnonzero(build.getnnz(axis=1))
    fit_rows = rng.choice(fit_rows, min(len(fit_rows), 32000), replace=False)
    svd = TruncatedSVD(n_components=d, n_iter=4, random_state=seed).fit(build[fit_rows])
    coords = normalize(svd.transform(build[fit_rows]))
    kmeans = MiniBatchKMeans(n_clusters=count, random_state=seed, n_init=4, batch_size=1024)
    kmeans.fit(coords)
    prediction = np.full(holdout.shape[0], -1, dtype=np.int16)
    available = np.flatnonzero(holdout.getnnz(axis=1))
    for rows in np.array_split(available, 1 + len(available) // 16000):
        if len(rows):
            prediction[rows] = kmeans.predict(normalize(svd.transform(holdout[rows])))
    return prediction, int(vocab.sum()), len(fit_rows)


def supports(counts, sizes, coverage, norm):
    mass = counts.copy()
    if norm == "context_rate":
        mass /= np.maximum(sizes, 1)
    order = np.argsort(-mass, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    rank = np.minimum((cum < coverage * mass.sum(axis=1)[:, None]).sum(axis=1) + 1,
                      mass.shape[1])
    rank[mass.sum(axis=1) == 0] = 0
    support = np.zeros_like(mass, dtype=bool)
    np.put_along_axis(support, order, np.arange(mass.shape[1])[None, :] < rank[:, None], axis=1)
    return support, rank


def pair_metrics(mask, left, right):
    overlap = np.logical_and(mask[left], mask[right]).sum(axis=1)
    sizes = mask.sum(axis=1)
    smaller = np.minimum(sizes[left], sizes[right])
    # Keep the PDF's nontrivial audience restriction.
    valid = (smaller >= 2) & (np.maximum(sizes[left], sizes[right]) < mask.shape[1])
    ov, small = overlap[valid], smaller[valid]
    if not len(ov):
        return np.full(3, np.nan), 0
    return np.array([(ov == 0).mean(), (ov == small).mean(),
                     ((ov > 0) & (ov < small)).mean()]), int(valid.sum())


def same_size_null(sizes, random_order):
    null = np.zeros_like(random_order, dtype=bool)
    np.put_along_axis(null, random_order, np.arange(null.shape[1])[None, :] < sizes[:, None], axis=1)
    return null


def event_tables(x, context, count, documents, seq):
    occupied = np.flatnonzero(context >= 0)
    hot = sp.csr_matrix((np.ones(len(occupied), np.float32), (context[occupied], occupied)),
                        shape=(count, x.shape[0]))
    counts = (hot @ x).toarray().T
    ctx_docs = np.bincount((occupied // seq) * count + context[occupied],
                           minlength=documents * count).reshape(documents, count)
    tokens, cols = x.nonzero()
    keep = context[tokens] >= 0
    tokens, cols = tokens[keep], cols[keep]
    doc_events = sp.csr_matrix((np.ones(len(tokens), np.float32),
                                (tokens // seq, cols * count + context[tokens])),
                               shape=(documents, x.shape[1] * count))
    return counts, ctx_docs, doc_events


def run(model, scale, count, seeds, bootstrap, max_features, test_split):
    data = round_directory(scale)
    width = np.load(ROOT / f"{model}_decoder.npy", mmap_mode="r").shape[0]
    build, bd, build_seq = load_events(data, model, "build", width)
    holdout, docs, seq = load_events(data, model, test_split, width)
    if np.intersect1d(bd, docs).size or build_seq != seq:
        raise ValueError("Build and holdout are overlapping or mismatched")
    x, y = binary(build), binary(holdout)
    frequency = x.getnnz(axis=0)
    out = ROOT / "structure" / (scale if test_split == "fresh" else f"{scale}_{test_split}")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    support_rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        a, b = np.array_split(rng.permutation(width), 2)
        context, vocab_size, fit_tokens = context_fit(x[:, a], y[:, a], count, seed)
        seen = y[context >= 0].getnnz(axis=0)
        candidate = b[(frequency[b] >= 40) & (seen[b] >= 40)]
        # Deterministic sample of features for the pairwise diagnostic.
        candidate = np.sort(rng.choice(candidate, min(max_features, len(candidate)), replace=False))
        if len(candidate) < 20:
            raise ValueError(f"Too few measured second-half features for {model}/{scale}")
        counts, ctx_docs, doc_events = event_tables(y[:, candidate], context, count, len(docs), seq)
        left, right = rng.integers(len(candidate), size=(2, 24000))
        distinct = left != right
        left, right = left[distinct], right[distinct]
        orders = np.stack([np.argsort(rng.random(counts.shape), axis=1) for _ in range(8)])
        sizes = ctx_docs.sum(axis=0)
        # Rare supports contract under an ordinary with-replacement bootstrap
        # because only about 63% of document identities remain. Use local
        # delete-document stability and report the observed drift separately.
        kept = int(.875 * len(docs))
        w = np.zeros((bootstrap, len(docs)), dtype=np.float32)
        for row in w:
            row[rng.choice(len(docs), kept, replace=False)] = 1
        boot_counts = (doc_events.T.tocsr() @ w.T).T.reshape(bootstrap, *counts.shape)
        boot_sizes = w @ ctx_docs
        np.savez_compressed(out / f"{model}_audience_{count}_{seed}.npz", context=context, docs=docs,
                            features=candidate, counts=counts, contexts_per_doc=ctx_docs,
                            first_half=a, pair_left=left, pair_right=right)
        for norm in ("context_rate", "token_events"):
            for coverage in (.5, .8, .95):
                support, size = supports(counts, sizes, coverage, norm)
                real, n_pairs = pair_metrics(support, left, right)
                null = np.nanmean([pair_metrics(same_size_null(size, order), left, right)[0]
                                   for order in orders], axis=0)
                obs = []
                diffs = []
                for i in range(bootstrap):
                    ss, nn = supports(boot_counts[i], boot_sizes[i], coverage, norm)
                    bb, _ = pair_metrics(ss, left, right)
                    rr, _ = pair_metrics(same_size_null(nn, orders[i % len(orders)]), left, right)
                    obs.append(bb[2])
                    diffs.append(bb[2] - rr[2])
                rmed, dmed = np.nanmedian(obs), np.nanmedian(diffs)
                rel_scale = np.sqrt(kept / (len(docs) - kept))
                rlo, rhi = np.clip(real[2] + rel_scale*(np.nanpercentile(obs, [2.5, 97.5])-rmed), 0, 1)
                gap = real[2] - null[2]
                dlo, dhi = np.clip(gap + rel_scale*(np.nanpercentile(diffs, [2.5, 97.5])-dmed), -1, 1)
                results.append(dict(model=model, scale=scale, seed=seed, contexts=count,
                                    norm=norm, coverage=coverage, train_docs=len(bd), test_docs=len(docs),
                                    train_tokens=build.shape[0], fitted_context_tokens=fit_tokens,
                                    heldout_tokens=holdout.shape[0], labeled_tokens=int((context >= 0).sum()),
                                    context_features=vocab_size, measured_features=len(candidate),
                                    diagnostic_pairs=n_pairs, median_support=float(np.median(size)),
                                    average_support=float(np.mean(size)), disjoint=real[0], nested=real[1],
                                    crossing=real[2], crossing_lo=rlo, crossing_hi=rhi,
                                    null_crossing=null[2], crossing_gap=gap,
                                    crossing_gap_lo=dlo, crossing_gap_hi=dhi,
                                    subsample_docs=kept, subsample_median=rmed, subsample_gap_median=dmed))
                for f, active, s in zip(candidate, counts.sum(axis=1), size):
                    support_rows.append(dict(model=model, scale=scale, seed=seed, contexts=count,
                                             norm=norm, coverage=coverage, feature=f,
                                             train_frequency=frequency[f], test_frequency=int(active),
                                             audience_size=int(s)))
        print(f"{model} {scale} supports fitted contexts={count} split={seed}", flush=True)
    suffix = f"{count}" if len(seeds) > 1 else f"{count}_{seeds[0]}"
    save_csv(out / f"{model}_audience_{suffix}.csv", results)
    save_csv(out / f"{model}_audience_features_{suffix}.csv", support_rows)
    meta = dict(model=model, scale=scale, holdout_split=test_split,
                docs_build=bd.tolist(), docs_holdout=docs.tolist(),
                support_minimum_events_in_each_split=40, dictionary_splits=seeds, contexts=count,
                random_support_draws=8, delete_document_draws=bootstrap,
                uncertainty_scope=("Fixed context mapping and measured feature pairs. Central 95% descriptive, "
                                   "re-centered delete-document stability bands, not nominal confidence intervals. "
                                   "Each draw retains 87.5% distinct heldout documents, and deviations are "
                                   "scaled by sqrt(kept/deleted). Full sample point uses eight size-matched null draws."),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / f"{model}_audience_{suffix}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[107, 211])
    parser.add_argument("--contexts", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--max-features", type=int, default=1024)
    parser.add_argument("--test-split", default="fresh", choices=["fresh", "fresh_independent"])
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        for model in args.models:
            run(model, args.scale, args.contexts, args.seeds, args.bootstrap, args.max_features, args.test_split)
