"""Discover single-membership Qwen SAE feature groups without reading holdout activations."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')
BASE_METHODS = ('token_ppmi', 'geometry', 'frequency', 'audience', 'hybrid', 'doc_ppmi', 'window_ppmi',
                'hierarchical', 'hifer')


def column_sum(matrix):
    return np.asarray(matrix.sum(axis=0)).ravel()


def read_split(path, width):
    with np.load(path) as payload:
        indices = payload['j']
        values = payload['v']
        docs = payload['docs']
    if indices.shape != values.shape or len(docs) != len(indices) or not np.all(np.isfinite(values)):
        raise ValueError(f'Unexpected activation shape or value in {path}')
    length = indices.shape[1]
    valid = values.reshape(-1, values.shape[-1]) > 0
    count = valid.sum(axis=1)
    active_ids = indices.reshape(valid.shape)[valid]
    coefficients = values.reshape(valid.shape)[valid].astype(np.float32)
    indptr = np.r_[0, np.cumsum(count)]
    energy = sparse.csr_matrix((coefficients**2, active_ids, indptr), shape=(len(count), width))
    energy.sum_duplicates()
    energy.sort_indices()
    energy.eliminate_zeros()
    return energy, docs, length


def binary(matrix):
    result = matrix.copy()
    result.data.fill(1)
    return result


def doc_rows(n_docs, length):
    n = n_docs * length
    return sparse.csr_matrix((np.ones(n, dtype=np.float32), np.arange(n), np.arange(n_docs + 1) * length),
                             shape=(n_docs, n))


def membership(labels, n_groups):
    mask = labels >= 0
    return sparse.csr_matrix((np.ones(mask.sum(), dtype=np.float32), (np.flatnonzero(mask), labels[mask])),
                             shape=(len(labels), n_groups))


def feature_cohorts(events, documents, minimum_events=20, minimum_documents=10, shared_threshold=.20):
    event_counts = column_sum(events)
    doc_counts = column_sum(documents)
    shared = doc_counts > shared_threshold * documents.shape[0]
    supported = (event_counts >= minimum_events) & (doc_counts >= minimum_documents) & ~shared
    eligible = np.flatnonzero(supported)
    order = eligible[np.lexsort((eligible, event_counts[eligible]))]
    tail_ids, core = np.array_split(order, 2)
    tail = np.zeros(events.shape[1], dtype=bool)
    tail[tail_ids] = True
    # All tail cohorts count a feature in the holdout denominator even if it has no label.
    return core, tail, shared, supported, event_counts, doc_counts


def group_graph(x, window=None):
    """Positive PMI with five-count support and 40 strongest neighbors per feature."""
    x = x.tocsr()
    if window is None:
        y = x
    else:
        # Baseline follows the prior Qwen within-document +/- window construction.
        length = window
        position = np.arange(x.shape[0]).reshape(-1, length)
        center = np.concatenate([position[:, max(0, -d):min(length, length-d)].ravel()
                                 for d in range(-4, 5)])
        neighbor = np.concatenate([position[:, max(0, d):min(length, length+d)].ravel()
                                   for d in range(-4, 5)])
        adj = sparse.csr_matrix((np.ones(len(center), dtype=np.float32), (center, neighbor)),
                                shape=(x.shape[0], x.shape[0]))
        y = (adj @ x).tocsr()
    marginal_x = column_sum(x)
    marginal_y = column_sum(y)
    xt = x.T.tocsr()
    neighbors = min(x.shape[1]-1, 40)
    blocks = []
    for offset in range(0, x.shape[1], 160):
        stop = min(offset+160, x.shape[1])
        observed = (xt[offset:stop] @ y).toarray()
        expected = np.maximum(1, marginal_x[offset:stop, None] * marginal_y[None, :])
        scores = np.log(np.maximum(1, observed * x.shape[0] / expected))
        scores[observed < 5] = 0
        scores[np.arange(stop-offset), np.arange(offset, stop)] = 0
        chosen = np.argpartition(scores, -neighbors, axis=1)[:, -neighbors:]
        weights = np.take_along_axis(scores, chosen, axis=1)
        blocks.append(sparse.csr_matrix((weights.ravel(), chosen.ravel(),
                                        np.arange(stop-offset+1)*neighbors), shape=scores.shape))
    graph = sparse.vstack(blocks, format='csr')
    graph.eliminate_zeros()
    return graph.maximum(graph.T)


def spectral_embedding(graph, n_groups):
    degree = np.asarray(graph.sum(axis=1)).ravel()
    keep = np.flatnonzero(degree > 0)
    reduced = graph[keep][:, keep]
    _, comp = connected_components(reduced, directed=False)
    keep = keep[comp == np.bincount(comp).argmax()]
    if len(keep) <= n_groups:
        raise ValueError('Not enough connected core features for spectral group fit')
    inverse = sparse.diags(1 / np.sqrt(degree[keep]))
    norm = (inverse @ graph[keep][:, keep] @ inverse).astype(np.float64)
    _, e = eigsh(norm, k=n_groups, which='LA', tol=1e-5, maxiter=5000,
                 v0=np.random.default_rng(42).normal(size=len(keep)))
    e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)
    return keep, e.astype(np.float32)


def cluster(features, n_groups):
    return KMeans(n_clusters=n_groups, n_init=5, random_state=119).fit_predict(features)


def normalized(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-9)


def attach_tokens(events, labels, eligible, n_groups):
    """Use only discovery tokens to attach features to visible groups by smoothed lift."""
    visible = events @ membership(labels, n_groups)
    visible.data.fill(1)
    totals = column_sum(visible)
    mass = (events.T @ visible).toarray()
    base = column_sum(events) / events.shape[0]
    probability = (mass + 20*base[:, None]) / (totals + 20)
    can_attach = eligible & (labels < 0) & (mass.max(axis=1) >= 3)
    full = labels.copy()
    full[can_attach] = probability[can_attach].argmax(axis=1)
    return full


def attach_docs(doc_events, labels, eligible, n_groups):
    """1126 document-vote tail extension, with frozen base group membership."""
    active = binary(doc_events)
    voters = membership(labels, n_groups)
    votes = (doc_events @ voters).toarray()
    totals = votes.sum(axis=0)
    normalized_votes = votes / totals.clip(1)
    has_vote = normalized_votes.max(axis=1) > 0
    winners = normalized_votes[has_vote].argmax(axis=1)
    one_hot = membership(winners, n_groups)
    counts = (active[has_vote].T @ one_hot).toarray()
    baseline = counts.sum(axis=1) / max(len(winners), 1)
    prevalence = (counts + 20*baseline[:, None]) / (np.bincount(winners, minlength=n_groups) + 20)
    best = prevalence.argmax(axis=1)
    sorted_prob = np.sort(prevalence, axis=1)
    ratio = sorted_prob[:, -1] / sorted_prob[:, -2].clip(1e-12)
    supported = eligible & (labels < 0) & (counts.sum(axis=1) >= 10)
    full = labels.copy()
    conservative = labels.copy()
    full[supported] = best[supported]
    confident = supported & (ratio >= 1.25)
    conservative[confident] = best[confident]
    return full, conservative


def hifer_attach(events, labels, candidate, n_groups):
    """Use measured HIFER-style conditional thresholds for tail-to-core links."""
    out = labels.copy()
    roots = np.flatnonzero(labels >= 0)
    totals = column_sum(events)
    xt = events.T.tocsr()
    for children in np.array_split(np.flatnonzero(candidate & (labels < 0)), 128):
        if not len(children):
            continue
        observed = (xt[children] @ events[:, roots]).toarray()
        prior = totals[roots] / events.shape[0]
        forward = observed / totals[children, None].clip(1)
        reverse = observed / totals[roots].clip(1)
        lift = forward / prior.clip(1e-9)
        allowed = (forward >= .8) & (reverse <= .2) & (lift >= 5) & (observed >= 5)
        weight = np.where(allowed, lift, 0)
        assigned = weight.max(axis=1) > 0
        out[children[assigned]] = labels[roots[weight[assigned].argmax(axis=1)]]
    return out


def fit_one(events, length, dec, n_groups, requested):
    reducer = doc_rows(events.shape[0] // length, length)
    doc_events = (reducer @ events).tocsr()
    docs = binary(doc_events)
    core, tail, shared, eligible, counts, doc_counts = feature_cohorts(events, docs)
    if len(core) < 4*n_groups:
        raise ValueError(f'Only {len(core)} core features for {n_groups} requested groups')
    keep = core[np.argsort(counts[core], kind='stable')[-12_000:]]
    activation = events[:, keep]
    token_graph = None
    if set(requested) & {'token_ppmi', 'hybrid', 'hifer'}:
        token_graph = spectral_embedding(group_graph(activation), n_groups)
    roots = {}
    base = {}
    for name in requested:
        labels = np.full(events.shape[1], -1, dtype=np.int16)
        if name in ('token_ppmi', 'hifer', 'hybrid'):
            use, coords = token_graph
            ids = keep[use]
            if name == 'hybrid':
                geometry = TruncatedSVD(n_components=16, random_state=9).fit_transform(dec[ids])
                coords = np.column_stack((coords, normalized(geometry)))
            labels[ids] = cluster(coords, n_groups)
        elif name in ('doc_ppmi', 'window_ppmi'):
            data = docs[:, keep] if name == 'doc_ppmi' else activation
            use, coords = spectral_embedding(group_graph(data, length if name == 'window_ppmi' else None), n_groups)
            labels[keep[use]] = cluster(coords, n_groups)
        elif name == 'frequency':
            for group, items in enumerate(np.array_split(keep, n_groups)):
                labels[items] = group
        elif name == 'geometry':
            centers = normalized(dec[keep])
            labels[keep] = cluster(centers, n_groups)
        elif name == 'audience':
            matrix = docs[:, keep].T.tocsr()
            embedding = TruncatedSVD(n_components=24, random_state=9).fit_transform(matrix)
            labels[keep] = cluster(normalized(embedding), n_groups)
        elif name == 'hierarchical':
            matrix = docs[:, keep].T.tocsr()
            vectors = normalized(TruncatedSVD(n_components=24, random_state=9).fit_transform(matrix))
            parent = cluster(vectors, 2)
            for side in (0, 1):
                here = parent == side
                labels[keep[here]] = side*(n_groups//2) + cluster(vectors[here], n_groups//2)
        roots[name] = labels
        if name == 'hifer':
            base[name] = hifer_attach(events, labels, eligible, n_groups)
        elif name == 'token_ppmi':
            base[name] = attach_tokens(events, labels, eligible, n_groups)
            base['token_ppmi_doc'], base['token_ppmi_doc_conservative'] = attach_docs(
                doc_events, labels, eligible, n_groups)
        elif name == 'geometry':
            ids = np.flatnonzero(eligible & (labels < 0))
            center = np.stack([normalized(dec[labels == g]).mean(axis=0) for g in range(n_groups)])
            complete = labels.copy()
            complete[ids] = (normalized(dec[ids]) @ normalized(center).T).argmax(axis=1)
            base[name] = complete
        else:
            base[name] = attach_docs(doc_events, labels, eligible, n_groups)[0]
    return base, roots, dict(tail=tail, shared=shared, eligible=eligible, event_counts=counts,
                             doc_counts=doc_counts, core=core, retained_core=keep)


def save_npz(path, **values):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def fit_round(data, target, model, n_groups, requested, frozen_path):
    decoder_path = data / f'{model}_decoder.npy'
    if not decoder_path.exists():
        decoder_path = ROOT / decoder_path.name
    dec = np.load(decoder_path, mmap_mode='r')
    build, docs, length = read_split(data / f'{model}_build.npz', len(dec))
    rep, rep_docs, check_len = read_split(data / f'{model}_replicate.npz', len(dec))
    with np.load(data / f'{model}_fresh.npz') as payload:
        holdout = payload['docs']
    assert length == check_len
    assert len(np.unique(np.r_[docs, rep_docs, holdout])) == len(docs) + len(rep_docs) + len(holdout)
    discovery, core, stats = fit_one(binary(build), length, dec, n_groups, requested)
    # The actual coefficients form separate energy-matched permutation strata.
    energy = column_sum(build)
    del build
    target.mkdir(exist_ok=True, parents=True)
    frozen = stats['tail']
    if frozen_path is not None:
        with np.load(frozen_path / f'{model}_labels.npz') as frozen_data:
            frozen = frozen_data['tail_frozen']
    save_npz(target / f'{model}_labels.npz', **discovery,
             **{f'core__{name}': value for name, value in core.items()},
             discovery_docs=docs, replicate_docs=rep_docs, holdout_docs=holdout, tail_refit=stats['tail'],
             tail_frozen=frozen, n_groups=n_groups, feature_energy=energy, **stats)
    print(f'{model} {len(docs)} documents: initial labels finished at {target}', flush=True)
    replication, rep_core, rep_stats = fit_one(binary(rep), length, dec, n_groups, requested)
    save_npz(target / f'{model}_replicate.npz', **replication,
             **{f'core__{name}': value for name, value in rep_core.items()}, **rep_stats)
    provenance = dict(data=str(data), decoder=str(decoder_path), methods=list(discovery), groups=n_groups,
                      min_events=20, min_documents=10, shared_document_rate=.20,
                      build_documents=len(docs), replicate_documents=len(rep_docs), holdout_documents=len(holdout),
                      frozen_mirrored_from=str(frozen_path) if frozen_path else None)
    (target / f'{model}_fit.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=ROOT / 'routing' / 'pilot')
    parser.add_argument('--models', nargs='+', default=['qwen3', 'qwen35'])
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--methods', nargs='+', choices=BASE_METHODS, default=list(BASE_METHODS))
    parser.add_argument('--frozen', type=Path)
    args = parser.parse_args()
    if args.groups < 4 or args.groups % 2:
        parser.error('--groups must be even and at least four')
    for m in args.models:
        fit_round(args.data, args.out, m, args.groups, args.methods, args.frozen)
