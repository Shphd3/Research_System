from __future__ import annotations

import numpy as np

_ROW_CHUNK = 65536
_PAIR_BUDGET = 4_000_000


def packed_gram(x: np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(x)
    n_rows, k_cols = arr.shape
    dim = int(dim)
    dim64 = np.int64(dim)
    dim2 = dim * dim

    diag = np.zeros(dim, dtype=np.float64)
    upper_flat = np.zeros(dim2, dtype=np.float64)

    max_pairs_per_row = k_cols * (k_cols - 1) // 2
    if max_pairs_per_row > 0:
        buf_cap = min(_PAIR_BUDGET, n_rows * max_pairs_per_row)
        if buf_cap < max_pairs_per_row:
            buf_cap = max_pairs_per_row
        buf = np.empty(buf_cap, dtype=np.int64)
        buf_pos = 0
        triu_cache = {}

    for r0 in range(0, n_rows, _ROW_CHUNK):
        sorted_chunk = np.sort(arr[r0 : r0 + _ROW_CHUNK], axis=1)
        m_rows = sorted_chunk.shape[0]
        counts = np.count_nonzero(sorted_chunk >= 0, axis=1)
        order = np.argsort(counts)
        sorted_counts = counts[order]

        change = np.flatnonzero(sorted_counts[1:] != sorted_counts[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [m_rows]))

        for s, e in zip(starts, ends):
            k = int(sorted_counts[s])
            if k == 0:
                continue
            idx_k = order[s:e]
            if k == 1:
                vals = sorted_chunk[idx_k, k_cols - 1].astype(np.int64, copy=False)
                diag += np.bincount(vals, minlength=dim)
                continue

            if k not in triu_cache:
                triu_cache[k] = np.triu_indices(k, k=1)
            iu, ju = triu_cache[k]
            p = iu.size
            batch_rows = buf_cap // p

            for b0 in range(0, idx_k.size, batch_rows):
                idx_batch = idx_k[b0 : b0 + batch_rows]
                batch = sorted_chunk[idx_batch, k_cols - k :].astype(
                    np.int64, copy=False
                )
                diag += np.bincount(batch.ravel(), minlength=dim)
                m_pairs = batch.shape[0] * p
                if buf_pos + m_pairs > buf_cap:
                    upper_flat += np.bincount(buf[:buf_pos], minlength=dim2)
                    buf_pos = 0
                out = buf[buf_pos : buf_pos + m_pairs].reshape(batch.shape[0], p)
                np.multiply(batch[:, iu], dim64, out=out)
                out += batch[:, ju]
                buf_pos += m_pairs

    if max_pairs_per_row > 0 and buf_pos > 0:
        upper_flat += np.bincount(buf[:buf_pos], minlength=dim2)

    upper = upper_flat.reshape(dim, dim)
    gram = upper + upper.T
    np.fill_diagonal(gram, diag)
    return gram


def select_parents(
    observed: np.ndarray,
    expected: np.ndarray,
    cf: np.ndarray,
    cg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(observed, dtype=np.float64)
    exp = np.asarray(expected, dtype=np.float64)
    cf_arr = np.asarray(cf, dtype=np.float64)
    cg_arr = np.asarray(cg, dtype=np.float64)

    n_f = obs.shape[0]
    eligible = cg_arr[None, :] >= 2.0 * cf_arr[:, None]
    valid_row = np.count_nonzero(eligible, axis=1) >= 2

    score = (obs - exp) / np.sqrt(exp + 32.0)
    score[~eligible] = -np.inf
    parent = np.argmax(score, axis=1).astype(np.int64, copy=False)

    dist = np.abs(cg_arr[None, :] - cg_arr[parent][:, None])
    dist[~eligible] = np.inf
    dist[np.arange(n_f), parent] = np.inf
    wrong = np.argmin(dist, axis=1).astype(np.int64, copy=False)

    parent[~valid_row] = -1
    wrong[~valid_row] = -1
    return parent, wrong

# The nested probe only uses positive activation indicators. Both side-specific
# dictionaries and the response targets are supplied by the frozen-model run.
import json
from pathlib import Path


def _support(code, width):
    columns, values = code
    return np.bincount(columns[values > 0], minlength=width)


def _choose(count, part):
    live = np.flatnonzero(count >= 64)
    # Ties break in favor of the lower index on each side.
    key = count if part == 'fine' else -count
    return live[np.argsort(key[live], kind='stable')][:len(live) // (2 if part == 'fine' else 4)]


def _pack(code, picked, width):
    ix, val = code
    lookup = np.full(width, -1, np.int32)
    lookup[picked] = np.arange(len(picked))
    chosen = lookup[ix]
    chosen[val <= 0] = -1
    return chosen


def _cross_token(x, token, vocab, size):
    row, col = np.nonzero(x >= 0)
    k = token[row] * size + x[row, col]
    return np.bincount(k, minlength=vocab * size).reshape(vocab, size)


def _design(f, g, nf, ng, parent, wrong):
    # G is looked up by row and parent. Index ng is the explicit null feature.
    m = len(f)
    active = np.zeros((m, ng + 1), bool)
    rows, cols = np.nonzero(g >= 0)
    active[rows, g[rows, cols]] = True
    rid = np.arange(m)[:, None]

    def conjunction(roots, offset):
        lookup = np.append(roots, -1)
        return np.where(active[rid, lookup[f]], f + offset, -1).astype(np.int32)

    start = nf + ng
    zf = conjunction(parent, start)
    zw = conjunction(wrong, start + nf)
    return np.concatenate([f, np.where(g >= 0, g + nf, -1), zf, zw], axis=1)


def _cross_loss(x, size, r):
    i, j = np.nonzero(x >= 0)
    active = x[i, j]
    return np.stack([np.bincount(active, y[i], minlength=size) for y in r.T], axis=1)


def _regress(x, token, r, size, vocab, shrink=32.):
    # Joint ridge with a separate token intercept. Eliminate the intercepts by
    # a Schur complement to keep the dense solve below 2,000 columns.
    gram = packed_gram(x, size)
    tx = _cross_token(x, token, vocab, size).astype(np.float64)
    den = np.bincount(token, minlength=vocab) + shrink
    base = (np.stack([np.bincount(token, y, minlength=vocab) for y in r.T], axis=1)
            + shrink * r.mean(0)) / den[:, None]
    b = _cross_loss(x, size, r) - tx.T @ base
    gram -= (tx.T / den) @ tx
    gram.flat[::size+1] += shrink
    return gram, b, tx, den, base


def _scores(x, token, tx, den, base, weight):
    bias = base - (tx @ weight) / den[:, None]
    # Missing activations have index -1, the final zero row.
    weight = np.vstack((weight, np.zeros((1, 6))))
    scores = bias[token]
    for start in range(0, len(x), 4096):
        stop = start + 4096
        scores[start:stop] += weight[x[start:stop]].sum(axis=1)
    return scores


def _prototype(beta, nf, seed):
    # Replace every column with the mean response of OTHER features whose
    # best pair agrees. The placebo permutes labels inside side x support bins.
    label = np.argmin(beta, axis=1)
    shuffled = label.copy()
    rng = np.random.default_rng(seed + 41424)
    for lo, hi in ((0, nf), (nf, len(label))):
        for start in range(lo, hi, 16):
            rng.shuffle(shuffled[start:min(hi, start+16)])

    def bank(k):
        totals = np.stack([np.bincount(k, y, minlength=6) for y in beta.T], axis=1)
        count = np.bincount(k, minlength=6)[k] - 1
        return np.divide(totals[k] - beta, count[:, None],
                         out=np.zeros_like(beta), where=count[:, None] > 0)

    return label, shuffled, bank(label), bank(shuffled)


def _rotate(token):
    # Non-deployable negative control. Rotate by half the group to separate
    # nearby occurrences, keeping all same-token decisions exactly balanced.
    _, sizes = np.unique(token, return_counts=True)
    order = np.argsort(token, kind='stable')
    lo = np.repeat(np.cumsum(sizes) - sizes, sizes)
    length = np.repeat(sizes, sizes)
    shift = (np.arange(len(token)) - lo + length // 2) % length
    perm = np.empty_like(order)
    perm[order] = order[lo + shift]
    return perm


def _cooccurrence(f, g, x, token, parent, nf, ng, span, vocab):
    # Degree-weighted containment. The conditional expectation under a
    # same-token permutation is exact, using EVAL inputs only for diagnostics.
    frow, fcol = np.nonzero(f >= 0)
    j = f[frow, fcol]
    keep = parent[j] >= 0
    j, frow, fcol = j[keep], frow[keep], fcol[keep]
    hit = x[frow, fcol + f.shape[1] + g.shape[1]] >= 0
    ct = np.bincount(token, minlength=vocab)
    tg = _cross_token(g, token, vocab, ng)
    expected = tg[token[frow], parent[j]] / ct[token[frow]]
    docs = len(f) // span
    # Keep event positions for one label-free example selected entirely on DEV.
    return dict(
        eval_f=np.bincount(f[f >= 0], minlength=nf),
        eval_g=np.bincount(g[g >= 0], minlength=ng),
        eval_joint=np.bincount(j, hit, minlength=nf),
        eval_expected=np.bincount(j, expected, minlength=nf),
        doc_f=np.bincount(frow // span, minlength=docs),
        doc_hit=np.bincount(frow // span, hit, minlength=docs),
        doc_null=np.bincount(frow // span, expected, minlength=docs),
        doc_covered=np.any(x[:, f.shape[1]+g.shape[1]:f.shape[1]*2+g.shape[1]] >= 0,
                           axis=1).reshape(docs, span).sum(axis=1),
    )


def run(out, dev_token, dev_loss, dev_f, dev_g, eval_token, eval_f, eval_g,
        *, width=1024, seed=61, span=256):
    """Return six lower-is-better scores per EVAL prefix, with no EVAL targets."""
    out = Path(out)
    t, u = (np.asarray(a, dtype=np.int64) for a in (dev_token, eval_token))
    cf, cg = _support(dev_f, width), _support(dev_g, width)
    fine_id, common_id = _choose(cf, 'fine'), _choose(cg, 'common')
    nf, ng = len(fine_id), len(common_id)
    assert nf > 0 and ng > 0 and len(u) % span == 0
    f = _pack(dev_f, fine_id, width)
    g = _pack(dev_g, common_id, width)
    vocab = int(max(t.max(), u.max())) + 1
    mf = _cross_token(f, t, vocab, nf)
    mg = _cross_token(g, t, vocab, ng)
    ct = np.bincount(t, minlength=vocab)
    expected = mf.T @ (mg / np.maximum(ct, 1)[:, None])
    fg = np.concatenate((f, np.where(g >= 0, g + nf, -1)), axis=1)
    observed = packed_gram(fg, nf + ng)[:nf, nf:]
    parent, wrong = select_parents(observed, expected, cf[fine_id], cg[common_id])
    del mf, mg, fg
    x = _design(f, g, nf, ng, parent, wrong)
    loss = np.asarray(dev_loss, dtype=np.float64)
    assert loss.shape == (len(t), 6) and np.isfinite(loss).all()
    response = loss - loss.mean(1, keepdims=True)
    size = ng + 3 * nf
    gram, b, tx, den, base = _regress(x, t, response, size, vocab)
    a = _pack(eval_f, fine_id, width)
    c = _pack(eval_g, common_id, width)
    z = _design(a, c, nf, ng, parent, wrong)
    evidence = _cooccurrence(a, c, z, u, parent, nf, ng, span, vocab)
    linked = np.flatnonzero(parent >= 0)
    if len(linked):
        base_co = expected[linked, parent[linked]]
        best = np.argmax((observed[linked, parent[linked]] - base_co) / np.sqrt(base_co + 32))
        chosen = linked[best]
        evidence.update(example_id=chosen,
                        example_f=np.flatnonzero((a == chosen).any(1)),
                        example_g=np.flatnonzero((c == parent[chosen]).any(1)))
    cut = nf + ng
    index = np.arange(size)
    picked = dict(fine=index[:nf], common=index[nf:cut], additive=index[:cut],
                  nested=index[:cut+nf], shuffled=np.r_[index[:cut], index[cut+nf:]])
    scores = {}
    coefficients = {}
    for key, ix in picked.items():
        w = np.zeros((size, 6))
        w[ix] = np.linalg.solve(gram[np.ix_(ix, ix)], b[ix])
        scores[key] = _scores(z, u, tx, den, base, w)
        coefficients[key] = w
    group, fake, proto, placebo = _prototype(coefficients['additive'][:cut], nf, seed)
    for key, q in [('cluster', proto), ('cluster_wrong', placebo)]:
        w = np.zeros((size, 6))
        w[:cut] = q
        scores[key] = _scores(z, u, tx, den, base, w)
    perm = _rotate(u)
    scores['within_token'] = scores['additive'][perm]
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez_compressed(out/'nested_fit.npz', fine_id=fine_id, common_id=common_id,
                        cf=cf, cg=cg, observed=observed, expected=expected, parent=parent,
                        wrong=wrong, group=group, fake=fake, prototype=proto, placebo=placebo,
                        rotation=perm.astype(np.int32), **evidence, **coefficients)
    stats = dict(width=width, seed=seed, span=span, dev=len(t), eval=len(u),
                 fine=nf, common=ng, linked=int((parent >= 0).sum()), ridge=32,
                 cluster_counts=np.bincount(group, minlength=6).tolist())
    (out/'nested_fit.json').write_text(json.dumps(stats, indent=2)+'\n')
    return scores

