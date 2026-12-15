"""Test held-out audiences, cluster frequency, geometry, and hidden-tail coverage."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.utils.extmath import randomized_svd

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')
N_GROUPS = 8


def load(arm, split, width):
    z = np.load(ROOT / f'{arm}_{split}.npz')
    j, v = z['j'], z['v']
    row = np.broadcast_to(np.arange(j.shape[0] * j.shape[1]).reshape(j.shape[:2] + (1,)), j.shape)
    active = v > 0
    x = sp.csr_matrix((np.square(v[active]), (row[active], j[active])), shape=(row.max()+1, width))
    return x, z['docs']


def activation(x):
    a = x.copy()
    a.data[:] = 1
    return a


def column_sum(x):
    return np.asarray(x.sum(axis=0)).ravel()


def fit_groups(x):
    marg = column_sum(x)
    score = (x.T @ x).toarray()
    positive = np.maximum(1, marg[:, None] * marg[None, :])
    ppmi = np.log(np.maximum(1, score * x.shape[0] / positive))
    ppmi[score < 5] = 0
    np.fill_diagonal(ppmi, 0)
    edge = np.argpartition(ppmi, -40, axis=1)[:, -40:]
    graph = sp.csr_matrix((np.take_along_axis(ppmi, edge, axis=1).ravel(),
                          (np.repeat(np.arange(len(marg)), 40), edge.ravel())), shape=ppmi.shape)
    graph = graph.maximum(graph.T)
    inv = sp.diags(np.asarray(graph.sum(axis=1)).ravel().clip(1e-9)**-.5)
    _, e = eigsh((inv @ graph @ inv).astype(float), k=N_GROUPS, which='LA',
                 v0=np.random.default_rng(81).normal(size=len(marg)))
    e /= np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
    return KMeans(N_GROUPS, n_init=6, random_state=42).fit_predict(e)


def grouping(labels, n):
    assigned = np.flatnonzero(labels >= 0)
    return sp.csr_matrix((np.ones(len(assigned), np.float32), (assigned, labels[assigned])),
                         shape=(len(labels), n))


def stratified_shuffle(labels, ids, frequency, energy, rng):
    output = labels.copy()
    order = ids[np.argsort(frequency[ids], kind='stable')]
    for band in np.array_split(order, 10):
        energy_order = band[np.argsort(energy[band], kind='stable')]
        for cell in np.array_split(energy_order, 4):
            output[cell] = rng.permutation(labels[cell])
    return output


def audience(build, holdout, freq, rng):
    a_idx, b_idx = np.array_split(rng.permutation(build.shape[1]), 2)
    random = rng.normal(size=(len(a_idx), 32)).astype(np.float32)
    scale = 1 / np.sqrt(1 + freq[a_idx])
    random *= scale[:, None]
    train = activation(build[:, a_idx]) @ random
    test = activation(holdout[:, a_idx]) @ random
    # The projected coactivation codes of the first dictionary half define contexts.
    train /= np.linalg.norm(train, axis=1, keepdims=True).clip(1e-9)
    test /= np.linalg.norm(test, axis=1, keepdims=True).clip(1e-9)
    model = MiniBatchKMeans(128, random_state=270, batch_size=2048, n_init=3).fit(train)
    contexts = model.predict(test)
    ctx = grouping(contexts, 128)
    real_mass = (ctx.T @ holdout[:, b_idx]).toarray().T
    support = column_sum(activation(holdout[:, b_idx]))
    real_mass = real_mass[(support >= 40) & (freq[b_idx] >= 40)]
    chosen = rng.choice(len(real_mass), size=min(2000, len(real_mass)), replace=False)
    m = real_mass[chosen]
    order = np.argsort(-m, axis=1)
    size = 1 + (np.cumsum(np.take_along_axis(m, order, axis=1), axis=1)
                < .8 * m.sum(axis=1, keepdims=True)).sum(axis=1)
    sets = np.arange(128)[None, :] < size[:, None]
    sets = np.take_along_axis(sets, np.argsort(order, axis=1), axis=1)
    i, j = rng.integers(len(sets), size=(2, 50000))
    keep = i != j
    i, j = i[keep], j[keep]
    def cross(s):
        ov = (s[i] & s[j]).sum(axis=1)
        return float(np.mean((ov > 0) & (ov < np.minimum(size[i], size[j]))))
    shuffled = np.arange(128)[None, :] < size[:, None]
    perm = np.argsort(rng.random(shuffled.shape), axis=1)
    return dict(features=len(sets), context_count=int(np.unique(contexts).size),
                overlap=cross(sets), size_matched_random_overlap=cross(np.take_along_axis(shuffled, perm, axis=1)),
                median_contexts=float(np.median(size)))


def tail_coverage(x, core, population, labels, tail_labels):
    score = (x @ grouping(labels, N_GROUPS)).toarray()
    order = np.argsort(-score, axis=1)
    row = np.arange(x.shape[0])[:, None]
    target = (x @ grouping(tail_labels, N_GROUPS)).toarray()
    den = np.asarray(x[:, population].sum(axis=1)).ravel()
    hits = np.take_along_axis(target, order[:, :2], axis=1)
    # Rows without signal cannot nominate an expert, and their tail stays in denominator.
    hits *= score[row, order[:, :2]] > 0
    return np.column_stack((hits[:, 0], hits.sum(axis=1), den)).reshape(-1, 64, 3).sum(axis=1)


def rank_metrics(labels, dec, train_energy, holdout_energy):
    values = []
    masses = []
    for group in range(N_GROUPS):
        ids = np.flatnonzero(labels == group)
        if len(ids) < 17:
            continue
        directions = dec[ids]
        basis = randomized_svd(directions * np.sqrt(train_energy[ids, None]), n_components=16,
                               n_iter=3, random_state=77)[2]
        num = np.square(directions @ basis.T).sum(axis=1) @ holdout_energy[ids]
        den = np.square(directions).sum(axis=1) @ holdout_energy[ids]
        values.append(num)
        masses.append(den)
    return float(sum(values) / sum(masses))


def run(arm):
    dec = np.load(ROOT / f'{arm}_decoder.npy', mmap_mode='r')
    train, docs = load(arm, 'build', len(dec))
    replicate, rep_docs = load(arm, 'replicate', len(dec))
    test, test_docs = load(arm, 'fresh', len(dec))
    assert len(set(np.concatenate((docs, rep_docs, test_docs)))) == len(docs)+len(rep_docs)+len(test_docs)
    rng = np.random.default_rng(111)
    active = activation(train)
    freq = column_sum(active)
    train_energy = column_sum(train)
    test_energy = column_sum(test)
    rep_freq = column_sum(activation(replicate))
    # Hold out the lower half of features with at least two observations.
    population = np.flatnonzero(freq >= 2)
    population = population[np.argsort(freq[population], kind='stable')]
    tail, frequent = np.array_split(population, 2)
    shared = np.argsort(freq)[-64:]
    core = np.setdiff1d(frequent[(freq[frequent]>=40) & (rep_freq[frequent]>=10)], shared)
    core = core[np.argsort(freq[core])[-3000:]]
    labels = np.full(len(dec), -1)
    rep_labels = labels.copy()
    labels[core] = fit_groups(active[:, core])
    rep_labels[core] = fit_groups(activation(replicate[:, core]))
    overlap = np.zeros((N_GROUPS, N_GROUPS), int)
    np.add.at(overlap, (labels[core], rep_labels[core]), 1)
    a,b = linear_sum_assignment(-overlap)
    remap = np.zeros(N_GROUPS,int)
    remap[b] = a
    # Estimate context association of hidden features using discovery docs only.
    token_score = (train @ grouping(labels,N_GROUPS)).toarray()
    by_doc = token_score.reshape(-1,64,N_GROUPS).sum(axis=1)
    by_doc /= by_doc.sum(axis=0, keepdims=True).clip(1e-9)
    doc_group = by_doc.argmax(axis=1)
    rows = sp.csr_matrix((np.ones(train.shape[0]), (np.arange(train.shape[0])//64, np.arange(train.shape[0]))),
                         shape=(len(docs), train.shape[0]))
    doc_tail = (rows @ active[:, tail]).tocsr()
    doc_tail.data[:] = 1
    counts = (grouping(doc_group,N_GROUPS).T @ doc_tail).toarray()
    observed = counts.sum(axis=0)
    base = observed / len(docs)
    conditional = (counts + 20*base) / (np.bincount(doc_group,minlength=N_GROUPS)[:,None]+20)
    tail_labels = np.full(len(dec), -1)
    supported = observed >= 3
    tail_labels[tail[supported]] = conditional[:,supported].argmax(axis=0)
    tail_population = np.unique(np.r_[tail, np.flatnonzero(freq < 2)])
    real = tail_coverage(test, core, tail_population, labels, tail_labels)
    n_null = 24
    null = []
    random_match = []
    for _ in range(n_null):
        fake = stratified_shuffle(tail_labels, tail[supported], freq, train_energy, rng)
        null.append(tail_coverage(test, core, tail_population, labels, fake))
        fake_rep = stratified_shuffle(rep_labels, core, freq, train_energy, rng)
        table = np.zeros((N_GROUPS,N_GROUPS), int)
        np.add.at(table,(labels[core],fake_rep[core]),1)
        ix,iy = linear_sum_assignment(-table)
        random_match.append(table[ix,iy].sum() / len(core))
    null = np.mean(null,axis=0)
    take = rng.integers(len(test_docs),size=(1500,len(test_docs)))
    delta = (real-null)[take].sum(axis=1)[:,:2] / real[take,2].sum(axis=1)[:,None]
    null_groups = stratified_shuffle(labels, core, freq, train_energy, rng)
    valid = (test @ grouping(labels,N_GROUPS)).toarray()
    hit = valid>0
    frequency = hit.mean(axis=0)
    hits = hit.sum(axis=1)
    assigned_energy = test_energy[tail[supported]].sum()/real[:,2].sum()
    r = dict(model=arm, samples=[len(docs),len(rep_docs),len(test_docs)], core_features=len(core), tested_tail_candidates=len(tail),
             known_tail_energy_covered_by_membership=float(assigned_energy),
             tail_target_mean_coverage=(real.sum(axis=0)[:2]/real.sum(axis=0)[2]).tolist(),
             matched_random_tail_coverage=(null.sum(axis=0)[:2]/real.sum(axis=0)[2]).tolist(),
             gain_doc_bootstrap_interval=np.quantile(delta,[.025,.975],axis=0).T.tolist(),
             matched_feature_rebuild=float(overlap[a,b].sum() / len(core)),
             matched_random_feature_rebuild=float(np.mean(random_match)),
             hit_rate=frequency.tolist(), hits_per_token=float(hits.mean()),
             conditional_multiple_groups=float(np.mean(hits[hits>0]>1)),
             core_mean_conditional_group_utilization=float((activation(test) @ grouping(labels,N_GROUPS)).sum() / (hit*np.bincount(labels[core],minlength=N_GROUPS)).sum()),
             rank16_decoder_energy=rank_metrics(labels,dec,train_energy,test_energy),
             random_rank16_decoder_energy=rank_metrics(null_groups,dec,train_energy,test_energy),
             crossed_audiences=audience(train,test,freq,rng))
    (ROOT / f'{arm}_results.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2),flush=True)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
