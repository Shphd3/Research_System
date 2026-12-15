"""Evaluate held-out Zipf fit, cluster replication, and joint activation independence."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from panel import OUT, RAW

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '1203_qwen_representation_hypothesis'))
from group_frequency import load, rows_for_method, save
from group_score import buckets, shuffle, stability


def moments(data, labels, count, sources=None):
    documents, ids, values = data
    length = ids.shape[1]
    a, b = np.triu_indices(count, k=1)
    marginal = np.empty((len(ids), count), dtype=np.uint8)
    joint = np.empty((len(ids), len(a)), dtype=np.uint8)
    histogram = np.empty((len(ids), count + 1), dtype=np.uint8)
    position_totals = np.zeros((3, length, count), dtype=np.int64)
    for offset in range(0, len(ids), 256):
        end = min(len(ids), offset + 256)
        selected = labels[ids[offset:end]].reshape(-1, ids.shape[-1])
        supports = (values[offset:end].reshape(selected.shape) > 0) & (selected >= 0)
        i, j = supports.nonzero()
        active = np.zeros((len(selected), count), dtype=np.uint8)
        active[i, selected[i, j]] = 1
        hit = active.reshape(end - offset, length, count)
        marginal[offset:end] = hit.sum(axis=1, dtype=np.uint8)
        joint[offset:end] = (hit.transpose(0, 2, 1) @ hit)[:, a, b]
        bins = hit.sum(axis=-1).astype(np.intp) + np.arange(len(hit))[:, None]*(count+1)
        histogram[offset:end] = np.bincount(bins.ravel(), minlength=len(hit)*(count+1)).reshape(len(hit), -1)
        if sources is not None:
            for source in range(len(position_totals)):
                cell = sources[offset:end] == source
                position_totals[source] += hit[cell].sum(axis=0, dtype=np.int64)
    return dict(docs=documents, marginal=marginal, joint=joint, histogram=histogram, a=a, b=b,
                position_totals=position_totals, positions=length)


def measures(mom, weights=None):
    a, b = mom['a'], mom['b']
    length = mom['positions']
    if weights is None:
        marginal = mom['marginal'].mean(axis=0) / length
        joint = mom['joint'].mean(axis=0) / length
        histogram = mom['histogram'].mean(axis=0) / length
    else:
        w = weights / (weights.sum(axis=1, keepdims=True) * length)
        marginal, joint, histogram = (w @ mom[k] for k in ('marginal', 'joint', 'histogram'))
    p, q = marginal[..., a], marginal[..., b]
    product = p * q
    phi = (joint - product) / np.sqrt(np.maximum(p * (1 - p) * q * (1 - q), 1e-12))
    return marginal, joint, histogram, product, phi


def summarize(histogram, phi):
    return dict(multi_group=histogram[..., 2:].sum(axis=-1),
                mean_groups=histogram @ np.arange(histogram.shape[-1]),
                median_abs_phi=np.median(np.abs(phi), axis=-1),
                max_abs_phi=np.max(np.abs(phi), axis=-1))


def independence(samples, discovery, groups, methods, sources, bootstrap, out, arm, shuffles):
    holdout = samples[-1]
    count = len(holdout[0])
    rng = np.random.default_rng(120419)
    summaries, rows = [], []
    for method in methods:
        labels = discovery[method]
        primary = moments(holdout, labels, groups, sources)
        n_per_source = np.bincount(sources, minlength=3)
        position_p = primary['position_totals'] / n_per_source.clip(1)[:, None, None]
        a, b = primary['a'], primary['b']
        conditionally_independent = ((position_p[..., a] * position_p[..., b]).mean(axis=1)
                                     * n_per_source[:, None]).sum(axis=0) / count
        marginal, joint, histogram, product, phi = measures(primary)
        _, boot_joint, boot_histogram, boot_product, boot_phi = measures(primary, bootstrap)
        _, marg_r, _, _, _ = measures(moments(samples[1], labels, groups))
        strata = buckets(np.flatnonzero(labels >= 0), discovery['event_counts'], discovery['feature_energy'])
        matched = []
        for i in range(shuffles):
            new_labels = shuffle(labels, strata, rng)
            _, _, hist_null, _, phi_null = measures(moments(holdout, new_labels, groups))
            matched.append(summarize(hist_null, phi_null))
        values = summarize(histogram, phi)
        uncertainty = summarize(boot_histogram, boot_phi)
        for metric, result in values.items():
            lo, hi = np.quantile(uncertainty[metric], [.025, .975])
            null = [float(x[metric]) for x in matched]
            summaries.append(dict(model=arm, groups=groups, method=method, n_docs=count, metric=metric,
                                  estimate=float(result), lo=float(lo), hi=float(hi),
                                  matched_shuffle=float(np.mean(null)), null_low=min(null), null_high=max(null)))
        norm = np.sqrt(marginal[a]*(1 - marginal[a])*marginal[b]*(1 - marginal[b])).clip(1e-8)
        excess = joint - product
        joint_ci = np.quantile(boot_joint - boot_product, [.025, .975], axis=0)
        phi_ci = np.quantile(boot_phi, [.025, .975], axis=0)
        for i, (left, right) in enumerate(zip(a, b)):
            pa, pb = marginal[left], marginal[right]
            rows.append(dict(model=arm, groups=groups, method=method, a=int(left), b=int(right),
                             p_a=float(pa), p_b=float(pb), joint=float(joint[i]),
                             product=float(product[i]), joint_minus_product=float(excess[i]),
                             excess_lo=float(joint_ci[0, i]), excess_hi=float(joint_ci[1, i]),
                             jaccard=float(joint[i] / max(1e-8, pa + pb - joint[i])),
                             phi=float(phi[i]), phi_lo=float(phi_ci[0, i]), phi_hi=float(phi_ci[1, i]),
                             source_position_expected=float(conditionally_independent[i]),
                             source_position_adjusted_phi=float((joint[i] - conditionally_independent[i]) / norm[i]),
                             replicate_joint=float(marg_r[i])))
        np.savez_compressed(out / f'{arm}_{method}_joint_raw.npz', **primary, sources=sources)
    save(out / f'{arm}_independence.csv', summaries)
    save(out / f'{arm}_pairs.csv', rows)


def run(arm, groups, shuffles, n_bootstrap):
    target = OUT / 'routing' / f'groups{groups}'
    result = OUT / 'frequency' / f'groups{groups}'
    result.mkdir(parents=True, exist_ok=True)
    with np.load(target / f'{arm}_labels.npz') as data:
        discovery = dict(data.items())
    with np.load(target / f'{arm}_replicate.npz') as data:
        replicate = dict(data.items())
    names = [name for name in ('token_ppmi', 'token_ppmi_doc', 'token_ppmi_doc_conservative', 'geometry',
                               'frequency', 'audience', 'hifer', 'doc_ppmi') if name in discovery]
    observed, counts = stability(discovery, replicate, names, np.random.default_rng(5083), 24, groups)
    save(result / f'{arm}_stability.csv', observed)
    np.savez_compressed(result / f'{arm}_stability_raw.npz', **counts)
    samples = [load(OUT, arm, split) for split in ('build', 'replicate', 'fresh')]
    src_index = np.array([json.loads(row)[0] for row in (RAW / 'docs.jsonl').read_text().splitlines()])
    sources = src_index[samples[-1][0]]
    strata = [np.flatnonzero(sources == i) for i in range(3)]
    panels = ('discovery_docs', 'replicate_docs', 'holdout_docs')
    for split, key in zip(samples, panels):
        assert np.array_equal(split[0], discovery[key])
    aggregate = [[], [], [], [], [], []]
    for name in (*names, 'core__token_ppmi'):
        membership = discovery[name]
        assigned = np.unique(membership[membership >= 0], return_counts=True)[1]
        rows = rows_for_method(samples, strata, arm, name, membership, assigned, f'groups{groups}')
        for dest, content in zip(aggregate, rows):
            dest.extend(content)
        print(arm, groups, name, 'frequency evaluated', flush=True)
    for name, rows in zip(('rank_frequency', 'model_fits', 'joint_hits', 'simultaneous_hits',
                           'doc_counts', 'frequency_definition_sensitivity'), aggregate):
        save(result / f'{arm}_{name}.csv', rows)
    bootstrap = np.random.default_rng(1126).poisson(1, size=(n_bootstrap, len(sources))).astype(np.float32)
    independence(samples, discovery, groups, ('token_ppmi', 'token_ppmi_doc'), sources,
                 bootstrap, result, arm, shuffles)
    print(arm, groups, 'independence complete', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--arm', choices=('qwen3', 'qwen35'), required=True)
    cli.add_argument('--groups', type=int, choices=(8, 32), required=True)
    cli.add_argument('--shuffles', type=int, default=5)
    cli.add_argument('--bootstrap', type=int, default=512)
    a = cli.parse_args()
    run(a.arm, a.groups, a.shuffles, a.bootstrap)
