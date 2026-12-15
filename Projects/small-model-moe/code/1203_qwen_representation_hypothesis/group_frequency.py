"""Fit and validate marginal feature-group hit frequency from frozen SAE activations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from scipy.stats import spearmanr


ROOT = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')


def load(folder, arm, split):
    with np.load(folder / f'{arm}_{split}.npz') as cache:
        return cache['docs'], cache['j'], cache['v']


def doc_counts(data, membership, groups, thresholds=False):
    docs, feature, coeff = data
    positions = feature.shape[1]
    counts = np.zeros((len(docs), groups), dtype=np.int32)
    intersection = np.zeros((groups, groups), dtype=np.int64)
    histogram = np.zeros(groups + 1, dtype=np.int64)
    alternative = {name: np.zeros_like(counts) for name in ('at_least_two', 'energy_share_5pct', 'energy_share_10pct')} if thresholds else {}
    for start in range(0, len(docs), 256):
        selected = membership[feature[start:start + 256]]
        active = selected >= 0
        active &= coeff[start:start + 256] > 0
        n = len(selected)
        selected = selected.reshape(n * positions, -1)
        active = active.reshape(n * positions, -1)
        row, col = active.nonzero()
        hits = np.zeros((n * positions, groups), dtype=np.bool_)
        hits[row, selected[row, col]] = True
        counts[start:start + n] = hits.reshape(n, positions, groups).sum(axis=1)
        numeric = hits.astype(np.float64)
        intersection += (numeric.T @ numeric).astype(np.int64)
        histogram += np.bincount(hits.sum(axis=1), minlength=groups + 1)
        if thresholds:
            size = np.zeros((n * positions, groups), dtype=np.int16)
            np.add.at(size, (row, selected[row, col]), 1)
            alternative['at_least_two'][start:start+n] = (size >= 2).reshape(n, positions, groups).sum(axis=1)
            all_coeff = coeff[start:start+n].reshape(n * positions, -1)
            all_energy = np.square(all_coeff).sum(axis=1)
            energy = np.zeros((n * positions, groups), dtype=np.float32)
            np.add.at(energy, (row, selected[row, col]), np.square(all_coeff[row, col]))
            for key, share in [('energy_share_5pct', .05), ('energy_share_10pct', .10)]:
                selected_hits = (energy >= share * all_energy[:, None]) & (energy > 0)
                alternative[key][start:start+n] = selected_hits.reshape(n, positions, groups).sum(axis=1)
    return counts, intersection, histogram, alternative


def loss(observed, predicted):
    p = np.clip(predicted, 1e-9, 1 - 1e-9)
    return -(xlogy(observed, p) + xlogy(1 - observed, 1 - p))


def predictions(build_hits, tokens):
    observed = build_hits / tokens
    rank = np.arange(1, len(observed) + 1, dtype=np.float64)
    fitted = {'flat': np.full(len(observed), observed.mean()),
              'empirical': (build_hits + .5) / (tokens + 1)}
    parameters = {}
    for name, basis in [('zipf', np.log(rank)), ('exponential', rank - 1)]:
        def probability(theta):
            amplitude, decay = theta
            return amplitude * np.exp(-decay * basis)

        fit = minimize(lambda theta: loss(observed, probability(theta)).mean(),
                       [max(.01, min(observed[0], .99)), .5], method='L-BFGS-B',
                       bounds=[(1e-9, 1 - 1e-9), (0, 10)])
        if not fit.success:
            raise RuntimeError(f'Frequency fit failed for {name}: {fit.message}')
        fitted[name] = probability(fit.x)
        parameters[f'{name}_amplitude'] = float(fit.x[0])
        parameters[f'{name}_decay'] = float(fit.x[1])
    return fitted, parameters


def rows_for_method(samples, doc_info, arm, name, membership, assigned, label_birth):
    group_ids = np.unique(membership[membership >= 0])
    if len(group_ids) < 2:
        return [], [], [], [], [], []
    lookup = {int(g): i for i, g in enumerate(group_ids)}
    remap = np.full(int(group_ids.max()) + 2, -1, dtype=np.int16)
    remap[group_ids] = [lookup[g] for g in group_ids]
    remapped = remap[membership]
    groups = len(group_ids)
    sensitivity = name in ('token_ppmi_doc', 'core__token_ppmi')
    aggregated = [doc_counts(data, remapped, groups, thresholds=sensitivity) for data in samples]
    train, replication, holdout = [entry[0] for entry in aggregated]
    t_train, t_rep, t_test = [len(data[0]) * data[1].shape[1] for data in samples]
    rank = np.lexsort((group_ids, -train.sum(axis=0)))
    ranked = rank[(train[:, rank] > 0).sum(axis=0) >= 20]
    main, fits, pairs, hist, raw, sensitivity_rows = [], [], [], [], [], []
    if len(ranked) < 2:
        return main, fits, pairs, hist, raw, sensitivity_rows
    fixed_rank = {i: r + 1 for r, i in enumerate(ranked)}
    t_per_doc = samples[-1][1].shape[1]
    rng = np.random.default_rng(120340)
    strata = doc_info
    boot_n = 1000
    boot_weights = np.zeros((boot_n, len(holdout)), dtype=np.int32)
    for ix in strata:
        if len(ix) > 0:
            boot_weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=boot_n)
    boot = (boot_weights.astype(float) @ holdout) / t_test
    fitted, params = predictions(train[:, ranked].sum(axis=0), t_train)
    observed = holdout[:, ranked] / t_per_doc
    for fit_name, expected in fitted.items():
        per_doc = loss(observed, expected).mean(axis=1)
        diff = per_doc - loss(observed, fitted['empirical']).mean(axis=1)
        low, high = np.quantile(boot_weights @ diff / len(diff), [.025, .975])
        zipf_gap = loss(observed, fitted['zipf']).mean(axis=1) - per_doc
        gap_lo, gap_hi = np.quantile(boot_weights @ zipf_gap / len(diff), [.025, .975])
        fits.append(dict(model=arm, method=name, label_fit_round=label_birth, curve=fit_name,
                         fitted_groups=len(ranked), test_docs=len(holdout),
                         heldout_nats=float(per_doc.mean()), excess_over_empirical=float(diff.mean()),
                         excess_low=float(low), excess_high=float(high),
                         zipf_minus_model=float(zipf_gap.mean()), zipf_minus_model_low=float(gap_lo),
                         zipf_minus_model_high=float(gap_hi), **params))

    rates = holdout.sum(axis=0) / t_test
    replication_rates = replication.sum(axis=0) / t_rep
    rank_stability = spearmanr(train.sum(axis=0)[ranked], replication_rates[ranked]).statistic
    for i in rank:
        lo, hi = np.quantile(boot[:, i], [.025, .975])
        row = dict(model=arm, method=name, label_fit_round=label_birth, group=int(group_ids[i]),
                   group_size=int(assigned[i]), build_rank=fixed_rank.get(i, ''),
                   build_hits=int(train[:, i].sum()), replicate_hits=int(replication[:, i].sum()),
                   heldout_hits=int(holdout[:, i].sum()), heldout_hit_docs=int((holdout[:, i] > 0).sum()),
                   build_tokens=t_train, replicate_tokens=t_rep, heldout_tokens=t_test,
                   build_rate=float(train[:, i].sum() / t_train),
                   replicate_rate=float(replication_rates[i]), heldout_rate=float(rates[i]),
                   heldout_low=float(lo), heldout_high=float(hi), build_replicate_spearman=float(rank_stability))
        if i in fixed_rank:
            row.update({f'{key}_p': float(p[fixed_rank[i] - 1]) for key, p in fitted.items()})
        main.append(row)
    intersection, histogram = aggregated[-1][1:3]
    co_occurrence = intersection / t_test
    for a in range(groups):
        for b in range(a + 1, groups):
            product = rates[a] * rates[b]
            pairs.append(dict(model=arm, method=name, label_fit_round=label_birth,
                              first=int(group_ids[a]), second=int(group_ids[b]), P_first=float(rates[a]),
                              P_second=float(rates[b]), joint=float(co_occurrence[a, b]),
                              product=float(product), excess=float(co_occurrence[a, b] - product),
                              lift=float(co_occurrence[a, b] / product) if product > 0 else ''))
    for k, freq in enumerate(histogram):
        hist.append(dict(model=arm, method=name, label_fit_round=label_birth, simultaneous_groups=k,
                         token_count=int(freq), fraction=float(freq / t_test)))
    for i, doc in enumerate(samples[-1][0]):
        raw.append(dict(model=arm, method=name, label_fit_round=label_birth, doc=int(doc),
                        tokens=t_per_doc, group_ids=' '.join(map(str, group_ids)),
                        counts=' '.join(map(str, holdout[i]))))
    for definition in aggregated[0][3]:
        train_alt, rep_alt, heldout_alt = [a[3][definition] for a in aggregated]
        ranks_alt = np.lexsort((group_ids, -train_alt.sum(axis=0)))
        ranks_alt = ranks_alt[(train_alt[:, ranks_alt] > 0).sum(axis=0) >= 20]
        if len(ranks_alt) < 2:
            continue
        est, fit_alt = predictions(train_alt[:, ranks_alt].sum(axis=0), t_train)
        actual = heldout_alt[:, ranks_alt] / t_per_doc
        fit_error = {curve: float(loss(actual, estimate).mean()) for curve, estimate in est.items()}
        for index, j in enumerate(ranks_alt):
            sensitivity_rows.append(dict(model=arm, method=name, label_fit_round=label_birth,
                                         definition=definition, group=int(group_ids[j]), build_rank=index+1,
                                         build_rate=float(train_alt[:, j].sum()/t_train),
                                         replicate_rate=float(rep_alt[:, j].sum()/t_rep),
                                         heldout_rate=float(heldout_alt[:, j].sum()/t_test),
                                         heldout_tokens=t_test, zipf_nats=fit_error['zipf'],
                                         exponential_nats=fit_error['exponential'],
                                         empirical_nats=fit_error['empirical'], **fit_alt))
    return main, fits, pairs, hist, raw, sensitivity_rows


def save(path, rows):
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        temp = path.with_suffix('.tmp.csv')
        with temp.open('w') as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scale', default='pilot')
    p.add_argument('--method', action='append')
    p.add_argument('--fixed-labels', action='append', default=[])
    p.add_argument('--arm', action='append')
    p.add_argument('--independent', action='store_true')
    p.add_argument('--label-round')
    args = p.parse_args()
    folder = ROOT if args.scale == 'pilot' else ROOT / args.scale
    label_round = args.label_round or args.scale
    out = ROOT / 'frequency' / (label_round + '_independent' if args.independent else label_round)
    out.mkdir(parents=True, exist_ok=True)
    raw_manifest = ROOT.parent / '1126_qwen_dclm_tree' / 'docs.jsonl'
    with raw_manifest.open() as stream:
        sources = np.array([json.loads(line)[0] for line in stream])
    result = [[], [], [], [], [], []]
    for arm in args.arm or ('qwen3', 'qwen35'):
        eval_split = 'fresh_independent' if args.independent else 'fresh'
        samples = [load(folder, arm, split) for split in ('build', 'replicate', eval_split)]
        assert len(set(int(d) for sample in samples for d in sample[0])) == sum(len(s[0]) for s in samples)
        strata = [np.flatnonzero(sources[samples[-1][0]] == i) for i in range(3)]
        for label_birth in (label_round, *args.fixed_labels):
            labels = ROOT / 'routing' / label_birth / f'{arm}_labels.npz'
            with np.load(labels) as groups:
                methods = args.method or [key for key in groups.files
                    if groups[key].ndim == 1 and groups[key].dtype.kind == 'i' and
                    len(groups[key]) > 17000 and np.max(groups[key]) < 500]
                for method in methods:
                    membership = groups[method].astype(int)
                    assigned = np.unique(membership[membership >= 0], return_counts=True)[1]
                    rows = rows_for_method(samples, strata, arm, method, membership, assigned, label_birth)
                    for dest, content in zip(result, rows):
                        dest.extend(content)
    for name, extracted in zip(('rank_frequency', 'model_fits', 'joint_hits', 'simultaneous_hits', 'doc_counts',
                                'frequency_definition_sensitivity'), result):
        save(out / f'{name}.csv', extracted)
    print(out, len(result[0]), 'group points', flush=True)


if __name__ == '__main__':
    main()
