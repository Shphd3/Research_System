"""Score observable routing on held-out DCLM documents with group and selection controls."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from group_fit import ROOT, binary, membership, read_split, save_npz

FORM_METHODS = ('token_ppmi', 'token_ppmi_doc', 'token_ppmi_doc_conservative', 'geometry', 'frequency',
                'audience', 'hybrid', 'doc_ppmi', 'window_ppmi', 'hierarchical', 'hifer')
TOP_K = np.array([1, 2, 4])
METRICS = ('energy', 'events', 'feature_macro_energy')


@dataclass
class Events:
    row: np.ndarray
    feature: np.ndarray
    weights: np.ndarray
    n_docs: int
    length: int
    width: int

    @property
    def doc(self):
        return self.row // self.length

    @property
    def n_tokens(self):
        return self.n_docs * self.length

    def on(self, active):
        keep = active[self.feature]
        return Events(self.row[keep], self.feature[keep], self.weights[:, keep],
                      self.n_docs, self.length, self.width)


def extract_events(test, tail, length, n_docs):
    row = np.repeat(np.arange(test.shape[0], dtype=np.int32), np.diff(test.indptr))
    keep = tail[test.indices]
    row, features, energy = row[keep], test.indices[keep], test.data[keep]
    feature_energy = np.bincount(features, weights=energy, minlength=test.shape[1])
    weights = np.stack((energy, np.ones(len(row)), energy / feature_energy[features]))
    return Events(row, features, weights, n_docs, length, test.shape[1])


def buckets(ids, freq, energy, divisions=10):
    ordered = ids[np.lexsort((ids, freq[ids]))]
    return [cell for band in np.array_split(ordered, divisions)
            for cell in np.array_split(band[np.lexsort((band, energy[band]))], 4) if len(cell)]


def shuffle(labels, strata, rng):
    result = labels.copy()
    for ids in strata:
        result[ids] = rng.permutation(labels[ids])
    return result


def ranks(scores):
    order = np.argsort(-scores, axis=1, kind='stable')
    rank = np.empty(scores.shape, dtype=np.uint8)
    np.put_along_axis(rank, order, np.arange(scores.shape[1], dtype=np.uint8)+1, axis=1)
    rank[scores <= 0] = 255
    return rank


def vote(test, original, target, groups, hierarchical=False):
    visible = original.copy()
    visible[target] = -1
    scores = (test @ membership(visible, groups)).toarray()
    if hierarchical:
        # Require a single majority parent before ranking its own leaves.
        parents = scores.reshape(-1, 2, groups//2).sum(axis=2).argmax(axis=1)
        scores[np.arange(groups)[None, :]//(groups//2) != parents[:, None]] = 0
    return ranks(scores)


def assigned(events, labels):
    gid = labels[events.feature]
    keep = gid >= 0
    return gid[keep], keep


def count_docs(docs, weights, n_docs):
    return np.vstack([np.bincount(docs, weights=w, minlength=n_docs) for w in weights])


def covered(events, labels, rank):
    group_id, keep = assigned(events, labels)
    selected_rank = rank[events.row[keep], group_id]
    by_doc = events.doc[keep]
    weights = events.weights[:, keep]
    return np.stack([count_docs(by_doc[selected_rank <= k], weights[:, selected_rank <= k], events.n_docs)
                     for k in TOP_K], axis=1)


def best_ranks(events, labels, groups, metric):
    gid, keep = assigned(events, labels)
    scores = np.bincount(events.row[keep]*groups+gid, weights=events.weights[metric, keep],
                         minlength=events.n_tokens*groups).reshape(-1, groups)
    return ranks(scores)


def tail_total(events):
    return count_docs(events.doc, events.weights, events.n_docs)


def summary(numerator, denominator, bootstrap):
    estimate = numerator.sum() / denominator.sum() if denominator.sum() else np.nan
    masses = bootstrap @ denominator
    fractions = (bootstrap[masses > 0] @ numerator) / masses[masses > 0]
    bounds = np.quantile(fractions, [.025, .975]).tolist() if len(fractions) else [np.nan, np.nan]
    return float(estimate), *bounds


def group_diagnostics(selection, labels, events, test, names, groups):
    seen = (binary(test) @ membership(labels, groups)).toarray() > 0
    group_frequency = seen.mean(axis=0)
    group_rank = ranks(group_frequency[None, :]).ravel()
    records = []
    for g in range(-1, groups):
        use = labels[events.feature] == g
        own = events.weights[0, use]
        total = own.sum()
        queries = events.row[use]
        for k in TOP_K:
            candidates = selection[queries, g] <= k if g >= 0 else np.zeros(len(queries), dtype=bool)
            records.append(dict(**names, group_id=g, k=k, tail_energy=float(total),
                                group_hit_rate=float(group_frequency[g]) if g >= 0 else np.nan,
                                group_hit_rank=int(group_rank[g]) if g >= 0 else np.nan,
                                load_rate=float((selection[:, g] <= k).mean()) if g >= 0 else 0.,
                                assigned_features=int(np.sum(labels == g)) if g >= 0 else np.nan,
                                covered_tail_energy=float(own[candidates].sum()),
                                hidden_coverage=float(own[candidates].sum()/total) if total else np.nan))
    return records


def score_one(test, events, labels, original, target, freq, train_energy, groups,
              rng, random_draws, hierarchical):
    selection = vote(test, original, target, groups, hierarchical)
    stats = {
        'hidden': covered(events, labels, selection),
        'oracle': np.stack([covered(events, labels, best_ranks(events, labels, groups, i))[i]
                            for i in range(len(METRICS))]),
    }
    # Perfect availability with unlimited group calls. Its denominator includes unassigned tail.
    keep = labels[events.feature] >= 0
    stats['all_groups'] = np.repeat(
        count_docs(events.doc[keep], events.weights[:, keep], events.n_docs)[:, None, :],
        len(TOP_K), axis=1
    )
    permutable = np.flatnonzero(target & (labels >= 0))
    strata = buckets(permutable, freq, train_energy)
    visible_strata = buckets(np.flatnonzero(~target & (original >= 0)), freq, train_energy)
    stats['membership_random'] = np.zeros_like(stats['hidden'])
    stats['full_group_random'] = np.zeros_like(stats['hidden'])
    stats['load_random'] = np.zeros_like(stats['hidden'])
    # Shift entire document routes through a permutation, preserving position and exact expert load.
    rows = np.arange(events.n_tokens).reshape(events.n_docs, events.length)
    for _ in range(random_draws):
        null_labels = shuffle(labels, strata, rng)
        stats['membership_random'] += covered(events, null_labels, selection)
        null_voters = shuffle(original, visible_strata, rng)
        null_selection = vote(test, null_voters, target, groups, hierarchical)
        stats['full_group_random'] += covered(events, null_labels, null_selection)
        p = rng.permutation(events.n_docs)
        stats['load_random'] += covered(events, labels, selection[rows[p].ravel()])
    stats['membership_random'] /= random_draws
    stats['full_group_random'] /= random_draws
    stats['load_random'] /= random_draws
    return stats, selection


def aligned_agreement(a, b, n_groups):
    table = np.zeros((n_groups, n_groups), dtype=int)
    np.add.at(table, (a, b), 1)
    x, y = linear_sum_assignment(-table)
    return table[x, y].sum()/len(a), table


def stability(data, refit, methods, rng, random_draws, groups):
    rows = []
    tables = {}
    persistent = np.intersect1d(data['core'], refit['core'])
    for method in methods:
        seed_method = 'token_ppmi' if method.startswith('token_ppmi_doc') else method
        a = data[f'core__{seed_method}']
        b = refit[f'core__{seed_method}']
        ids = persistent[(a[persistent] >= 0) & (b[persistent] >= 0)]
        if len(ids) == 0:
            continue
        aligned, contingency = aligned_agreement(a[ids], b[ids], groups)
        tables[f'{method}__count_matrix'] = contingency
        tables[f'{method}__feature_ids'] = ids
        base = [aligned_agreement(a[ids], shuffle(b, buckets(ids, data['event_counts'],
                                                             data['feature_energy']), rng)[ids], groups)[0]
                for _ in range(random_draws)]
        ari = adjusted_rand_score(a[ids], b[ids])
        rows.append(dict(method=method, common_eligible=len(persistent), both_assigned=len(ids),
                         aligned_agreement=aligned, matched_random_mean=np.mean(base),
                         matched_random_low=np.quantile(base,.025), matched_random_high=np.quantile(base,.975),
                         adjusted_rand=ari, left_nonempty=len(np.unique(a[ids])), right_nonempty=len(np.unique(b[ids]))))
    return rows, tables


def score_round(data_path, target, model, methods, draws, number_bootstraps, cohort_list, split):
    destination = target if split == 'fresh' else target / split
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(target / f'{model}_labels.npz') as payload:
        data = dict(payload.items())
    with np.load(target / f'{model}_replicate.npz') as payload:
        replication = dict(payload.items())
    groups = int(data['n_groups'])
    test, holdout, length = read_split(data_path / f'{model}_{split}.npz', len(data['tail_frozen']))
    if split == 'fresh':
        assert np.array_equal(holdout, data['holdout_docs'])
    else:
        assert not len(np.intersect1d(holdout, np.r_[data['discovery_docs'],data['replicate_docs'],data['holdout_docs']]))
    rng = np.random.default_rng(55387)
    bootstrap = rng.poisson(1, size=(number_bootstraps, len(holdout))).astype(np.float64)
    stability_rows, contingency = stability(data, replication, methods, rng, draws, groups)
    pd.DataFrame(stability_rows).to_csv(destination / f'{model}_stability.csv', index=False)
    save_npz(destination / f'{model}_stability_raw.npz', **contingency)
    unseen = data['event_counts'] == 0
    low_support = (data['event_counts'] > 0) & ~data['eligible'] & ~data['shared']
    targets = dict(refit=data['tail_refit'], frozen=data['tail_frozen'],
                   expanded=data['tail_refit'] | unseen | low_support)
    label_counts = pd.DataFrame({
        'feature': np.arange(len(unseen)),
        'discovery_events': data['event_counts'], 'discovery_docs': data['doc_counts'],
        'shared': data['shared'], 'eligible': data['eligible'],
        'frozen_tail': data['tail_frozen'], 'refit_tail': data['tail_refit'],
        'unseen': unseen, 'low_support': low_support,
    })
    label_counts.to_csv(destination / f'{model}_cohorts.csv', index=False)
    scores = []
    by_group = []
    per_doc = dict(docs=holdout)
    for tail_set in cohort_list:
        tail = targets[tail_set]
        event = extract_events(test, tail, length, len(holdout))
        den = tail_total(event)
        per_doc[f'{tail_set}__total'] = den
        for method in methods:
            base = 'token_ppmi' if method.startswith('token_ppmi_doc') else method
            stats, selection = score_one(test, event, data[method], data[f'core__{base}'], tail,
                                         data['event_counts'], data['feature_energy'], groups, rng, draws,
                                         hierarchical=method == 'hierarchical')
            per_doc.update({f'{tail_set}__{method}__{k}': x for k, x in stats.items()})
            for mi, metric in enumerate(METRICS):
                for ki, k in enumerate(TOP_K):
                    for control in ('hidden', 'oracle', 'all_groups', 'membership_random',
                                    'full_group_random', 'load_random',
                                    'hidden_minus_membership', 'hidden_minus_group_random', 'hidden_minus_load'):
                        if control == 'hidden_minus_membership':
                            values = stats['hidden'][mi, ki] - stats['membership_random'][mi, ki]
                        elif control == 'hidden_minus_load':
                            values = stats['hidden'][mi, ki] - stats['load_random'][mi, ki]
                        elif control == 'hidden_minus_group_random':
                            values = stats['hidden'][mi, ki] - stats['full_group_random'][mi, ki]
                        else:
                            values = stats[control][mi, ki]
                        val, lo, hi = summary(values, den[mi], bootstrap)
                        scores.append(dict(model=model, tail_set=tail_set, method=method, k=k,
                                           metric=metric, control=control, score=val, ci_low=lo, ci_high=hi,
                                           denominator=float(den[mi].sum()), n_docs=len(holdout),
                                           positive_docs=int((den[mi] > 0).sum()),
                                           positive_token_positions=int(len(np.unique(event.row))),
                                           feature_count=int(np.unique(event.feature).size)))
            if tail_set != 'expanded':
                by_group.extend(group_diagnostics(selection, data[method], event, test,
                                                   dict(model=model,tail_set=tail_set,method=method), groups))
            print(f'{model} {tail_set} {method} done', flush=True)
    pd.DataFrame(scores).to_csv(destination / f'{model}_coverage.csv', index=False)
    pd.DataFrame(by_group).to_csv(destination / f'{model}_group_coverage.csv', index=False)
    save_npz(destination / f'{model}_coverage_raw.npz', **per_doc)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=ROOT / 'routing' / 'pilot')
    parser.add_argument('--models', nargs='+', default=['qwen3', 'qwen35'])
    parser.add_argument('--methods', nargs='+', choices=FORM_METHODS, default=list(FORM_METHODS))
    parser.add_argument('--permutations', type=int, default=12)
    parser.add_argument('--bootstrap', type=int, default=800)
    parser.add_argument('--split', default='fresh', choices=('fresh', 'fresh_independent'))
    parser.add_argument('--cohorts', nargs='+', choices=('refit', 'frozen', 'expanded'),
                        default=['refit', 'frozen', 'expanded'])
    args = parser.parse_args()
    for arm in args.models:
        score_round(args.data, args.out, arm, args.methods, args.permutations, args.bootstrap, args.cohorts, args.split)
