"""Compare low- and high-frequency group coverage on the same held-out rare-feature events."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from group_fit import ROOT, binary, membership, read_split, save_npz
from group_score import TOP_K, best_ranks, buckets, covered, extract_events, shuffle, summary, tail_total, vote


def rarity_round(data_dir, labels_dir, model, split, cohort, methods, repeats):
    with np.load(labels_dir / f'{model}_labels.npz') as payload:
        fit = dict(payload.items())
    target = fit[f'tail_{cohort}']
    n_groups = int(fit['n_groups'])
    train, train_ids, _ = read_split(data_dir / f'{model}_build.npz', len(target))
    test, holdout_ids, holdout_length = read_split(data_dir / f'{model}_{split}.npz', len(target))
    assert np.array_equal(train_ids, fit['discovery_docs'])
    assert not np.intersect1d(train_ids, holdout_ids).size
    if split == 'fresh_independent':
        assert not np.intersect1d(np.r_[fit['holdout_docs'],fit['replicate_docs']], holdout_ids).size
    actual_events = extract_events(test, target, holdout_length, len(holdout_ids))
    rng = np.random.default_rng(48155)
    bootstrap = rng.poisson(1, size=(1000, len(holdout_ids)))
    data = dict(docs=holdout_ids)
    rows = []
    for method in methods:
        labels = fit[method]
        base = 'token_ppmi' if method.startswith('token_ppmi_doc') else method
        core = fit[f'core__{base}']
        hit = (binary(train) @ membership(labels, n_groups)).toarray() > 0
        prevalence = hit.mean(axis=0)
        order = np.lexsort((np.arange(n_groups), prevalence))
        strata = buckets(np.flatnonzero(target & (labels >= 0)), fit['event_counts'], fit['feature_energy'])
        random_labels = [shuffle(labels, strata, rng) for _ in range(repeats)]
        ranks = vote(test, core, target, n_groups)
        oracle = best_ranks(actual_events, labels, n_groups, metric=0)
        for i, group_ids in enumerate(np.array_split(order, 4), 1):
            ids = np.isin(labels, group_ids)
            score_events = actual_events.on(ids)
            den = tail_total(score_events)[0]
            real = covered(score_events, labels, ranks)[0]
            best = covered(score_events, labels, oracle)[0]
            null = np.mean([covered(score_events, x, ranks)[0] for x in random_labels], axis=0)
            key = f'{method}__frequency_quartile_{i}'
            data.update({f'{key}__den': den, f'{key}__hidden': real, f'{key}__oracle': best, f'{key}__null': null})
            for idx, k in enumerate(TOP_K):
                for control, values in (('hidden',real), ('oracle',best), ('membership_random',null),
                                        ('hidden_minus_membership',real-null)):
                    est, lo, hi = summary(values[idx], den, bootstrap)
                    rows.append(dict(model=model, split=split, cohort=cohort, method=method,
                                     discovery_hit_rate_quartile=i, k=k, control=control,
                                     discovery_hit_rate_min=prevalence[group_ids[0]],
                                     discovery_hit_rate_max=prevalence[group_ids[-1]],
                                     n_groups=len(group_ids), denominator_tail_energy=den.sum(),
                                     heldout_tail_events=len(score_events.row), heldout_docs_with_tail=int((den > 0).sum()),
                                     active_calls_per_token=float((ranks <= k).sum(axis=1).mean()),
                                     coverage=est, ci_low=lo, ci_high=hi))
    path = labels_dir if split == 'fresh' else labels_dir / split
    path.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(path / f'{model}_rarity_{cohort}.csv', index=False)
    save_npz(path / f'{model}_rarity_{cohort}_raw.npz', **data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--models', nargs='+', default=['qwen3','qwen35'])
    p.add_argument('--methods', nargs='+', default=['token_ppmi','token_ppmi_doc'])
    p.add_argument('--split', choices=('fresh','fresh_independent'), default='fresh')
    p.add_argument('--cohort', choices=('refit','frozen'), default='refit')
    p.add_argument('--permutations', type=int, default=24)
    a = p.parse_args()
    for model_name in a.models:
        rarity_round(a.data, a.out, model_name, a.split, a.cohort, a.methods, a.permutations)
