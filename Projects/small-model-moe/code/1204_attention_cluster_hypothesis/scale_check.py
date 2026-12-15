"""Re-read fixed groups on nested 4K, 8K, and 16K holdouts and each source."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from panel import OUT
from activation_stats import measures, save, summarize


def rows(file):
    with Path(file).open(newline='') as stream:
        return list(csv.DictReader(stream))


def loss(actual, predicted):
    return -(xlogy(actual, predicted) + xlogy(1 - actual, 1 - predicted)).mean(axis=1)


def read_panel(arm, group_count, method):
    prefix = OUT / 'frequency' / f'groups{group_count}'
    with np.load(prefix / f'{arm}_{method}_joint_raw.npz') as raw:
        moments = dict(raw.items())
    length = int(moments['positions'])
    predicted = [row for row in rows(prefix / f'{arm}_rank_frequency.csv') if row['method']==method and row['build_rank']]
    predicted.sort(key=lambda row: int(row['group']))
    cols = [int(row['group']) for row in predicted]
    model = {f: np.array([float(r[f'{f}_p']) for r in predicted]) for f in ('zipf','exponential','empirical','flat')}
    doc_count = len(moments['docs'])
    order = np.random.default_rng(120434).permutation(doc_count)
    samples = {f'heldout_{n}': order[:n] for n in (4096, 8192, 16384)}
    samples.update({f'source_{j}': np.flatnonzero(moments['sources'] == j) for j in range(3)})
    rank_raw = OUT/'rank'/f'groups{group_count}'/f'{arm}_{method}_h_raw.npz'
    if rank_raw.is_file():
        with np.load(rank_raw) as cached:
            pca = dict(cached.items())
        assert np.array_equal(pca['docs'], moments['docs'])
    else:
        pca = None
    result = []
    for label, take in samples.items():
        current = {key: moments[key][take] if key in ('marginal','joint','histogram') else moments[key]
                   for key in ('marginal','joint','histogram','a','b','positions')}
        p, _, hist, _, phi = measures(current)
        actual = current['marginal'][:, cols] / length
        fit = {name: loss(actual, pp) for name, pp in model.items()}
        metrics = dict(rate_min=float(p.min()), rate_max=float(p.max()),
                       zipf_minus_exp=float((fit['zipf']-fit['exponential']).mean()),
                       zipf_minus_empirical=float((fit['zipf']-fit['empirical']).mean()),
                       empirical_minus_flat=float((fit['empirical']-fit['flat']).mean()),
                       **summarize(hist, phi))
        if pca:
            for rank in (64, 128):
                i = pca['grid'].tolist().index(rank)
                obs = pca['observed_local'][take, i].sum()/pca['observed_total'][take].sum()
                random = [pca[f'{base}_local'][take, i].sum()/pca[f'{base}_total'][take].sum()
                          for base in (k[:-6] for k in pca if k.startswith('shuffle') and k.endswith('_total'))]
                metrics[f'pca_rank{rank}'] = obs
                metrics[f'pca_rank{rank}_minus_random'] = obs - np.mean(random)
        result.append(dict(model=arm, groups=group_count, method=method, panel=label, n_docs=len(take),
                           n_tokens=len(take)*length, **metrics))
    return result


if __name__ == '__main__':
    collected = []
    for arm in ('qwen3','qwen35'):
        for group_count in (8, 32):
            collected.extend(read_panel(arm, group_count, 'token_ppmi'))
    save(OUT/'scale_sensitivity.csv', collected)
