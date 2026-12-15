"""Measure the feature-level decoder spectrum of frozen L14 clusters on CPU."""

import csv
import sys

import numpy as np
from scipy.linalg import eigvalsh

from cluster_config import GROUPS, N_FEATURES, PRIOR, RECORD, RUN

sys.path.insert(0, str(PRIOR))
from group_score import buckets, shuffle

SHUFFLES = 8
SEED = 120423


def spectrum_metrics(gram, expected_energy):
    values = eigvalsh(gram, overwrite_a=True, check_finite=False, driver='evd')[::-1]
    assert values[-1] >= -1e-9 * values[0]
    cumulative = np.maximum(values, 0).cumsum()
    assert np.isclose(cumulative[-1], expected_energy, rtol=1e-9)
    return {
        'r90': int(np.searchsorted(cumulative, 0.9 * cumulative[-1]) + 1),
        'energy_at_128': cumulative[min(128, len(cumulative)) - 1] / cumulative[-1],
        'energy_at_256': cumulative[min(256, len(cumulative)) - 1] / cumulative[-1],
    }


def measure(vectors):
    members, width = vectors.shape
    if members < width:
        gram = vectors @ vectors.T
        row_means = gram.mean(axis=1)
        centered = gram - row_means[:, None] - row_means[None, :] + row_means.mean()
    else:
        gram = vectors.T @ vectors
        mean = vectors.mean(axis=0)
        centered = gram - members * np.outer(mean, mean)
    results = {}
    for method, matrix, ceiling in (
        ('uncentered_svd', gram, min(members, width)),
        ('centered_pca', centered, min(members - 1, width)),
    ):
        metrics = spectrum_metrics(matrix, np.trace(matrix))
        assert 1 <= metrics['r90'] <= ceiling
        results[method] = dict(rank_ceiling=ceiling, **metrics)
    return results


def audit_partition(labels, reference, strata):
    for cell in strata:
        assert np.array_equal(np.sort(labels[cell]), np.sort(reference[cell]))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    decoder = np.load(RUN / 'qwen35_decoder.npy').astype(np.float64)
    assert decoder.shape == (N_FEATURES, 2048) and np.isfinite(decoder).all()
    norms = np.linalg.norm(decoder, axis=1)
    assert np.max(np.abs(norms - 1)) < 1e-5
    print(f'Decoder rows have norm {norms.min():.9f} to {norms.max():.9f}', flush=True)
    raw, summary = [], []
    for groups in GROUPS:
        with np.load(RUN / 'routing' / f'groups{groups}' / 'qwen35_labels.npz') as source:
            labels = source['token_ppmi']
            ids = np.flatnonzero(labels >= 0)
            assert not np.any(source['shared'][ids])
            strata = buckets(ids, source['event_counts'], source['feature_energy'])
        assert np.array_equal(np.unique(labels[ids]), np.arange(groups))
        rng = np.random.default_rng(SEED)
        partitions = [('observed', 0, labels)]
        partitions += [('matched_shuffle', index, shuffle(labels, strata, rng))
                       for index in range(1, SHUFFLES + 1)]
        for condition, index, partition in partitions:
            audit_partition(partition, labels, strata)
            for group in range(groups):
                vectors = decoder[partition == group]
                for method, metrics in measure(vectors).items():
                    raw.append(dict(groups=groups, group_id=group, features=len(vectors),
                                    method=method, condition=condition, shuffle_id=index, **metrics))
            print(f'{groups} groups: {condition} {index} complete', flush=True)
        for observed in (row for row in raw if row['groups'] == groups and row['condition'] == 'observed'):
            controls = [row for row in raw if row['groups'] == groups
                        and row['group_id'] == observed['group_id'] and row['method'] == observed['method']
                        and row['condition'] == 'matched_shuffle']
            assert len(controls) == SHUFFLES and all(row['features'] == observed['features'] for row in controls)
            random_ranks = [row['r90'] for row in controls]
            median = np.median(random_ranks)
            summary.append(dict(
                groups=groups, group_id=observed['group_id'], features=observed['features'],
                method=observed['method'], rank_ceiling=observed['rank_ceiling'],
                observed_r90=observed['r90'], matched_median_r90=median,
                matched_min_r90=min(random_ranks), matched_max_r90=max(random_ranks),
                reduction_fraction=1 - observed['r90'] / median,
                observed_energy_at_128=observed['energy_at_128'],
                observed_energy_at_256=observed['energy_at_256'],
                matched_median_energy_at_128=np.median([row['energy_at_128'] for row in controls]),
                matched_median_energy_at_256=np.median([row['energy_at_256'] for row in controls]),
            ))
        output = RECORD / 'decoder_rank'
        write_table(output / 'decoder_rank_by_group.csv', summary)
        write_table(output / 'decoder_rank_all_runs.csv', raw)


if __name__ == '__main__':
    main()
