from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

import e6_figures as figures


def test_source_hash_is_checked_before_csv_parse(tmp_path):
    folder = tmp_path / 'analysis' / 'fixture'
    folder.mkdir(parents=True)
    path = folder / 'levels.csv'
    payload = b'nll\n1.5\n'
    path.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    (folder / 'manifest.json').write_text(json.dumps({'files': {path.name: digest}}))
    source = str(path.relative_to(tmp_path))
    sources = figures.Sources(tmp_path)
    assert sources.csv(source)['nll'].tolist() == [1.5]
    assert sources.index[source]['sha256'] == digest
    path.write_bytes(b'nll\n1.6\n')
    with pytest.raises(AssertionError, match='levels.csv'):
        sources.csv(source)


def test_learning_keeps_only_measured_steps_and_pairs_each_start():
    rows = []
    for i, lm in enumerate(('pooled', '2842a', '2843a', '2844a', '2845a')):
        for j, mode in enumerate(figures.ARCHITECTURES):
            for step in (0, 32, 64, 96):
                delta = (j - 1) * step / 1000
                rows.append(dict(run=f'{lm}-{mode}', lm=lm, mode=mode, step=step, answers=4096 * step,
                                 bucket='tail_first', nll=5. + i + delta, delta_from_start=delta))
    source = pd.DataFrame(rows)
    actual = figures.learning_values(source, 64)
    assert sorted(actual['step'].unique()) == [0, 32, 64]
    expert = actual.loc[actual['lm'].eq('2843a') & actual['mode'].eq('split') & actual['step'].eq(64)].iloc[0]
    assert expert['targets_million'] == pytest.approx(.262144)
    assert expert['change_mnat'] == pytest.approx(64.)
    assert expert['vs_standard_mnat'] == pytest.approx(128.)
    with pytest.raises(KeyError):
        figures.learning_values(source.drop(index=1), 64)


def test_review_recounts_archive_shape_decomposition_and_levels():
    counts = np.ones((2, len(figures.BUCKETS)), dtype=int)
    counts[1, 0] = 8
    sums = np.empty((3, 4, *counts.shape), dtype=float)
    sums[:] = np.array([5., 2., 3., .5])[None, :, None, None] * counts
    sums[1, 0, 1, 0] += 1e-4
    metrics = (*figures.METRICS, 'common_mass')
    archive = dict(counts=counts, sums=sums, stages=figures.STAGES, metrics=metrics, buckets=figures.BUCKETS,
                   line=np.arange(2), index=np.arange(2), steps=(128, 192, 192))
    rows = []
    for s, (stage, step) in enumerate(zip(figures.STAGES, archive['steps'], strict=True)):
        for b, bucket in enumerate(figures.BUCKETS):
            n = int(counts[:, b].sum())
            totals = dict(zip(metrics, sums[s, :, :, b].sum(axis=1), strict=True))
            rows.append(dict(stage=stage, step=step, bucket=bucket, n=n,
                             **{key: value / n for key, value in totals.items()},
                             **{f'{key}_sum': value for key, value in totals.items()}))
    levels = pd.DataFrame(rows)
    result, _ = figures.check_review(archive, levels)
    np.testing.assert_array_equal(result, sums[:, :3])
    with pytest.raises(AssertionError):
        figures.check_review(dict(archive, sums=sums[:, :, :1]), levels)
    bad = sums.copy()
    # The same residual accepted for eight targets must fail for one target.
    bad[1, 0, 0, 0] += 1e-4
    with pytest.raises(AssertionError, match='Review NLL decomposition'):
        figures.check_review(dict(archive, sums=bad), levels)
    wrong_levels = levels.copy()
    wrong_levels.loc[0, 'nll'] += .01
    with pytest.raises(AssertionError):
        figures.check_review(archive, wrong_levels)


def test_review_paired_model_average_and_selected_target_denominator():
    counts = np.array([[1], [3]])
    panels = np.zeros((2, 3, 3, 2, 1))
    panels[:, 0, 0, :, 0] = [[20., 60.], [30., 90.]]
    panels[:, 1, 0, :, 0] = panels[:, 0, 0, :, 0] + [[1., 9.], [3., 15.]]
    panels[:, 2, 0, :, 0] = panels[:, 0, 0, :, 0] + [[-1., 3.], [1., 9.]]
    panels[:, :, 1] = panels[:, :, 0] * .75
    panels[:, :, 2] = panels[:, :, 0] * .25
    estimates, starts = figures.review_estimates(panels, counts, ['tail_first'], draws=64, seed=7)
    nll = estimates.loc[estimates['metric'].eq('nll')]
    assert nll['n'].tolist() == [4, 4, 4]
    assert nll['point'].tolist() == [3.5, 1.5, -2.]
    assert starts.loc[starts['metric'].eq('nll'), 'point'].tolist() == [2.5, 4.5, .5, 2.5, -2., -2.]
    sampled = np.random.default_rng(7).integers(2, size=(64, 2))
    old = np.array([2., 12.])[sampled].sum(1) / counts[:, 0][sampled].sum(1)
    np.testing.assert_allclose(nll.iloc[0][['lower', 'upper']].to_numpy(dtype=float), np.percentile(old, [2.5, 97.5]))
    np.testing.assert_allclose(nll.iloc[2][['lower', 'upper']].to_numpy(dtype=float), [-2., -2.])


def test_development_uses_architecture_specific_origins():
    rows = []
    for i, (condition, runs) in enumerate(figures.DEVELOPMENT.items()):
        for j, (mode, run) in enumerate(zip(figures.ARCHITECTURES, runs, strict=True)):
            group, within = 1. + j + .02 * i, 4. + .01 * i
            rows.append(dict(run=run, stage='mix', bucket='tail_first', mode=mode, lm='one', step=128, n=30,
                             group_nll=group, within_nll=within, nll=group + within))
    values = figures.development_values(pd.DataFrame(rows))
    np.testing.assert_allclose(values.loc[values['condition'].eq('original'), 'nll_mnat'], 0.)
    raw = values.loc[values['condition'].eq('raw_tail')]
    assert raw['reference'].tolist() == list(figures.DEVELOPMENT['original'])
    np.testing.assert_allclose(raw['nll_mnat'], 60.)
    np.testing.assert_allclose(raw['group_share'], 2 / 3)
