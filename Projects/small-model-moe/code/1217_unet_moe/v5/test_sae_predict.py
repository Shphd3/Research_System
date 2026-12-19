import numpy as np
import pytest

import sae_predict as predict


def test_fold_blocks_cover_directed_edges_and_hold_out_both_endpoints():
    m = 24
    counts = np.zeros((m, m), dtype=int)
    for a, b, train, test in predict.blocks(m):
        hold = np.isin(np.arange(m) % 6, [a, b])
        assert not (train[hold].any() or train[:, hold].any())
        assert not (test[~hold].any() or test[:, ~hold].any())
        assert np.array_equal(test, test.T)
        counts += test
    np.testing.assert_array_equal(counts, ~np.eye(m, dtype=bool))


def test_oof_signal_beats_nuisance_and_positive_prediction_has_positive_transfer():
    rng = np.random.default_rng(71)
    m = 24
    nuisance = rng.normal(size=(m, m))
    signal = rng.normal(size=(m, m))
    x = np.stack((nuisance, signal, np.ones_like(signal)), axis=-1)
    y = .05 * nuisance + 2 * signal
    models = {'nuisance': [0, 2], 'simple': [0, 2], 'full': [0, 1, 2]}
    oof, valid, folds, reports = predict.cross_validate(x, y, models)
    stats = {row['predictor']: row for row in predict.metrics(y, oof, valid)}
    assert (folds[valid] >= 0).all() and stats['full']['n'] == m * (m - 1)
    assert stats['full']['delta_r2_simple'] > .9
    assert stats['full']['delta_r2_simple_lo'] > .8
    assert stats['full']['top_bottom'] > 1 and stats['full']['positive_sign_rate'] > .95
    assert {row['active_columns'] for row in reports if row['predictor'] == 'full'} == {2}
    np.testing.assert_array_equal(np.isnan(oof['full']), np.eye(m, dtype=bool))


def test_clean_counts_targets_per_edge_and_diagonal_uses_same_position_controls():
    m, n = 2, 9
    source = dict(token=np.repeat([1, 2], n), target=np.repeat([10, 11], n))
    token = np.full(m * n, 3)
    target = dict(token=token, target=np.full(m * n, 12))
    target['token'][0] = 2
    target['target'][n] = 10
    clean = predict.clean_positions(source, target, m, n)
    change = np.zeros((m, m, n))
    change[0, 0] = 3
    change[1, 1] = 5
    change[1, 0, 0] = 1000
    change[0, 1, 0] = 2000
    switched = np.zeros_like(change, dtype=bool)
    switched[0, 0, 1] = True
    y, count, keep = predict.condition_values(change, switched, clean, 'clean')
    np.testing.assert_array_equal(count, [[9, 8], [8, 9]])
    np.testing.assert_array_equal(y, [[3, 0], [0, 5]])
    summary, rows = predict.diagonal(change, keep, switched, np.zeros((m, n)), [8, 9])
    assert [row['n'] for row in rows] == [8, 8]
    assert [row['effect'] for row in rows] == [3, 5]
    assert summary['positive'] == summary['n'] == 16 and summary['effect'] == 4
    assert rows[0]['matched_switch_rate'] == 1 / 8
    target['token'][1] = 2
    clean = predict.clean_positions(source, target, m, n)
    y, count, keep = predict.condition_values(change, switched, clean, 'clean')
    assert count[1, 0] == 7 and np.isnan(y[1, 0]) and not keep[1, 0].any()
    _, count, keep = predict.condition_values(change, switched, clean, 'no_switch')
    assert count[0, 0] == 8 and not keep[0, 0, 1] and keep[1, 0, 0]


def test_design_uses_fit_only_and_has_finite_cooccurrence_basis():
    m, n, width = 3, 6, 16
    rng = np.random.default_rng(9)
    size = m * n
    fit = {key: rng.uniform(1, 2, size=size) for key in ('activation', 'pos', 'nll', 'token_count',
                                                          'target_count', 'token_repeated', 'target_in_prefix')}
    fit.update(token=np.repeat([3, 4, 3], n), target=np.arange(size), G=rng.normal(size=(size, 16)),
               scores=rng.normal(size=(size, 4)), pair_nll=rng.normal(size=(size, 6)),
               sae_idx=np.tile([0, 1], (size, 1)), sae_values=np.tile([2., 0.], (size, 1)),
               random_idx=np.tile([1, 2], (size, 1)), random_values=np.tile([1., 1.], (size, 1)))
    meta = dict(m=m, n=n, feature=np.arange(m), encoder=rng.normal(size=(width, 16)),
                decoder=rng.normal(size=(width, 16)), dev_document_frequency=np.arange(width),
                dev_document_count=16, dev_position_count=100,
                dev_top16_gram=np.array([[30, 0, 4], [0, 20, 6], [4, 6, 10]]))
    design, names, models, center, basis = predict.build_design(fit, meta, np.ones(m), np.eye(m), 'G')
    col = {name: design[..., i] for i, name in enumerate(names)}
    assert col['token_hist_dot'][0, 2] == pytest.approx(1.) and col['token_hist_dot'][0, 1] == 0
    assert col['sae_dot'][1, 2] == pytest.approx(4.)
    assert col['dev_pmi_defined'][0, 1] == 0 and col['dev_pmi'][0, 1] == 0
    assert col['dev_pmi'][0, 2] == pytest.approx(np.log(.04 / (.3 * .1)))
    assert col['dev_phi'][0, 1] == pytest.approx(-.06 / np.sqrt(.3 * .7 * .2 * .8))
    assert set(models['simple_sae']) > set(models['simple'])
    assert names.index('fit_gradient_cosine') not in models['simple']
    assert names.index('utility_dot') not in models['nuisance']
    np.testing.assert_allclose(center, fit['G'].mean(0))
    assert basis.shape == (16, 16) and np.isfinite(design).all()


def test_constant_data_has_undefined_correlation_and_empty_condition_stops():
    m = 18
    design = np.ones((m, m, 1))
    y = np.ones((m, m))
    columns = {'nuisance': [0], 'simple': [0]}
    pred, valid, _, _ = predict.cross_validate(design, y, columns)
    rows = predict.metrics(y, pred, valid)
    assert all(row['spearman'] is None and row['r2'] is None and row['top_bottom'] is None for row in rows)
    assert all(row['mse'] == 0 and row['sign_agreement'] == 1 for row in rows)
    with pytest.raises(predict.EmptyCondition, match='off-diagonal'):
        predict.cross_validate(design, np.full((m, m), np.nan), columns)
    y[:] = np.nan
    y[0, 1] = 1
    with pytest.raises(predict.EmptyCondition, match='no eligible training'):
        predict.cross_validate(design, y, columns)
