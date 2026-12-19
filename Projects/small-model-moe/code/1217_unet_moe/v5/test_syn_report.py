import numpy as np
import pytest

import syn_report as report


def test_pairing_excludes_either_shared_token_and_reports_zero_sources():
    source, target = np.array([0, 13, 26]), np.array([1, 12, 27])
    zero = np.array([False, True, False])
    displacement = np.array([.03, 0., .03])
    i, j, counts = report.eligible_pairs(source, target, zero, displacement, .03)
    assert list(zip(source[i], target[j])) == [(0, 27), (26, 1), (26, 12)]
    assert counts == dict(zero_sources=1, excluded_zero_pairs=1, excluded_shared_token_pairs=5)
    with pytest.raises(AssertionError):
        report.eligible_pairs(source, target, zero, np.array([.03, .03, .03]), .03)
    with pytest.raises(AssertionError):
        report.eligible_pairs(source, target, zero, np.array([.02, 0., .03]), .03)
    all_zero = report.eligible_pairs(source, target, np.ones(3, dtype=bool), np.zeros(3), .03)
    assert not len(all_zero[0]) and all_zero[2]['zero_sources'] == 3


def test_training_scaler_and_mean_loss_penalty():
    x = np.array([[1., .1], [2., .1], [3., .1]])
    y = np.array([-1., 0., 1.])
    mean, scale, intercept, beta = report.fit_ridge(x, y)
    np.testing.assert_array_equal(mean, [2., .1])
    np.testing.assert_allclose(scale, [np.sqrt(2 / 3), 1.])
    assert intercept == 0 and beta[1] == 0
    test = np.array([[20., .1], [40., .1]])
    prediction = intercept + ((test - mean) / scale) @ beta
    np.testing.assert_allclose(prediction, [18 / 1.001, 38 / 1.001])
    repeated = report.fit_ridge(np.repeat(x, 5, axis=0), np.repeat(y, 5))
    for got, expected in zip(repeated, (mean, scale, intercept, beta), strict=True):
        np.testing.assert_allclose(got, expected)


def test_feature_blocks_do_not_read_evaluation_arrays_or_insert_sae_into_controls():
    h = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    idx = np.tile(np.arange(4), (3, 1))
    values = np.array([[2., 0., 0., 0.], [1., 1., 0., 0.], [0., 1., 0., 0.]])
    a = dict(source_cue=np.array([0, 1]), target_cue=np.array([2]), train_count=np.array([8, 4, 0]),
             support_n=np.array([4, 5, 6]), support_nll=np.array([1., 2., 3.]), source_n=np.array([2, 3]),
             centered=h, pca4=h, support_grad_norm_qk=np.ones(3), support_grad_qk=h,
             gate_scores=h, gate_prior=np.array([[.8, .2], [.7, .3], [.1, .9]]), utilities=h,
             pair_e=np.array([1, 0, 1]), random_idx=idx, random_values=values,
             sae_idx=idx, sae_values=values)
    for field in ('alias', 'item', 'answer'):
        a[f'support_{field}_hist'] = np.array([[.25, .75], [.1, .9], [.5, .5]])
    i, j = np.array([0, 1]), np.array([0, 0])
    blocks = report.features(a, 'qk', i, j)
    np.testing.assert_allclose(blocks['C']['alias_overlap'], [.75, .6])
    np.testing.assert_array_equal(blocks['sae']['sae_jaccard'], [0., .5])
    np.testing.assert_array_equal(blocks['oracle']['same_function'], [True, False])
    for key in ('target_n', 'target_before', 'target_after', 'target_answer_hist', 'target_alias_hist', 'target_item_hist'):
        a[key] = np.full(3, np.nan)
    a['sae_values'] = values * 7
    changed = report.features(a, 'qk', i, j)
    for view in ('C', 'simple'):
        names, matrix = report.design_matrix(blocks, view)
        assert all('sae' not in name for name in names)
        np.testing.assert_array_equal(matrix, report.design_matrix(changed, view)[1])
    assert not np.array_equal(report.design_matrix(blocks, 'simple+amplitude')[1],
                              report.design_matrix(changed, 'simple+amplitude')[1])
    assert not any('same_function' in report.design_matrix(blocks, view)[0]
                   for view in report.DESIGNS if 'oracle' not in view)


def test_selection_uses_highest_prediction_and_ascending_source_tie_breaks():
    actual = np.array([8., -2., 1., 4., 9.])
    prediction = np.array([1., 1., -1., 0., -1.])
    result = report.selection(actual, prediction, np.array([13, 0, 4, 17, 2]), np.array([20, 20, 20, 40, 40]))
    assert result == dict(n_targets=2, selected_gain=1., random_gain=(7 / 3 + 13 / 2) / 2, best_gain=8.5)
    score = report.score(np.ones(2), np.zeros(2), np.array([1, 2]), np.array([3, 3]))
    assert score['r2'] is score['rank_corr'] is None and score['sign_accuracy'] == 0


def test_similarity_zero_and_world_interval():
    z = np.zeros((2, 3))
    np.testing.assert_array_equal(report.cosine(z, z), [0., 0.])
    np.testing.assert_array_equal(report.jaccard(z, z), [0., 0.])
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    assert report.interval([.02, None], draws) == dict(point=.02, lower=.02, upper=.02, n_worlds=1, valid_draws=2)
    assert report.function_summary(np.array([.3, .1, .2]), np.array([True, False, False]))['n_other'] == 2
