import numpy as np
import pytest

import g1_report as report


def test_direction_ties_and_action_free_choice():
    predicted = np.array([[-2., -1.], [0., 0.], [2., 2.], [1., 2.]])
    np.testing.assert_array_equal(report.choose(predicted), [0, 0, 1, 2])
    np.testing.assert_array_equal(report.choose(predicted, forced=True), [2, 1, 1, 2])
    record = dict(empty_a=False, b_mask_all=np.array([True, False]), b_start=np.array([5., 9.]),
                  b_immediate_shared=np.array([4., 2.]), b_immediate_private=np.array([3., 3.]))
    n, gains = report.gains(record, 'all', 'immediate')
    assert n == 1
    np.testing.assert_array_equal(gains, [0., 1., 2.])
    assert report.interval([2., 0., -1.], draws=16)['wins'] == 1
    assert report.interval([np.nan], draws=16)['mean'] is None


def test_ridge_standardizes_only_fit_and_drops_fit_constants():
    x = np.array([[-1., 3.], [0., 3.], [1., 3.]])
    y = np.array([[1., 3.], [2., 2.], [3., 1.]])
    point = np.array([[.5, 90.]])
    fit = report.ridge(x, y, point)
    np.testing.assert_allclose(fit, [[2. + .5 / 1.1, 2. - .5 / 1.1]])
    np.testing.assert_allclose(report.ridge(x, y, np.r_[point, [[10000., -400.]]])[:1], fit)
    np.testing.assert_array_equal(report.ridge(x[:, 1:], y, point[:, 1:]), [[2., 2.]])


def test_load_permutation_preserves_actions_within_donor_and_missing_bucket():
    values = np.array([[0., 2., 300.], [0., 6., 500.], [0., 100., 4.], [0., 200., 12.]])
    actions = np.array([0, 1, 2, 2])
    experts = np.array([1, 1, 2, 2])
    expected, draws = report.load_match(values, actions, experts, draws=64)
    np.testing.assert_array_equal(expected, [1., 3., 4., 12.])
    assert set(draws) == {4.5, 5.5}
    np.testing.assert_array_equal(report.load_match(values, actions, experts, draws=64)[1], draws)
    values[1] = np.nan
    expected, draws = report.load_match(values, actions, experts, draws=64)
    assert np.isnan(expected[1])
    assert set(draws) == {16. / 3., 18. / 3.}


def test_external_split_uses_original_first_half_only_and_rejects_overlap():
    def source(rows, corpus):
        return dict(records=[{'rows': np.array([[i]])} for i in rows], corpus=corpus,
                    source=dict(mix_sha256='same'), cfg=dict(layer=1, lr=.006, k=8))
    original = source([1, 2, 3, 4], 'a')
    external = source([5, 6, 7], 'b')
    fit, test = report.split_records(original, external)
    assert fit == original['records'][:2] and test is external['records']
    with pytest.raises(AssertionError, match='overlap'):
        report.split_records(original, source([2, 5, 6], 'b'))
