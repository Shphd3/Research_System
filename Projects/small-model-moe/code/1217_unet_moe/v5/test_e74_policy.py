import numpy as np
import pytest

import e74_policy as policy


def test_fit_standardization_has_no_test_statistics_and_handles_constant_columns():
    fit = np.array([[0., 3., 6.], [2., 3., 10.]])
    test = np.array([[4., 99., 9.], [100., -99., 0.]])
    a, b = policy.normalized_pair(fit, test, standardize=True)
    np.testing.assert_allclose(a, np.array([[-1., -1.], [1., 1.]]) / np.sqrt(2))
    np.testing.assert_allclose(b[0], np.array([3., .5]) / np.linalg.norm([3., .5]))
    np.testing.assert_array_equal(b[:1], policy.normalized_pair(fit, test[:1], standardize=True)[1])
    zeros, vanished = policy.normalized_pair(np.ones((2, 1)), np.zeros((1, 1)), standardize=True)
    assert zeros.shape == (2, 0) and vanished.shape == (1, 0)


def test_calibration_views_ignore_gold_and_group_labels():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(24, 8))
    calibration = dict(z=z, read=z @ np.diag(np.arange(1, 9)), token=np.arange(24) % 3,
                       frequency_group=np.arange(24) % 2)
    cal = policy.calibrate(calibration, 8)
    data = {key: np.arange(2) for key in policy.PREFIX}
    data.update(token=np.array([0, 7]), z=z[:2], read=calibration['read'][:2], post=z[2:4],
                router_scores=z[4:6, :4], **{key: rng.normal(size=(2, 6, 4)) for key in policy.HEAD})
    result = policy.feature_views(data, cal)
    changed = policy.feature_views(dict(data, target=[99, 98], kind=[2, 0], line=[100, 101]), cal)
    for name in result:
        np.testing.assert_array_equal(result[name], changed[name])
    np.testing.assert_allclose(result['z_token_residual'][1], z[1] - z.mean(axis=0))
    np.testing.assert_allclose(result['z_pca_residual'], 0, atol=1e-14)
    assert policy.view_timing(('P', 'z', 'Hprev')) == 'pre_l4_previous_head_history'
    assert policy.view_timing(('P', 'z', 'H')) == 'post_l4_read'


def test_ridge_keeps_fit_intercept_and_equal_weights():
    fit_y = np.array([[[-1., -3., -2.]], [[-12., -19., -14.]]])
    first = (np.eye(2), np.array([[1., 0.]]))
    second = (3 * np.eye(2), np.array([[0., 2.]]))
    result = policy.predict({'a': first, 'b': second}, ('a', 'b'), fit_y)
    centered = policy.centered_response(fit_y)
    mean = centered.mean(axis=0)
    expected = mean + (.5 * (centered[0] - mean) + (centered[1] - mean)) / 3
    np.testing.assert_allclose(result[0], expected)
    assert result.argmax(axis=-1).item() == 0
    zeros = (np.zeros((2, 2)), np.zeros((1, 2)))
    np.testing.assert_array_equal(policy.predict({'a': zeros}, ('a',), fit_y)[0], mean)


def test_raw_negative_utility_ties_and_paired_metrics():
    blocks = np.repeat(np.arange(6), 3)
    kinds = np.tile(np.arange(3), 6)
    y = np.column_stack((-3. - blocks, -5. - blocks, -3. - blocks + kinds))
    prediction = policy.centered_response(y)
    actions = prediction.argmax(axis=1)
    row, *per_kind = policy.evaluate(y, prediction, actions, 0, blocks, kinds)
    assert row['gain'] < 0 and row['gain_vs_constant'] == row['lo'] == row['hi'] == 1.
    assert row['max_action_hit'] == 1 and row['r2_c_minus_a'] == pytest.approx(1.)
    assert row['pearson_c_minus_a'] == pytest.approx(1.) and row['load_2'] == pytest.approx(2 / 3)
    assert per_kind[0]['pearson_c_minus_a'] is per_kind[0]['r2_c_minus_a'] is None
    uniform = next(policy.evaluate(y, np.zeros_like(y), None, 0, blocks, kinds))
    assert uniform['gain'] == pytest.approx(y.mean())
    assert uniform['max_action_hit'] == pytest.approx(4 / 9)


def test_alignment_and_info_axis():
    panel = dict(line=np.arange(4), pos=np.arange(4) + 16, token=np.arange(4) + 5)
    policy.align(panel, panel)
    with pytest.raises(AssertionError, match='line'):
        policy.align(dict(panel, line=panel['line'][::-1]), panel)
    keep = np.array([True, False, True, False])
    arms = {(group, 'info', i): {'gain': (np.arange(4) + 10 * g + 100 * i).reshape(1, 4, 1)}
            for g, group in enumerate(policy.GROUPS) for i in range(3)}
    values = policy.utilities(arms, keep)
    np.testing.assert_array_equal(values[:, 1, 2], [210, 212])
    code = policy.dense_code(np.array([[3, 1], [0, 2]]), np.array([[1., 0.], [2., 3.]]), 4)
    np.testing.assert_array_equal(code, [[0., 0., 0., 1.], [2., 0., 3., 0.]])
