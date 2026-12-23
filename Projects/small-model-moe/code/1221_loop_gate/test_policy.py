"""Run small CPU checks with python test_policy.py."""

import unittest

import numpy as np

import policy


class PolicyTest(unittest.TestCase):
    def test_ridge_has_centered_intercept_and_constant_scale(self):
        x = np.array([[[1., 10., 4.], [2., 9., 4.]], [[4., 12., 4.], [8., 11., 4.]]])
        y = np.array([[[2., 3.], [3., -1.]], [[5., 7.], [6., 2.]]])
        fit = policy.ridge(x, y, 'cpu')
        raw = x.reshape(4, 3)
        labels = y.reshape(4, 2)
        expected_scale = np.array([raw[:, 0].std(), raw[:, 1].std(), 1.])
        z = (raw - raw.mean(0)) / expected_scale
        expected = np.linalg.solve(z.T @ z + .4 * np.eye(3), z.T @ (labels - labels.mean(0)))
        np.testing.assert_allclose(fit['coef'], expected, atol=1.e-14, rtol=1.e-14)
        np.testing.assert_array_equal(fit['scale'], expected_scale)
        np.testing.assert_allclose((z @ fit['coef'] + fit['intercept']).mean(0), labels.mean(0))
        np.testing.assert_array_equal(fit['coef'][2], 0.)

    def test_a_and_b_use_only_feasible_action_ids_and_stable_ties(self):
        costs = np.array([[[0., 5., -100., 2., 1., -1.],
                           [0., 4., -100., 4., 4., 0.]]])
        a = policy.decide('A', costs)
        b = policy.decide('B', costs)
        np.testing.assert_array_equal(a, [[5, 0]])
        np.testing.assert_array_equal(b, [[4, 1]])
        np.testing.assert_array_equal(policy.ROUTED_COUNTS[a], 3)
        np.testing.assert_array_equal(policy.ROUTED_COUNTS[b], 2)
        np.testing.assert_array_equal(policy.replay(costs, b), [[1., 4.]])

    def test_c_pairs_adjacent_documents_at_each_column_without_labels(self):
        costs = np.zeros((4, 3, 6))
        costs[0, 0, 2] = -5.
        costs[1, 1, 2] = -6.
        costs[2, 0, 0] = -4.
        costs[3, 2, 0] = -7.
        costs[..., 4] = -100.
        actual = policy.decide('C', costs)
        expected = [[2, 0, 1], [0, 2, 1], [0, 1, 2], [2, 1, 0]]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(policy.ROUTED_COUNTS[actual].reshape(2, 2, 3).sum(1), 4)

    def test_read_quota_and_random_expectation(self):
        qangle = np.array([[1., 2., 1.], [3., 2., 0.]])
        np.testing.assert_array_equal(policy.read_decision(qangle), [[6, 0, 0], [0, 6, 6]])
        nll = np.arange(42).reshape(2, 3, 7)
        np.testing.assert_array_equal(policy.random_expectation('A', nll), (nll[..., 0] + nll[..., 5]) / 2.)
        np.testing.assert_allclose(policy.random_expectation('B', nll),
                                   (nll[..., 1] + nll[..., 3] + nll[..., 4]) / 3.)
        np.testing.assert_array_equal(policy.random_expectation('C', nll), nll[..., 1])
        np.testing.assert_array_equal(policy.random_expectation('read', nll), (nll[..., 0] + nll[..., 6]) / 2.)

    def test_frequency_and_visible_prefix_make_three_disjoint_buckets(self):
        train = np.full((1, 145), 2)
        ids = np.zeros((2, 145), dtype=np.int64)
        ids[0, 128:133] = [9, 2, 9, 8, 8]
        ids[1, 129:132] = [6, 6, 2]
        masks = policy.bucket_masks(train, ids)
        np.testing.assert_array_equal(np.stack(tuple(masks.values())).sum(axis=0), 1)
        np.testing.assert_array_equal(masks['common'][:, :4], [[True, False, False, False],
                                                               [False, False, True, False]])
        np.testing.assert_array_equal(masks['rare_first'][:, :4], [[False, False, True, False],
                                                                   [True, False, False, False]])
        np.testing.assert_array_equal(masks['rare_seen'][:, :4], [[False, True, False, True],
                                                                  [False, True, False, True]])

    def test_target_sign_and_kl_use_native_as_center(self):
        loss = np.array([[[3., 2., 4., 3., 1., 5., 15.]]])
        kl = np.array([[[.25, .5, .25, 1., .75, .5, 4.]]])
        response = policy.targets(dict(nll=loss, kl=kl))
        np.testing.assert_array_equal(response['ce'], [[[0., -1., 1., 0., -2., 2.]]])
        np.testing.assert_array_equal(response['kl'], [[[0., .25, 0., .75, .5, .25]]])
        np.testing.assert_array_equal(response['sign'], [[[0., -1., 1., 0., -1., 1.]]])

    def test_confidence_intervals_resample_pair_means_in_shared_draws(self):
        contrast = np.arange(16.).reshape(4, 2, 2)
        weights = np.array([[1., 0.], [.5, .5], [0., 1.]])
        pair1, pair2 = contrast[:2].mean((0, 1)), contrast[2:].mean((0, 1))
        expected = np.quantile(np.array([pair1, (pair1 + pair2) / 2, pair2]), [.025, .975], axis=0)
        np.testing.assert_array_equal(policy.paired_intervals(contrast, weights), expected)


if __name__ == '__main__':
    unittest.main()
