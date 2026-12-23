"""Small NumPy-only checks for the fixed probe analysis."""

import unittest

import numpy as np

import analyze_probe as probe


class AnalyzeProbeTest(unittest.TestCase):
    def test_product_features_use_float32_and_leave_base_intact(self):
        x = np.array([[[200., 3.], [100., -4.]]], dtype=np.float16)
        layer = dict(x=x, diag=np.arange(20, dtype=np.float32).reshape(1, 2, 10),
                     prev_x=x + 1, prev_sh=2 * x, prev_p=-x)
        before = {key: value.copy() for key, value in layer.items()}
        base = probe.feature_matrix(layer, 'base')
        np.testing.assert_array_equal(base[..., :5], layer['diag'][..., :5])
        np.testing.assert_array_equal(base[..., 5:], x)
        for name, key in probe.MULTIPLIERS.items():
            result = probe.feature_matrix(layer, name)
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(result[..., :base.shape[-1]], base)
            np.testing.assert_array_equal(result[..., base.shape[-1]:], x.astype(np.float32) * layer[key])
        for key in before:
            np.testing.assert_array_equal(layer[key], before[key])

    def test_scaling_and_intercept_only_use_fit_rows(self):
        x = np.array([[[0., 7.], [2., 7.]], [[4., 7.], [6., 7.]],
                      [[104., -99.], [108., 999.]]], dtype=np.float32)
        y = np.array([[2., 4.], [6., 8.]])
        fitted = probe.fit_ridge(x[:2], y)
        center, scale, constant, intercept, coef = fitted
        np.testing.assert_array_equal(center, [3., 7.])
        np.testing.assert_allclose(scale, [np.sqrt(5.), 1.])
        np.testing.assert_array_equal(constant, [False, True])
        self.assertEqual(intercept, 5.)
        self.assertEqual(coef[1], 0.)
        expected = 5. + (x[2:, :, 0] - 3.) / 1.01
        np.testing.assert_allclose(probe.predict_ridge(x[2:], fitted), expected, rtol=1.e-6)

    def test_paired_means_use_each_selection_mask_and_weight_draw(self):
        value = np.array([[2., 100.], [4., 6.], [10., 20.], [30., 40.]])
        left = np.array([[True, False], [True, True], [True, True], [False, False]])
        right = np.array([[False, True], [False, False], [True, False], [True, True]])
        weights = np.array([[2, 0], [0, 2], [1, 1]])
        a = probe.ratio(value, left, weights, block=2)
        b = probe.ratio(value, right, weights, block=2)
        self.assertEqual(a[0], 42. / 5)
        self.assertEqual(b[0], 180. / 4)
        expected = np.array([4. - 100., 15. - 80. / 3, 42. / 5 - 45.])
        np.testing.assert_allclose(a[1] - b[1], expected)
        bounds = probe.difference(a, b)
        np.testing.assert_allclose([bounds['lo'], bounds['hi']], np.quantile(expected, [.025, .975]))
        with self.assertRaisesRegex(ValueError, 'denominator'):
            probe.ratio(value, left & False, weights, block=2)

    def test_four_cell_interaction_direction_and_tie_order(self):
        nll = np.zeros((10, 1, 2), dtype=np.float32)
        nll[[0, 4, 5, 6], 0] = [[10., 12.], [11., 11.], [13., 14.], [16., 12.]]
        effects = probe.effects(nll, 8)
        np.testing.assert_array_equal(effects['shared_delta'], [[1., -1.]])
        np.testing.assert_array_equal(effects['target_y'], [[3., 2.]])
        np.testing.assert_array_equal(effects['joint_delta'], [[6., 0.]])
        np.testing.assert_array_equal(effects['interaction_z'], [[2., -1.]])
        prediction = np.array([[8., 8., 8.], [8., 8., 8.]])
        np.testing.assert_array_equal(probe.top_fifth(prediction), [[True, True, False], [False, False, False]])


if __name__ == '__main__':
    unittest.main()
