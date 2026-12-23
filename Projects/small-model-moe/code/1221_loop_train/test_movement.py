"""Synthetic CPU checks for routing-weight and displacement accounting."""

import json
import unittest

import numpy as np

import movement as m


class MovementTest(unittest.TestCase):
    def test_per_position_coefficients_and_row_roll(self):
        idx = np.array([[[0, 1, 2], [0, 1, 2]], [[0, 1, 2], [2, 3, 4]]])
        score = np.array([[[.5, .25, .25], [.25, .25, .5]],
                          [[.25, .5, .25], [.5, .25, .25]]], dtype=np.float32)
        counts, mass = m.batch_coefficients(idx, score, 5)
        np.testing.assert_array_equal(counts, [3, 3, 4, 1, 1])
        affinity = np.array([.8125, .875, .8125, .625]).reshape(2, 2)
        scale = 1. + .75 * (affinity.mean() - affinity)
        expected = np.zeros((5, 3))
        for r in range(2):
            for p in range(2):
                for j, expert in enumerate(idx[r, p]):
                    w = score[r, p, j]
                    expected[expert] += w * np.array([1., scale[r, p], scale[1 - r, p]])
        np.testing.assert_allclose(mass, expected, atol=1.e-7, rtol=0.)

    def test_fit_groups_are_fixed_when_check_direction_reverses(self):
        counts = np.full((2, 13), 128)
        counts[0, 12] = 127
        fit = np.array([.9, .9, .9, .95, .96, .98, 1., 1., 1.02, 1.1, 1.1, 1.1, 10.])
        mass = np.stack((np.ones(13), fit, np.ones(13)), axis=1)
        groups = m.select_groups(counts[0], mass)
        np.testing.assert_array_equal(groups['low'], [0, 1, 2])
        np.testing.assert_array_equal(groups['high'], [9, 10, 11])
        aligned = m.coefficient_report(counts, np.stack((mass, mass)), groups)
        self.assertTrue(aligned['separation_pass'])
        swapped = mass.copy()
        swapped[:, 1] = 2. - fit
        opposite = m.coefficient_report(counts, np.stack((mass, swapped)), groups)
        self.assertFalse(opposite['separation_pass'])
        self.assertLess(opposite['summaries']['check']['high_minus_low']['tilt_mean'], 0.)
        swapped[0, :3] = 0.
        missing = m.coefficient_report(counts, np.stack((mass, swapped)), groups)
        self.assertIsNone(missing['summaries']['check']['low']['tilt_mean'])
        self.assertFalse(missing['separation_pass'])

    def test_decay_subtraction_joint_moments_and_undefined_ratios(self):
        decay = m.decay_product([.5, .25], .1)
        self.assertAlmostEqual(decay, .95 * .975)
        parent = np.array([[2., 3., 4.], [0., 0., 0.]])
        deltas = [np.array([[1., 0., 0.], [0., 0., 0.]]),
                  np.array([[0., 2., 0.], [1., 0., 0.]]),
                  np.array([[0., 1., 0.], [0., 0., 0.]])]
        end = [decay * parent + delta for delta in deltas]
        parts = [m.displacement_moments(parent[:, sl], [value[:, sl] for value in end], decay, chunk=1)
                 for sl in (slice(0, 1), slice(1, 3))]
        joint = sum(parts)
        np.testing.assert_allclose(joint, m.displacement_moments(parent, end, decay, chunk=2))
        first = m.movement_metrics(joint[0])
        self.assertEqual(first['tilt_l2'], 2.)
        self.assertEqual(first['tilt_vs_shift_norm_ratio'], 2.)
        self.assertEqual(first['tilt_vs_shift_cosine'], 1.)
        self.assertEqual(first['tilt_vs_native_cosine'], 0.)
        self.assertAlmostEqual(first['tilt_vs_native_relative_vector_difference'], np.sqrt(5.))
        summary = m.summarize_movement(joint, {'high': [0], 'low': [1], 'eligible': [0, 1]})
        zero = summary['per_expert'][1]
        self.assertIsNone(zero['tilt_vs_native_norm_ratio'])
        self.assertIsNone(zero['tilt_vs_native_cosine'])
        self.assertIsNone(zero['tilt_vs_native_relative_vector_difference'])
        self.assertIsNone(summary['high_vs_low_norm_ratios']['tilt_vs_native_norm_ratio']['high_over_low'])
        self.assertEqual(summary['groups']['eligible']['equal_expert_medians']['tilt_vs_native_norm_ratio']['defined'], 1)
        json.dumps(summary, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
