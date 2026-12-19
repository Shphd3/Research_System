"""Synthetic checks for normalization, document intervals, and split correlations."""

import unittest

import numpy as np

from value_stats import DOCS, HEADS, ROUNDS, SEEDS, add_head_mean, correlation_rows, document_metrics, pointwise, simultaneous


class ValueStatsTests(unittest.TestCase):
    def test_document_normalization_and_joint_outcome_use_different_axes(self):
        energy = np.zeros((1, 1, 1, 2, 2, 6))
        energy[..., 0, 0] = [2, 8]
        energy[..., 0, 2] = [1, 2]
        energy[..., 1, 2] = [0.5, 1]
        losses = np.zeros((1, 1, 1, 3, 3, 2, 16))
        losses[..., 0, :, :] = np.array([1, 2, 9]).reshape(3, 1, 1)
        data = dict(energy=energy, nll=losses, kl=np.zeros_like(losses), full=np.zeros((1, 1, 2, 16)),
                    v_mse=np.zeros((1, 1, 1, 2, 3)), read_mse=np.zeros((1, 1, 1, 2, 3)))
        geometry, _, outcomes = document_metrics(data)
        np.testing.assert_array_equal(add_head_mean(geometry["X"]).ravel(), [0.5, 0.25, 0.375])
        np.testing.assert_array_equal(add_head_mean(geometry["Xt"]).ravel(), [0.25, 0.125, 0.1875])
        np.testing.assert_array_equal(outcomes["G"].ravel(), [1, 2, 9])

    def test_max_statistic_uses_shared_draws_and_keeps_constants_exact(self):
        values = np.array([[1., 4., 7.], [3., 2., 7.]])
        counts = np.array([[2, 0], [1, 1], [0, 2]])
        np.testing.assert_allclose(pointwise(values, counts), [[1.05, 2.05, 7], [2.95, 3.95, 7]])
        np.testing.assert_allclose(simultaneous(values, counts), [[1, 2, 7], [3, 4, 7]])

    def test_split_correlations_use_target_specific_advantages_and_center_heads(self):
        heads = np.arange(HEADS, dtype=np.float64)
        rounds = np.arange(ROUNDS, dtype=np.float64)
        pattern = rounds[:, None] * heads
        values = np.broadcast_to(pattern, (len(SEEDS), DOCS, ROUNDS, HEADS)).copy()
        values[:, DOCS // 2:] *= -1
        values += 100 * rounds[None, None, :, None]
        geometry = {"X": values, "Xt": -values}
        diagnostics = {f"{metric}_{arm}": scale * values for metric in ("read_mse", "v_mse")
                       for arm, scale in (("A", 3), ("B", 2), ("C", 1))}
        effects = np.concatenate((values, np.zeros_like(values[..., :1])), axis=-1)
        rows = list(correlation_rows(geometry, diagnostics, {"G": effects, "L": effects}))
        for row in rows:
            if row["predictor"] == "read_mse_advantage":
                self.assertAlmostEqual(row["pearson"], -1 if row["outcome"] == "G" else 1)
            multiplier = len(SEEDS) if row["seed"] == "pooled" else 1
            self.assertEqual(row["n_points"], multiplier * HEADS * (ROUNDS if row["mode"] == "within" else 1))


if __name__ == "__main__":
    unittest.main()
