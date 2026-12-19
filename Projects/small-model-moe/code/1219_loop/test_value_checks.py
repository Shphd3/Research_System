"""Synthetic checks for cross-half direction and round-4 paired windows."""

import unittest

import numpy as np

from value_checks import boundary_rows, stability_rows
from value_stats import DOCS, HEADS, QUERIES, ROUNDS, SEEDS


class ValueChecksTests(unittest.TestCase):
    def test_stability_and_cross_half_predictors_use_centered_individual_heads(self):
        pattern = np.arange(ROUNDS)[:, None] * np.arange(HEADS)
        x = np.broadcast_to(pattern, (len(SEEDS), DOCS, ROUNDS, HEADS)).astype(np.float64)
        x[:, DOCS // 2:] *= -1
        x += 100 * np.arange(ROUNDS)[None, None, :, None]
        geometry = {"X": x, "Xt": -x}
        diagnostics = {f"{metric}_{arm}": scale * x for metric in ("read_mse", "v_mse")
                       for arm, scale in (("A", 3), ("B", 2), ("C", 4))}
        joint = np.concatenate((x, np.zeros_like(x[..., :1])), axis=-1)
        outcomes = {"G": joint, "L": joint, "A_kl": joint, "B_kl": 0 * joint, "C_kl": -joint}
        rows = list(stability_rows(geometry, diagnostics, outcomes))
        for row in rows:
            if row["kind"] == "stability":
                self.assertAlmostEqual(row["pearson"], -1)
            elif row["predictor"] == "read_mse_advantage":
                self.assertAlmostEqual(row["pearson"], -1 if row["outcome"] == "KA" else 1)
            self.assertEqual(row["n_points"], HEADS * (ROUNDS if row["mode"] == "within" else 1)
                             * (len(SEEDS) if row["seed"] == "pooled" else 1))
        self.assertEqual({row["direction"] for row in rows if row["kind"] == "cross_half"},
                         {"first_to_second", "second_to_first"})

    def test_boundary_uses_actual_joint_head_and_pairs_later_minus_first(self):
        shape = (len(SEEDS), 2, ROUNDS, HEADS + 1, 3, 2, QUERIES)
        nll, kl = np.zeros(shape), np.zeros(shape)
        nll[:, :, 2, HEADS, 0] = 900
        nll[:, :, 3, 0, 0] = 800
        nll[:, :, 3, HEADS, 0, 0, 0] = [2, 4]
        nll[:, :, 3, HEADS, 0, 0, 1:] = np.array([6, 10])[:, None]
        nll[:, :, 3, HEADS, 0, 1, :] = 8
        kl[:, :, 3, HEADS, 0, :, 1:] = 2
        counts = np.array([[2, 0], [1, 1], [0, 2]])
        rows = list(boundary_rows({"nll": nll, "kl": kl}, counts))
        keyed = {(row["task"], row["window"], row["metric"], row["seed"]): row for row in rows}
        self.assertEqual(keyed["continuation", "first", "G", "pooled"]["mean"], 3)
        self.assertEqual(keyed["all", "later_minus_first", "G_minus_KA", "pooled"]["mean"], 0.5)
        row = keyed["continuation", "later_minus_first", "G", "pooled"]
        self.assertEqual(row["mean"], 5)
        np.testing.assert_allclose([row["ci95_low"], row["ci95_high"]], [4.05, 5.95])
        self.assertEqual((row["n_docs"], row["first_targets_per_doc"], row["later_targets_per_doc"]), (2, 1, 15))
        self.assertIsNone(keyed["continuation", "later_minus_first", "G", SEEDS[0]]["ci95_low"])


if __name__ == "__main__":
    unittest.main()
