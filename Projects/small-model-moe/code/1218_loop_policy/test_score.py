import unittest

import numpy as np

from score import previous_distances, resampled_means, top4_intersection


class ScoreTests(unittest.TestCase):
    def test_bootstrap_weights_targets_within_sampled_rows(self):
        draws = np.array([[1, 1], [2, 0], [0, 2]])
        targets = np.array([1, 3])
        sums = np.array([[4.0, -2.0], [0.0, 6.0]])
        expected = np.array([[1.0, 1.0], [4.0, -2.0], [0.0, 2.0]])
        np.testing.assert_allclose(resampled_means(draws, targets, sums), expected)

    def test_repeat_uses_latest_matching_token_in_target_document_and_row(self):
        ids = np.array([[1, 7, 7, 7, 7, 2, 7], [7, 3, 7, 7, 7, 7, 7]])
        docs = np.array([[1, 1, 1, 2, 2, 2, 2], [2, 2, 2, 3, 3, 3, 3]])
        positions = np.array([0, 1, 2, 3, 4, 6])
        expected = np.array([[-1, -1, 1, -1, 1, 2], [-1, -1, 2, -1, 1, 1]])
        np.testing.assert_array_equal(previous_distances(ids, docs, positions), expected)

    def test_top4_overlap_is_independent_of_expert_order(self):
        base = np.array([[4, 1, 5, 3], [4, 1, 5, 3]])
        other = np.array([[3, 4, 1, 5], [8, 5, 9, 4]])
        np.testing.assert_array_equal(top4_intersection(base, other), [4, 2])


if __name__ == "__main__":
    unittest.main()
