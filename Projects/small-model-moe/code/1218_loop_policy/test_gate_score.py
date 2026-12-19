import unittest

import numpy as np

from gate_score import pair_totals, target_groups
from score import resampled_means


class GateScoreTests(unittest.TestCase):
    def test_adjacent_rows_share_draw_counts_and_denominator(self):
        mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0],
                         [0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=bool)
        delta = np.array([[2., 99., 99.], [3., 7., 99.], [99., 99., 99.],
                          [99., 99., 99.], [99., 99., 99.], [-4., 99., 99.]])
        targets, sums = pair_totals(mask, (delta, -delta))
        np.testing.assert_array_equal(targets, [3, 1])
        np.testing.assert_array_equal(sums, [[12, -12], [-4, 4]])
        counts = np.array([[1, 1], [2, 0], [0, 2]])
        np.testing.assert_allclose(resampled_means(counts, targets, sums),
                                   [[2, -2], [4, -4], [-4, 4]])

    def test_calibration_masks_use_query_while_frequency_and_repeat_use_target(self):
        ids = np.array([[1, 2, 2, 3, 2, 2]])
        documents = np.array([[1, 1, 1, 2, 2, 2]])
        buckets = np.array([1, 0, 4, 0])
        counts = np.array([0, 32, 0, 31])
        groups = target_groups(ids, documents, buckets, counts)
        expected = {
            "all": [1, 1, 1, 1, 1],
            "common": [0, 0, 1, 0, 0],
            "rare": [1, 1, 0, 1, 1],
            "rare_first": [1, 0, 0, 1, 0],
            "rare_repeat": [0, 1, 0, 0, 1],
            "rare_distant": [0, 0, 0, 0, 0],
            "cal32": [1, 0, 0, 0, 0],
            "seen": [1, 0, 0, 1, 0],
            "unseen": [0, 1, 1, 0, 1],
        }
        for group, values in expected.items():
            np.testing.assert_array_equal(groups[group], [values], err_msg=group)


if __name__ == "__main__":
    unittest.main()
