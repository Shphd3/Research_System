"""Synthetic checks for the exact exposure and document matching rules."""

import unittest

import numpy as np

from contrast_panel import build_panel, greedy_pairs, split_stages
from history_panel import EOT, VOCAB


def example(a, b, *, fill=5, word=None, separator=EOT):
    suffix = [a, b, 41] if word is None else [a, b, word, 41]
    return [separator] + [fill] * (11 - len(suffix)) + suffix


class ContrastPanelTest(unittest.TestCase):
    def setUp(self):
        self.buckets = np.zeros(VOCAB, dtype=np.int64)
        self.buckets[41] = 3

    def panel(self, rows, stages, gap=0, cap=8192):
        return build_panel(np.array(rows, dtype=np.uint16), self.buckets, np.array(stages, dtype=np.int8),
                           gap, test_prefix=8, cap=cap)

    def test_recount_includes_short_parent_and_repeated_exposures(self):
        rows = [[10, 11, 41] + [0] * 9,
                example(10, 11), example(20, 21), example(30, 31),
                [20, 21, 41, 20, 21, 41] + [0] * 6,
                [41] + [0] * 8 + [70, 71, 41], example(40, 42),
                example(30, 31, fill=6), example(40, 42, fill=6)]
        result, audit = self.panel(rows, [0, 1, 1, 1, 2, 1, 2, 3, 3])
        self.assertEqual(audit['unique_seeded'], 4)
        self.assertEqual(audit['count_eligible'], 2)
        np.testing.assert_array_equal(result['source_row'], [[3, 6]])
        np.testing.assert_array_equal(result['test_row'], [[7, 8]])
        self.assertEqual(result['key'].dtype, np.uint64)
        self.assertEqual(audit['unique_answers_bucket_ge3'], 1)

    def test_gap_filters_same_doc_same_word_and_eot_in_key_span(self):
        eot_crossing_parent = [10, 11, EOT, 41] + [0] * 8
        rows = [eot_crossing_parent, example(10, 11, word=7),
                example(10, 11, word=8, fill=6, separator=0),
                example(10, 11, word=7, fill=6),
                example(20, 21, word=7), example(20, 21, word=7),
                example(10, 11, word=8, fill=6), example(20, 21, word=8, fill=6)]
        result, audit = self.panel(rows, [0, 1, 3, 3, 2, 3, 3, 3], gap=1)
        self.assertEqual(audit['count_eligible'], 2)
        self.assertEqual(audit['test_hits'], dict(A=1, B=1))
        np.testing.assert_array_equal(result['test_row'], [[6, 7]])
        np.testing.assert_array_equal(result['source_doc'], [[12, 48]])
        np.testing.assert_array_equal(result['test_doc'], [[72, 84]])

    def test_first_legal_hit_uses_file_order_and_rejects_identical_prompt(self):
        rows = [example(10, 11), example(20, 21), example(10, 11),
                example(10, 11, fill=7), example(10, 11, fill=8), example(20, 21, fill=8)]
        stages = split_stages(np.array([0, 1, 5, 4, 3, 2]), len(rows), (0, 1, 2, 2))
        result, _ = self.panel(rows, stages)
        np.testing.assert_array_equal(result['test_row'], [[3, 5]])
        empty, _ = self.panel(rows, stages, cap=0)
        self.assertEqual(empty['key'].shape, (0, 2))
        self.assertEqual(empty['y'].shape, (0,))

    def test_greedy_skips_conflicting_document_without_consuming_hit(self):
        a, b = np.array([0, 1, 2]), np.array([3, 4, 5])
        answers = np.array([41, 41, 42, 41, 41, 42])
        source = np.array([10, 12, 14, 16, 18, 20])
        test = np.array([11, 13, 15, 10, 19, 21])
        args = a, b, answers, source, test, VOCAB
        np.testing.assert_array_equal(greedy_pairs(*args, 3), [[0, 4], [1, 3], [2, 5]])
        np.testing.assert_array_equal(greedy_pairs(*args, 1), [[0, 4]])


if __name__ == '__main__':
    unittest.main()
