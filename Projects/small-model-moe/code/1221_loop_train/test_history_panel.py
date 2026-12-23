"""Small exact-reference tests for the V7 exposure panel."""

import unittest

import numpy as np

import history_panel as panel


def key(triple):
    a, b, y = map(int, triple)
    return a * 65536 ** 2 + b * 65536 + y


class HistoryPanelTest(unittest.TestCase):
    def setUp(self):
        self.buckets = np.zeros(panel.VOCAB, dtype=np.int64)
        self.buckets[[41, 42, 43]] = [2, 3, 4]

    def test_candidates_match_slow_row_document_reference(self):
        e = panel.EOT
        val = np.array([
            [41, 1, 2, 3, 4, 5, 6, 7, 41, 8, 42, e, 1, 2, 3, 4, 5, 6, 7, 8, 41, 43],
            [0, 1, 2, 3, 4, 5, 6, 7, 41, 8, 42, e, 0, 1, 2, e, 4, 5, 6, 7, 8, 43],
            [0, 1, 2, 3, 4, 5, 6, 7, 41, 8, 42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 43],
        ], dtype=np.uint16)
        picks, seen = [], set()
        raw = 0
        for r, row in enumerate(val):
            doc = []
            for p, y in enumerate(row.tolist()):
                if y == e:
                    doc.clear()
                    continue
                if len(doc) >= 8 and y not in doc and self.buckets[y] >= 2:
                    raw += 1
                    packed = key([*doc[-2:], y])
                    if packed not in seen:
                        picks.append((r, p, packed))
                        seen.add(packed)
                doc.append(y)
        rows, positions, keys, count = panel.validation_candidates(val, self.buckets)
        self.assertEqual(list(zip(rows.tolist(), positions.tolist(), keys.tolist())), picks)
        self.assertEqual(count, raw)
        self.assertIn(val.shape[1] - 1, positions)
        self.assertNotIn((0, 8), set(zip(rows, positions)))
        self.assertNotIn((1, 21), set(zip(rows, positions)))

    def test_physical_scan_counts_per_stage_and_saves_first_three_hits(self):
        e = panel.EOT
        train = np.array([[41, 42, 41, e, 1, 2, 41, 1, 2, 41],
                          [10, 41, 41, 1, e, 41, 1, 2, 41, 42],
                          [1, 2, 41, 41, 42, 41, 1, 2, 41, 41],
                          [1, 2, 41, 1, 2, 41, 1, 2, 41, 43]], dtype=np.uint16)
        stages = panel.row_stages(np.array([2, 0, 1, 3]), 4, 1, 2, 3)
        np.testing.assert_array_equal(stages, [1, 2, 0, -1])
        triples = ((1, 2, 41), (41, 42, 41), (2, 41, 42), (1, e, 41), (50000, 2, 41))
        keys = np.array([key(triple) for triple in triples], dtype=np.uint64)
        table, index = panel.index_keys(keys, 16)
        actual, hit_rows, hit_positions = panel.scan(train, stages, self.buckets, table, index, len(keys))
        expected = np.zeros_like(actual)
        locations = [[] for _ in keys]
        for r, row in enumerate(train):
            if stages[r] < 0:
                continue
            for p in range(2, len(row)):
                triple = tuple(row[p - 2:p + 1])
                if e not in triple and self.buckets[triple[-1]] >= 2 and triple in triples:
                    i = triples.index(triple)
                    expected[i, stages[r]] += 1
                    locations[i].append((r, p))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[0], [2, 2, 1])
        for i, hits in enumerate(locations):
            saved = [(int(r), int(p)) for r, p in zip(hit_rows[i], hit_positions[i]) if r >= 0]
            self.assertEqual(saved, hits[:3])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            panel.row_stages(np.array([2, 0, 0, 3]), 4, 1, 2, 3)

    def test_prompt_exclusions_groups_and_same_answer_pairs(self):
        val = np.array([[0, 0, 0, 0, 0, 0, 1, 2, 41],
                        [0, 0, 0, 0, 0, 0, 3, 4, 41],
                        [0, 0, 0, 0, 0, 0, 5, 6, 41],
                        [0, 0, 0, 0, 0, 0, 7, 8, 42],
                        [0, 0, 0, 0, 0, 0, 9, 10, 43],
                        [0, 0, 0, 0, 0, 0, 11, 12, 42]], dtype=np.uint16)
        train = np.array([[9, 0, 0, 0, 0, 0, 1, 2, 41],
                          [9, 0, 0, 0, 0, 0, 3, 4, 41], val[3],
                          [9, 10, 43, 0, 0, 0, 0, 0, 0],
                          [9, 0, 0, 0, 0, 0, 11, 12, 42]], dtype=np.uint16)
        result, audit = panel.build_panel(train, val, self.buckets, np.array([0, 1, 2, 0, 2]), 1024)
        np.testing.assert_array_equal(result['val_row'], [1024, 1025, 1026, 1029])
        np.testing.assert_array_equal(result['group'], ['old', 'new', 'unseen', 'new'])
        np.testing.assert_array_equal(result['parent'], [1, 0, 0, 0])
        np.testing.assert_array_equal(result['early'], [0, 1, 0, 0])
        np.testing.assert_array_equal(result['late'], [0, 0, 0, 1])
        np.testing.assert_array_equal(result['early_only'], [False, True, False, False])
        np.testing.assert_array_equal(result['control'], [2, 2, -1, -1])
        self.assertEqual(audit['exact_prompt_duplicates'], 1)
        self.assertEqual(audit['insufficient_prompt_evidence'], 1)
        self.assertEqual(audit['matched_records'], 2)
        self.assertEqual(audit['unique_controls'], 1)

    def test_control_priority_and_same_row_exclusion(self):
        rows = np.array([10, 10, 20, 30, 9, 8, 8])
        pos = np.array([255, 255, 256, 240, 240, 240, 240])
        answers = np.array([41, 41, 41, 41, 41, 41, 42])
        group = np.array(['new', 'unseen', 'unseen', 'unseen', 'unseen', 'unseen', 'unseen'])
        found = panel.controls_for(rows, pos, answers, group)
        np.testing.assert_array_equal(found, [5, -1, -1, -1, -1, -1, -1])


if __name__ == '__main__':
    unittest.main()
