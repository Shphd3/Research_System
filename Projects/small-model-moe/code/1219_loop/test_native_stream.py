"""CPU checks for the native stream panel and author checkpoint coordinates."""

import unittest

import numpy as np

from hrj_train import HEADS, SEQ, STEPS, WIDTH
from native_stream import N_ROWS, checkpoint_seed, stream_panel
from replay import LOOPS, P, SPAN, T


class NativeStreamTests(unittest.TestCase):
    def test_row_prefix_uses_native_query_and_preserves_task_axis(self):
        stream = np.arange(N_ROWS * SEQ + 1, dtype=np.int64)
        stream[-1] = -1
        panel = stream_panel(stream)
        self.assertEqual(panel["tokens"].shape, (N_ROWS, 1, SPAN))
        self.assertEqual(panel["target_ids"].shape, (N_ROWS, 1, T))
        np.testing.assert_array_equal(panel["source_row"], np.arange(N_ROWS))
        np.testing.assert_array_equal(panel["query_positions"], np.arange(256, 272))
        for row in (0, 1, 257, N_ROWS - 1):
            base = row * SEQ
            np.testing.assert_array_equal(panel["tokens"][row, 0], np.arange(base, base + 273))
            self.assertEqual(panel["tokens"][row, 0, P], base + 256)
            np.testing.assert_array_equal(panel["target_ids"][row, 0], np.arange(base + 257, base + 273))

    def test_checkpoint_requires_final_author_loop_coordinates(self):
        config = dict(kind="loop", passes=LOOPS, width=WIDTH, heads=HEADS, seq=SEQ, steps=STEPS, seed=1213)
        self.assertEqual(checkpoint_seed(dict(config=config, step=STEPS)), 1213)
        for changes, step in (({}, STEPS - 1), ({"kind": "stack"}, STEPS),
                              ({"passes": 5}, STEPS), ({"width": 192}, STEPS)):
            with self.subTest(changes=changes, step=step), self.assertRaisesRegex(ValueError, "3000-step"):
                checkpoint_seed(dict(config={**config, **changes}, step=step))


if __name__ == "__main__":
    unittest.main()
