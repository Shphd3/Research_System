"""Check layout exports and scoring imports independently of the builders."""

import importlib
import sys
import unittest
from unittest.mock import patch

import cue_layout
import score_contrast


EXPECTED = dict(SEQ=1024, VOCAB=50304, EOT=50256, TRAIN_ROWS=9850418, PROMPT=8, TEST_PREFIX=128)


class CueLayoutTest(unittest.TestCase):
    def test_exact_values_and_shared_exports(self):
        import contrast_panel
        import history_panel

        for module in (cue_layout, history_panel, contrast_panel, score_contrast):
            expected = EXPECTED.copy()
            if module is history_panel:
                del expected['TEST_PREFIX']
            with self.subTest(module=module.__name__):
                self.assertEqual({name: getattr(module, name) for name in expected}, expected)

    def test_fresh_scoring_import_with_builders_and_numba_blocked(self):
        # None blocks import even if an earlier test populated the module cache.
        blocked = dict.fromkeys(('history_panel', 'contrast_panel', 'numba'))
        with patch.dict(sys.modules, blocked):
            del sys.modules['score_contrast']
            scorer = importlib.import_module('score_contrast')
            self.assertIsNot(scorer, score_contrast)
            self.assertEqual({name: getattr(scorer, name) for name in EXPECTED}, EXPECTED)
            for name in blocked:
                self.assertIsNone(sys.modules[name])


if __name__ == '__main__':
    unittest.main()
