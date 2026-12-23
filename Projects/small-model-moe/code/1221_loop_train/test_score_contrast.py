"""Synthetic CPU tests for fixed-prompt scoring and paired statistics."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import evaluate_history as history
import frequency_parts as frequency
import score_contrast as contrast
from history_panel import EOT, VOCAB


class ScoreContrastTest(unittest.TestCase):
    def test_last_prediction_only_and_partial_batch(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.ffn = nn.Module()
                self.ffn.register_buffer('expert_bias', torch.zeros(1))
                self.ffn.register_buffer('usage_ema', torch.zeros(1))
                self.calls = []

            def forward(self, ids):
                self.calls.append(ids.clone())
                logits = torch.zeros((*ids.shape, 4))
                logits[:, 0, 2] = -20.
                logits[:, -1, 2] = ids[:, -1].float()
                return logits, None

        model = Toy().eval()
        inputs = np.array([[[0, 1], [0, 2]], [[1, 0], [1, 3]]])
        groups = frequency.prepare_groups(np.array([0, 1, 3, 4]), 'cpu')
        with patch.object(contrast, 'BATCH', 3):
            scored = contrast.score_prompts(model, inputs, np.array([2, 3]), groups, torch.device('cpu'))
        self.assertEqual([len(call) for call in model.calls], [3, 1])
        np.testing.assert_array_equal(torch.cat(model.calls).numpy(), inputs.reshape(4, 2))
        logits = torch.zeros(4, 4)
        logits[:, 2] = torch.tensor([1., 2., 0., 3.])
        ce = F.cross_entropy(logits, torch.tensor([2, 2, 3, 3]), reduction='none')
        np.testing.assert_allclose(scored['ce'], ce.numpy().reshape(2, 2))
        np.testing.assert_allclose(scored['group_ce'] + scored['within_ce'], scored['ce'], atol=1e-6)

    def test_prompt_excludes_target_and_checks_corpus_coordinates(self):
        rows = np.array([[EOT, *[0] * 5, 1, 2, 4, 41], [EOT, *[0] * 5, 2, 3, 4, 41],
                         [EOT, *[0] * 5, 1, 2, 5, 41], [EOT, *[0] * 5, 2, 3, 5, 41]], dtype=np.uint16)
        buckets = np.zeros(VOCAB, dtype=np.int64)
        buckets[41] = 3
        panel = dict(source_row=np.array([[0, 1]]), test_row=np.array([[2, 3]]),
                     source_pos=np.full((1, 2), 9), test_pos=np.full((1, 2), 9),
                     source_doc=np.array([[0, 10]]), test_doc=np.array([[20, 30]]),
                     key=np.array([[(1 << 32) | (2 << 16) | 41, (2 << 32) | (3 << 16) | 41]], dtype=np.uint64),
                     y=np.array([41]), bucket=np.array([3]))
        found = contrast.checked_prompts(panel, rows, buckets, 1, test_prefix=8)
        np.testing.assert_array_equal(found[0], rows[2:, 1:9])
        rows[2, 8] = 4
        with self.assertRaisesRegex(ValueError, 'prompt|intervening'):
            contrast.checked_prompts(panel, rows, buckets, 1, test_prefix=8)

    def test_paired_signs_pair_weighting_and_empty_stratum(self):
        panel = dict(y=np.array([41, 41, 42]), bucket=np.array([2, 2, 2]))
        panels = dict.fromkeys(contrast.GAPS, panel)
        parent = np.full((3, 2, 3), 10.)
        change = np.array([[-4., -1.], [-2., -1.], [0., -1.]])[..., None]
        scores = {label: dict.fromkeys(contrast.GAPS, values) for label, values in
                  (('parent', parent), ('arm', parent + change), ('ref', parent + change / 2))}
        report = contrast.summarize(panels, scores, [('arm', 'ref')])['gap0']
        all_pairs = report['bucket_ge_2']
        self.assertEqual(all_pairs['parent']['B']['ce'], 10.)
        arm = all_pairs['arms']['arm']
        self.assertEqual(arm['raw']['A']['ce'], 8.)
        self.assertEqual(arm['change_vs_parent']['B']['ce'], -1.)
        paired = arm['paired_change']['ce']
        self.assertEqual((paired['mean'], paired['samples'], paired['answers']), (-1., 3, 2))
        self.assertEqual(all_pairs['contrasts'][0]['paired_change_difference']['ce']['mean'], -.5)
        empty = report['bucket_ge_3']['arms']['arm']
        self.assertIsNone(empty['raw']['A']['ce'])
        self.assertEqual(empty['paired_change']['ce'], dict(mean=None, lo=None, hi=None, samples=0, answers=0))

    def test_score_file_checks_hash_and_decomposition(self):
        panels = {gap: {'y': np.array([41])} for gap in contrast.GAPS}
        hashes = {gap: str(i) * 64 for i, gap in enumerate(contrast.GAPS)}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'alias.npz'
            arrays = {f'{gap}_{part}': np.full((1, 2), 2. if part == 'ce' else 1., dtype=np.float32)
                      for gap in contrast.GAPS for part in contrast.PARTS}
            np.savez(path, **arrays)
            meta = dict(name='alias', mode='native', step=history.FINAL_STEP, panel_sha256=hashes,
                        pairs=dict.fromkeys(contrast.GAPS, 1), targets=4, prefix=contrast.TEST_PREFIX,
                        autocast='bfloat16', npz_sha256=history.digest(path), checkpoint_sha256='a' * 64,
                        parent_sha256='b' * 64, train_sha256='c' * 64, bucket_sha256='d' * 64,
                        frequency_rule=frequency.rule_metadata('d' * 64))
            receipt = path.with_suffix('.json')
            history.save_json(receipt, meta)
            loaded, values = contrast.load_scores(path, 'alias', panels, hashes)
            self.assertEqual(loaded['mode'], 'native')
            self.assertEqual(values['gap1'].shape, (1, 2, 3))
            arrays['gap1_group_ce'][0, 0] = .5
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                contrast.load_scores(path, 'alias', panels, hashes)
            receipt.unlink()
            history.save_json(receipt, dict(meta, npz_sha256=history.digest(path)))
            with self.assertRaisesRegex(AssertionError, 'decomposition'):
                contrast.load_scores(path, 'alias', panels, hashes)


if __name__ == '__main__':
    unittest.main()
