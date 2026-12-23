"""Synthetic CPU checks for E193 acceptance reporting."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import need_check as check
import panels


class NeedCheckTest(unittest.TestCase):
    def test_scale_groups_exclude_last_position(self):
        tokens = np.array([[0, 1, 1], [0, 2, 3]])
        masks = panels.masks(tokens, np.array([0, 3, 0, 1]))
        scale = np.array([[.75, 1.25, 1.], [1., 1., 1.]])
        stats = check.summarize_scale(scale, masks)
        groups = stats['groups']
        self.assertEqual(groups['all'], dict(count=4, mean=1., sd=np.sqrt(.03125), fraction_gt_one=.25))
        self.assertEqual(groups['rare_first'], dict(count=1, mean=.75, sd=0., fraction_gt_one=0.))
        self.assertEqual(groups['rare_repeat'], dict(count=1, mean=1.25, sd=0., fraction_gt_one=1.))
        self.assertEqual(groups['common']['count'], 1)
        invalid = scale.copy()
        invalid[0, -1] = 1.125
        with self.assertRaisesRegex(ValueError, 'Final positions'):
            check.summarize_scale(invalid, masks)

    def test_scale_controls_roll_only_rows(self):
        base = np.array([[.75, 1., 1.], [1.25, 1., 1.]])
        scales = dict(need_prev=base, need_flip=2 - base, need_shift=base[::-1], need_gate=base, need_expert=base)
        self.assertEqual(check.verify_controls(scales), dict(need_flip=0., need_shift=0., need_gate=0., need_expert=0.))
        scales['need_shift'] = np.roll(base, 1, axis=1)
        with self.assertRaisesRegex(AssertionError, 'need_shift'):
            check.verify_controls(scales)

    def test_partition_and_gradient_norms(self):
        baseline = {name: torch.tensor([1., 0.]) for name in
                    (*check.SPARSE, check.GATE, 'ffn.gates.8.weight', 'ffn.sh_w2.weight', 'emb.weight')}
        actual = dict(baseline, **{check.GATE: torch.tensor([1., 2.]), 'emb.weight': torch.tensor([1., 1.])})
        result = check.gradient_summary(actual, baseline, 'need_gate')
        self.assertEqual(result['sparse']['tensors_with_grad'], 3)
        self.assertEqual(result['sparse']['absolute_change_norm'], 0.)
        self.assertEqual(result['gate9']['relative_change_norm'], 2.)
        self.assertTrue(result['gate9']['intended'])
        self.assertFalse(result['other']['intended'])
        self.assertAlmostEqual(result['other']['relative_change_norm'], 1 / np.sqrt(3))
        with self.assertRaisesRegex(ValueError, 'no change'):
            check.gradient_summary(actual, baseline, 'need_expert')

    def test_existing_output_is_rejected_before_input_access(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            path.write_text('original', encoding='utf-8')
            with patch.object(check.bc, 'digest', side_effect=AssertionError('unexpected input access')):
                with self.assertRaises(FileExistsError):
                    check.main(['--parent', 'absent.pt', '--data', 'absent', '--output', str(path)])
            self.assertEqual(path.read_text(encoding='utf-8'), 'original')


if __name__ == '__main__':
    unittest.main()
