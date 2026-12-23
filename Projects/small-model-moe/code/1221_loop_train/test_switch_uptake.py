"""CPU checks for checkpoint grouping, endpoint gates, and exact attribution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import evaluate_history as history
import score_contrast as contrast
import switch_uptake as switch


class SwitchUptakeTest(unittest.TestCase):
    def test_group_bit_order_switch_and_state_mismatches(self):
        tied = torch.zeros(2, 2)
        old = {'emb.weight': tied, 'head.weight': tied, 'ffn.w2': torch.zeros(1),
               'ffn.gates.0.weight': torch.zeros(1), 'ffn.usage_ema': torch.zeros(1),
               'ffn.sh_gate.0.bias': torch.zeros(1), 'lex.weight': torch.zeros(1)}
        new = {key: value + 1 for key, value in old.items()}
        new['head.weight'] = new['emb.weight']
        groups = switch.check_states(old, new, old)
        self.assertEqual(switch.BITS, dict(H=1, E=2, R=4, S=8, M=16))
        self.assertEqual(groups, dict(H=['emb.weight', 'head.weight'], E=['ffn.w2'],
                                     R=['ffn.gates.0.weight', 'ffn.usage_ema'], S=['ffn.sh_gate.0.bias'], M=['lex.weight']))
        mixed = switch.mixed_state(5, groups, old, new)
        for key in ('emb.weight', 'head.weight', 'ffn.gates.0.weight', 'ffn.usage_ema'):
            self.assertIs(mixed[key], new[key])
        for key in ('ffn.w2', 'ffn.sh_gate.0.bias', 'lex.weight'):
            self.assertIs(mixed[key], old[key])
        with self.assertRaisesRegex(ValueError, 'Unclassified'):
            switch.group_keys([*old, 'ffn.stray'])
        with self.assertRaisesRegex(ValueError, 'tied'):
            switch.check_states(old, dict(new, **{'head.weight': tied.clone()}), old)
        with self.assertRaisesRegex(ValueError, 'shape or dtype'):
            switch.check_states(old, dict(new, **{'ffn.w2': torch.zeros(2)}), old)

    def test_exact_shapley_additive_interaction_and_null(self):
        effect = np.array([[[-2., -1., -1.], [1., .5, .5]]])
        interaction = 2 * effect
        values = np.stack([10 + bool(mask & 1) * effect + bool(mask & 2) * effect
                           + (mask & 5 == 5) * interaction for mask in range(32)])
        total, groups = switch.attributions(values)
        np.testing.assert_allclose(total, 4 * effect, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(groups['H']['shapley'], 2 * effect, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(groups['E']['shapley'], effect, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(groups['R']['shapley'], effect, atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(groups['H']['alone'], effect)
        np.testing.assert_array_equal(groups['R']['alone'], np.zeros_like(effect))
        np.testing.assert_array_equal(groups['R']['removal'], interaction)
        for group in ('S', 'M'):
            for value in groups[group].values():
                np.testing.assert_array_equal(value, np.zeros_like(effect))

    def test_pair_weights_and_empty_stratum(self):
        parent = np.full((3, 2, 3), 10.)
        change = np.array([[-3., 0.], [-1., 0.], [1., 0.]])[..., None]
        values = np.stack([parent + bool(mask & 1) * change for mask in range(32)])
        panel = dict(y=np.array([41, 41, 42]), bucket=np.full(3, 2))
        report = switch.summarize(values, panel, 2)
        result = report['groups']['H']['shapley']['A_minus_B']['ce']
        self.assertAlmostEqual(result['mean'], -1.)
        self.assertEqual((result['samples'], result['answers']), (3, 2))
        self.assertEqual(report['raw_masks']['31']['B']['ce'], 10.)
        self.assertIsNone(switch.summarize(values, panel, 3)['total']['A_minus_B']['ce']['mean'])

    def test_endpoints_absolute_tolerance_and_all_parts(self):
        reference = {gap: np.ones((1, 2, 3), dtype=np.float64) for gap in contrast.GAPS}
        arrays = {f'{gap}_{part}': np.ones((1, 2), dtype=np.float32)
                  for gap in contrast.GAPS for part in contrast.PARTS}
        arrays['gap0_ce'][0, 0] += 5e-6
        self.assertGreater(switch.check_endpoint(arrays, reference, 'parent')['gap0_ce'], 0.)
        arrays['gap1_within_ce'][0, 1] += 2e-5
        with self.assertRaisesRegex(AssertionError, 'gap1_within_ce'):
            switch.check_endpoint(arrays, reference, 'base175')

    def test_mask_hash_and_ce_decomposition(self):
        counts = dict.fromkeys(contrast.GAPS, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / '0.npz'
            arrays = {f'{gap}_{part}': np.full((1, 2), 2. if part == 'ce' else 1., dtype=np.float32)
                      for gap in contrast.GAPS for part in contrast.PARTS}
            np.savez(path, **arrays)
            receipt = dict(file=path.name, sha256=history.digest(path))
            self.assertEqual(switch.load_mask(path.parent, 0, receipt, counts)['gap0'].shape, (1, 2, 3))
            arrays['gap0_ce'][0, 0] = 3.
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                switch.load_mask(path.parent, 0, receipt, counts)
            receipt['sha256'] = history.digest(path)
            with self.assertRaisesRegex(AssertionError, 'decomposition'):
                switch.load_mask(path.parent, 0, receipt, counts)


if __name__ == '__main__':
    unittest.main()
