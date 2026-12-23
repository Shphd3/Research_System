"""CPU tests for frequency components, paired counts and the collection API."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import evaluate_history as history
import frequency_parts as parts


class FrequencyPartsTest(unittest.TestCase):
    def test_extreme_scores_and_three_frequency_groups(self):
        buckets = np.array([0, 0, 1, 2, 3, 4])
        groups = parts.prepare_groups(buckets, 'cpu')
        logits = torch.tensor([[1.e4, 9999., -1.e4, -9999., 0., -1.],
                               [1.e4, 9999., -1.e4, -9998., 0., -1.],
                               [-1.e4, -9999., 0., 1., 1.e4, 9997.]])
        target = torch.tensor([0, 2, 4])
        g, w = parts.decompose(logits, target, groups)
        parts.check_torch_sum(F.cross_entropy(logits, target, reduction='none'), g, w)
        reference = [F.cross_entropy(logits[i, 2 * i:2 * i + 2].double().unsqueeze(0), torch.tensor([0]))
                     for i in range(3)]
        torch.testing.assert_close(w.double(), torch.stack(reference), atol=1.e-7, rtol=1.e-6)
        self.assertGreater(g[1].item(), 19000.)

    def test_group_shift_and_within_group_improvement(self):
        groups = parts.prepare_groups(np.array([0, 0, 1, 2, 3, 4]), 'cpu')
        target = torch.tensor([4])
        logits = torch.zeros(1, 6)
        original_g, original_w = parts.decompose(logits, target, groups)
        shifted = logits.clone()
        shifted[:, 4:] += 3.
        g, w = parts.decompose(shifted, target, groups)
        torch.testing.assert_close(w, original_w, atol=0., rtol=0.)
        self.assertLess(g.item(), original_g.item())
        better = logits.clone()
        better[:, 4:] = torch.tensor([.75, .25]).log() + np.log(2.)
        g, w = parts.decompose(better, target, groups)
        torch.testing.assert_close(g, original_g)
        self.assertLess(w.item(), original_w.item())

    def test_unequal_denominators_and_shared_draws(self):
        mask = np.array([[True, False], [True, True], [False, True], [False, False]])
        baseline = np.array([[1., 9.], [2., 3.], [7., 8.], [9., 9.]])
        native = dict(ce=baseline, group_ce=.5 * baseline, within_ce=.5 * baseline)
        tilt = dict(ce=baseline + 2., group_ce=.5 * baseline + 2., within_ce=.5 * baseline)
        means, comparisons = parts.paired_summaries(dict(native=native, tilt=tilt, shift=native),
                                                      dict(rare_first=mask), draws=50, block_rows=2, seed=19)
        self.assertEqual(means['native']['rare_first']['ce'], dict(count=4, mean=3.5))
        pair = next(row for row in comparisons if row['lhs'] == 'tilt' and row['rhs'] == 'shift')
        for key, value in (('ce', 2.), ('group_ce', 2.), ('within_ce', 0.)):
            self.assertEqual(pair['groups']['rare_first'][key], dict(delta=value, lo=value, hi=value))

    def test_named_reference_preserves_matched_contrast_values_and_order(self):
        mask = np.array([[True, False], [True, True], [False, True], [False, False]])
        values = np.arange(8, dtype=np.float64).reshape(4, 2)

        def arm(offset):
            return dict(ce=values + offset, group_ce=.5 * values + offset, within_ce=.5 * values)

        masks = dict(rare_first=mask)
        bootstrap = dict(draws=50, block_rows=2, seed=19)
        legacy = dict(tilt=arm(2), native=arm(0), shift=arm(1))
        renamed = dict(tilt=legacy['tilt'], defer_compact=legacy['native'], shift=legacy['shift'])
        means, contrasts = parts.paired_summaries(legacy, masks, **bootstrap)
        other_means, other_contrasts = parts.paired_summaries(renamed, masks, reference='defer_compact', **bootstrap)
        self.assertEqual(other_means, {('defer_compact' if name == 'native' else name): value
                                       for name, value in means.items()})
        self.assertEqual([(row['lhs'], row['rhs']) for row in other_contrasts],
                         [('tilt', 'defer_compact'), ('shift', 'defer_compact'), ('tilt', 'shift')])
        for original, actual in zip(contrasts, other_contrasts, strict=True):
            self.assertEqual(original['groups'], actual['groups'])
        with self.assertRaisesRegex(ValueError, 'bank_compact'):
            parts.paired_summaries(renamed, masks, reference='bank_compact', **bootstrap)
        with self.assertRaisesRegex(ValueError, 'bank_compact'):
            parts.report(None, None, list(renamed), reference='bank_compact')

    def test_default_collect_interface_and_single_forward(self):
        rows = np.array([[0, 1, 3], [2, 4, 5]], dtype=np.uint16)
        values = torch.arange(36, dtype=torch.float32).reshape(2, 3, 6) / 7.
        calls = []

        def forward(ids):
            calls.append(ids.clone())
            trace = torch.zeros((2, 3, 1, 3), dtype=torch.int64)
            return (values, None), trace

        ffn = SimpleNamespace(expert_bias=torch.zeros(6), usage_ema=torch.ones(6))
        model = SimpleNamespace(ffn=ffn, modules=lambda: [SimpleNamespace(training=False)])
        to = torch.Tensor.to

        def cpu_to(tensor, *args, **kwargs):
            return tensor if args == ('cuda',) else to(tensor, *args, **kwargs)

        groups = parts.prepare_groups(np.array([0, 0, 1, 2, 3, 4]), 'cpu')
        rng = torch.get_rng_state()
        with (patch.multiple(history, SEQ=3, BATCH=2, TRACE_ROWS=2, LOOPS=1),
              patch.object(history, 'trace_forward', side_effect=lambda model, ids, *rest: forward(ids)),
              patch.object(torch.Tensor, 'to', cpu_to),
              patch.object(torch, 'autocast', side_effect=lambda *args, **kwargs: nullcontext())):
            original = history.score_model(model, rows)
            extended = history.score_model(model, rows, frequency=groups)
        self.assertEqual(len(original), 2)
        self.assertEqual(len(extended), 4)
        self.assertEqual(len(calls), 2)
        for expected, actual in zip(original, extended[:2], strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(extended[2] + extended[3], original[0], atol=parts.ATOL, rtol=parts.RTOL)
        torch.testing.assert_close(torch.get_rng_state(), rng)


if __name__ == '__main__':
    unittest.main()
