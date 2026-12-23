"""CPU tests for V7 history pairing and the native Top3 trace."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_history as evaluate


class HistoryEvaluationTest(unittest.TestCase):
    def test_pair_signs_bucket_masks_and_repeated_control(self):
        panel = dict(group=np.array(['new', 'new', 'unseen', 'old', 'old', 'unseen']),
                     bucket=np.array([2, 2, 2, 3, 3, 3]), y=np.array([41, 41, 41, 42, 43, 42]),
                     control=np.array([2, 2, -1, 5, -1, -1]))
        parent = np.full(6, 10.)
        changes = np.array([[-2., -4.], [-1., -2.], [-1., -2.],
                            [-3., -4.], [-2., -2.], [-1., -1.]])
        report = evaluate.comparison(panel, parent, parent[:, None] + changes, ['native', 'common'])
        group = report['new_bucket_ge_2']
        self.assertEqual(group['unique_controls'], 1)
        common = group['arms']['common']
        self.assertEqual(common['change_vs_parent']['mean'], -3.)
        self.assertEqual(common['change_vs_native']['mean'], -1.5)
        self.assertEqual(common['exposure_minus_control_change']['mean'], -1.)
        self.assertEqual(common['paired_change_vs_native']['mean'], -.5)
        self.assertEqual(common['paired_change_vs_native']['samples'], 2)
        self.assertEqual(common['paired_change_vs_native']['answers'], 1)
        self.assertEqual(report['new_bucket_ge_3']['parent_ce']['samples'], 0)
        old = report['old_bucket_ge_3']['arms']['common']
        self.assertEqual(old['change_vs_parent']['samples'], 2)
        self.assertEqual(old['paired_change_vs_native']['samples'], 1)
        self.assertEqual(old['paired_change_vs_native']['mean'], -1.)

    def test_compare_uses_named_reference_in_second_column(self):
        panel = dict(val_row=evaluate.START + np.arange(3), target_pos=np.full(3, 8),
                     group=np.array(['new', 'new', 'unseen']), bucket=np.full(3, 3),
                     y=np.full(3, 41), control=np.array([2, 2, -1]))
        parent = np.full((3, 8), 10.)
        candidate = parent.copy()
        baseline = parent.copy()
        candidate[:, 7] = [6., 8., 8.]
        baseline[:, 7] = [8., 9., 9.]
        route = np.broadcast_to(np.array([1, 2, 3]), (1, 1, evaluate.LOOPS, 3)).copy()
        changed = route.copy()
        changed[0, 0, 4, 2] = 4
        meta = dict(parent_sha256='parent', val_sha256='val', bucket_sha256='buckets', model={})
        scores = {'parent': (meta, parent, route), 'candidate': (meta, candidate, changed),
                  'native': (meta, baseline, route), 'bank_compact': (meta, baseline, route)}

        def args_for(name, **kwargs):
            return SimpleNamespace(case=[('candidate', Path('candidate')), (name, Path(name))],
                                   parent=Path('parent'), panel=Path('panel'), output=Path('report'), **kwargs)

        with (patch.object(evaluate.os.path, 'lexists', return_value=False),
              patch.object(evaluate, 'load_panel', return_value=panel) as load_panel,
              patch.object(evaluate, 'digest', return_value='panel'),
              patch.object(evaluate, 'load_scores', side_effect=lambda path, name, sha: scores[name]),
              patch.object(evaluate, 'save_json') as save):
            evaluate.compare(args_for('native'))
            legacy = save.call_args.args[1]
            evaluate.compare(args_for('bank_compact', reference='bank_compact'))
            named = save.call_args.args[1]
            with self.assertRaisesRegex(ValueError, 'defer_compact'):
                evaluate.compare(args_for('bank_compact', reference='defer_compact'))
            self.assertEqual(load_panel.call_count, 2)

        self.assertNotIn('reference', legacy)
        self.assertEqual(named['reference'], 'bank_compact')
        self.assertEqual(named['signs']['change_vs_reference'], 'arm CE minus bank_compact CE')
        self.assertIn('bank_compact', named['signs']['paired_change_vs_reference'])
        for cohort, group in legacy['cohorts'].items():
            other = named['cohorts'][cohort]
            for mode, metrics in group['arms'].items():
                renamed = 'bank_compact' if mode == 'native' else mode
                self.assertEqual(other['arms'][renamed],
                                 {key.replace('_vs_native', '_vs_reference'): value for key, value in metrics.items()})
        trace = named['top3_set_change_vs_reference']['rates']
        self.assertEqual(trace['candidate'], legacy['top3_set_change_vs_native']['rates']['candidate'])
        self.assertEqual(trace['candidate'][4], 1.)
        self.assertEqual(trace['bank_compact'], [0.] * evaluate.LOOPS)
        self.assertNotIn('top3_set_change_vs_native', named)
        with self.assertRaisesRegex(ValueError, 'bank_compact'):
            evaluate.comparison(panel, parent[:, 7], candidate[:, 7, None], ['candidate'], 'bank_compact')

    def test_answer_bootstrap_uses_resampled_position_count(self):
        values = np.array([[1.], [3.], [10.]])
        draws, seed = 24, 19
        found, = evaluate.answer_bootstrap(values, np.array([5, 5, 6]), draws, seed)
        weights = np.random.default_rng(seed).multinomial(2, [.5, .5], size=draws)
        expected = (weights @ [4., 10.]) / (weights @ [2, 1])
        self.assertAlmostEqual(found['mean'], 14. / 3.)
        np.testing.assert_allclose([found['lo'], found['hi']], np.quantile(expected, [.025, .975]))

    def test_top3_reorder_leaves_set_unchanged(self):
        native = np.broadcast_to(np.array([1, 2, 3]), (2, 2, 10, 3))
        reordered = native[..., ::-1].copy()
        reordered[0, 0, 4, 0] = 5
        expected = np.zeros(10)
        expected[4] = .25
        np.testing.assert_array_equal(evaluate.set_change(reordered, native), expected)

    def test_topk_capture_returns_original_values_and_restores_method(self):
        ids = torch.tensor([[1, 0], [0, 1]])
        scores = torch.tensor([[0., 3., 1., 2.], [0., 2., 1., 3.], [3., 0., 1., 2.], [2., 0., 3., 1.]])
        original = torch.Tensor.topk
        before = scores.clone()

        def model(_ids):
            return scores.topk(3, dim=-1), (scores + 1).topk(3, dim=-1)

        expected = model(ids)
        actual, trace = evaluate.trace_forward(model, ids, experts=4, loops=2)
        for output, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(output.values, reference.values, atol=0., rtol=0.)
            torch.testing.assert_close(output.indices, reference.indices)
        torch.testing.assert_close(trace, torch.stack([part.indices for part in expected], dim=1).reshape(2, 2, 2, 3))
        torch.testing.assert_close(scores, before, atol=0., rtol=0.)
        self.assertIs(torch.Tensor.topk, original)
        with self.assertRaisesRegex(ValueError, 'Top3'):
            evaluate.trace_forward(model, ids, experts=4, loops=1)
        self.assertIs(torch.Tensor.topk, original)


if __name__ == '__main__':
    unittest.main()
