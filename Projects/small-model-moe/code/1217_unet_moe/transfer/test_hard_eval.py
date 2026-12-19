import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import hard_eval
from ss_model import Head


class CompareScoresTest(unittest.TestCase):
    def setUp(self):
        self.dense = torch.full((4, 16), -2.0)
        self.dense[:, 0] = 0.0
        self.dense[:2, 1] = torch.tensor([-2e-5, 0.0])
        self.truth = torch.tensor([1, 1, 0, 0])
        self.changed = torch.tensor([True, False, True, False])
        self.archive_nll = F.cross_entropy(self.dense, self.truth, reduction='none')

    def check(self, logits, archive_pred=None, archive_nll=None):
        if archive_pred is None:
            archive_pred = self.dense.argmax(-1)
        if archive_nll is None:
            archive_nll = self.archive_nll
        return hard_eval.compare_scores(logits, self.dense, self.truth, archive_pred,
                                        archive_nll, self.changed)

    def test_near_tie_and_exact_tie_keep_all_predictions(self):
        logits = self.dense.clone()
        logits[0, 1] = 1e-5
        archive = torch.tensor([1, 1, 0, 0])
        report = self.check(logits, archive)
        full = report['full']
        self.assertEqual(full['denominator'], 4)
        self.assertEqual(full['dispatch_correct'], 3)
        self.assertEqual(full['dense_correct'], 2)
        self.assertEqual(full['archive_correct'], 4)
        self.assertEqual(full['dispatch_dense_argmax_disagreements'], 1)
        self.assertEqual(full['dense_archive_argmax_disagreements'], 2)
        self.assertEqual(full['dense_archive_exact_tie_disagreements'], 1)
        self.assertAlmostEqual(full['max_dense_archive_original_score_gap'], 2e-5)
        held = report['held_rewrite']
        self.assertEqual(held['denominator'], 2)
        self.assertEqual(held['dispatch_correct'], 2)
        self.assertEqual(held['dense_correct'], 1)

    def test_rejects_tampered_logit_class_and_nll(self):
        logits = self.dense.clone()
        logits[3, 15] += 1.1e-4
        with self.assertRaisesRegex(ValueError, 'logit_abs_error'):
            self.check(logits)
        with self.assertRaisesRegex(ValueError, 'dispatch_archive_original_score_gap'):
            self.check(self.dense, torch.tensor([0, 0, 0, 9]))
        archive_nll = self.archive_nll.clone()
        archive_nll[3] += 2e-4
        with self.assertRaisesRegex(ValueError, 'nll_error_vs_archive'):
            self.check(self.dense, archive_nll=archive_nll)

    def test_rejects_nonfinite_scores(self):
        logits = self.dense.clone()
        logits[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'logit_abs_error'):
            self.check(logits)


class HeldRewritesTest(unittest.TestCase):
    def test_scope_requires_novel_target_untaught_and_changed(self):
        plan = np.array([0, 4, 4, 4, 5])
        raw = np.array([0, 0, 1, 2, 0])
        cell = np.zeros((20, 3), dtype=int)
        cell[4] = [1, 0, 1]
        cell[5, 0] = 1
        allowed = np.zeros((16, 3), dtype=bool)
        allowed[0, 2] = True
        target = np.arange(16) == 0
        data = dict(test_plan=plan, test_raw=raw, c1n1=cell, allowed=allowed,
                    target=target, p=np.zeros(16, dtype=int),
                    bases=np.zeros((4, 3), dtype=int), role_c1n1=cell.copy())
        held, changed, truth = hard_eval.held_rewrites(data)
        np.testing.assert_array_equal(held, [False, True, True, False, False])
        np.testing.assert_array_equal(changed, [False, True, False, False, False])
        np.testing.assert_array_equal(truth, [0, 1, 0, 1, 1])
        data['role_c1n1'][4, 0] = 0
        with self.assertRaises(AssertionError):
            hard_eval.held_rewrites(data)


class ReplayTest(unittest.TestCase):
    @torch.no_grad()
    def test_short_final_batch_and_corrupted_route_counts(self):
        torch.manual_seed(3)
        model = Head('flat').eval()
        prefix = torch.randn(5, 96)
        names = torch.tensor([1, 3, 1, 0, 19])
        truth = torch.tensor([0, 1, 2, 3, 4])
        changed = torch.tensor([False, True, False, False, True])
        logits = model(prefix, names)['logits']
        review = dict(pred=logits.argmax(-1).numpy().astype('u1'),
                      nll=F.cross_entropy(logits, truth, reduction='none').numpy())
        original = hard_eval.predict
        with patch.object(hard_eval, 'predict', wraps=original) as dispatch:
            report = hard_eval.replay(model, 'flat', review, prefix, names, truth, changed, batch_size=2)
        self.assertEqual([len(call.args[2]) for call in dispatch.call_args_list], [2, 2, 1])
        self.assertEqual(report['full']['denominator'], 5)
        self.assertEqual(report['held_rewrite']['denominator'], 2)
        self.assertEqual(sum(report['full']['expert_rows']), 10)
        self.assertEqual(sum(report['held_rewrite']['expert_rows']), 4)

        def corrupt(prepared, inputs, aliases):
            result = original(prepared, inputs, aliases)
            result['expert_rows'][0] += 1
            return result

        with patch.object(hard_eval, 'predict', side_effect=corrupt):
            with self.assertRaisesRegex(AssertionError, 'incorrect logical row total'):
                hard_eval.replay(model, 'flat', review, prefix, names, truth, changed, batch_size=2)

    def test_speed_schedule_uses_complete_permutations_and_alternates(self):
        for size in (128, 2048):
            order = hard_eval.speed_indices(hard_eval.POSITIONS, size)
            self.assertEqual(order.shape, (30, size))
            np.testing.assert_array_equal(order, hard_eval.speed_indices(hard_eval.POSITIONS, size))
            sequence = order.ravel()
            for start in range(0, len(sequence), hard_eval.POSITIONS):
                segment = sequence[start:start + hard_eval.POSITIONS]
                self.assertEqual(len(np.unique(segment)), len(segment))
                self.assertTrue(((0 <= segment) & (segment < hard_eval.POSITIONS)).all())
        orders = [hard_eval.speed_order(i) for i in range(7)]
        self.assertEqual(len(set(orders[:6])), 6)
        self.assertEqual(orders[0], orders[1][::-1])
        self.assertEqual(orders[0], orders[-1])


if __name__ == '__main__':
    unittest.main()
