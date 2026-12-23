"""CPU checks for X195 responses, donor fits and physical document separation."""

import math
import unittest

import numpy as np
import torch

import group_credit as credit
import panels


def features(numeric, selected, weights):
    n = len(numeric)
    return credit.Features(np.asarray(numeric, dtype=np.float64).reshape(n, -1), np.ones((n, 1)),
                           np.asarray(selected), np.asarray(weights, dtype=np.float64))


class GroupCreditTest(unittest.TestCase):
    def test_transfer_matches_weighted_shrinkage_by_hand(self):
        donor = features([0, 1], [[0, 1, 2], [1, 0, 2]], [[.5, .25, .25], [.75, .125, .125]])
        recipient = features([17], [[1, 3, 0]], [[.5, .25, .25]])
        errors = np.array([[2., -1.], [6., 2.]])
        expert0 = (.5 * errors[0] + .125 * errors[1]) / (256. + .625)
        expert1 = (.25 * errors[0] + .75 * errors[1]) / (256. + 1.)
        expected = .5 * expert1 + .25 * expert0
        np.testing.assert_allclose(credit.transfer(errors, donor, recipient, 4), expected[None])

    def test_donor_fit_uses_no_recipient_responses_or_statistics(self):
        donor = features([[0, 9], [1, 9], [2, 9], [3, 9]], [[0, 1, 2]] * 4, [[.5, .25, .25]] * 4)
        first = features([[4, 123]], [[0, 1, 2]], [[.5, .25, .25]])
        both = features([[4, -123], [90, 999]], [[0, 1, 2], [2, 1, 0]], [[.5, .25, .25]] * 2)
        response = np.arange(4.)[:, None] * np.arange(1., 5.)[None, :] + 5.
        single = credit.fit_predictions(response, donor, first, 3, 2)
        together = credit.fit_predictions(response, donor, both, 3, 2)
        np.testing.assert_allclose(single['cheap'], [[9., 13., 17., 21.]])
        np.testing.assert_allclose(single['constant'], response.mean(axis=0)[None])
        for name in single:
            self.assertEqual(together[name].shape, (2, 4))
            self.assertTrue(np.isfinite(together[name]).all())
            np.testing.assert_allclose(single[name], together[name][:1])

    def test_shift_moves_entire_rows_before_transfer(self):
        errors = np.arange(24.).reshape(6, 4)
        np.testing.assert_array_equal(credit.roll_rows(errors, 2), errors[[3, 4, 5, 0, 1, 2]])
        donor = features([0] * 4, [[0, 2, 3]] * 2 + [[1, 2, 3]] * 2, [[.5, .25, .25]] * 4)
        recipient = features([0], [[0, 2, 3]], [[.5, .25, .25]])
        y = np.array([[-1.] * 4, [-3.] * 4, [2.] * 4, [2.] * 4])
        predictions = credit.fit_predictions(y, donor, recipient, 4, 2)
        np.testing.assert_allclose(predictions['combined'], np.full((1, 4), -1. / 257.))
        np.testing.assert_allclose(predictions['shifted'], np.full((1, 4), 1. / 257.))

    def test_eot_strictly_between_rows_and_pair_fallback(self):
        train = np.zeros((10, 2), dtype=np.uint16)
        groups = np.array([[0], [4], [5], [9]])
        train[[0, 2, 4, 5, 7, 9], 1] = panels.EOT
        self.assertEqual(credit.document_separation(train, groups),
                         dict(global_gap_failures=1, pair_gap_failures=[0, 0]))
        train[2, 1] = 0
        self.assertEqual(credit.document_separation(train, groups),
                         dict(global_gap_failures=2, pair_gap_failures=[1, 0]))
        long_train = np.zeros((credit.GAP_CHUNK_ROWS + 4, 2), dtype=np.uint16)
        long_train[-2, 0] = panels.EOT
        self.assertEqual(credit.eot_gap_failures(long_train, np.array([[0], [len(long_train) - 1]])), 0)

    def test_local_responses_and_features(self):
        logits = torch.zeros((1, 3, 2), dtype=torch.bfloat16)
        z = torch.zeros((1, 3, 2))
        s = torch.tensor([[[2., 0.], [0., 0.], [2., 0.]]])
        gold = torch.tensor([[0, 1]])
        head = torch.tensor([[1., 0.], [-1., 0.]])
        y, diagnostics, ce = credit.local_responses(logits, z, s, gold, head, torch.ones(2), 1.,
                                                    torch.Generator().manual_seed(19))
        labels = torch.multinomial(torch.full((2, 2), .5), credit.DRAWS, replacement=True,
                                   generator=torch.Generator().manual_seed(19))
        score = math.tanh(math.sqrt(2.))
        null = float((2 * labels[0].float() - 1).mean()) * score
        torch.testing.assert_close(y, torch.tensor([[-score, null, -score - null, -1.], [0.] * 4]))
        torch.testing.assert_close(diagnostics, torch.tensor([[.5, math.log(2.), 2.], [.5, math.log(2.), 0.]]))
        self.assertAlmostEqual(float(ce), 2 * math.log(2.), places=6)
        self.assertTrue(torch.isfinite(y).all())

    def test_recipient_summary_preserves_all_targets_and_empty_panels(self):
        y = np.array([[0.] * 4, [2.] * 4])
        predictions = dict(cheap=np.zeros((2, 4)), combined=np.ones((2, 4)))
        masks = {name: np.array([[True, False]]) for name in panels.NAMES}
        masks['all'] = np.ones((1, 2), dtype=bool)
        masks['rare_repeat'] = np.zeros((1, 2), dtype=bool)
        report = credit.summarize(y, predictions, masks)
        self.assertEqual(report['count'], 2)
        self.assertEqual(report['groups']['all']['teacher_mean']['raw'], 1.)
        self.assertEqual(report['groups']['rare_first']['predicted_mean']['combined']['null'], 1.)
        self.assertIsNone(report['groups']['rare_repeat']['teacher_mean']['centered'])
        self.assertEqual(report['mse']['cheap']['linear'], 2.)
        self.assertEqual(report['cheap_vs_combined_relative_gain']['raw'], .5)
        self.assertEqual(report['prediction_sd']['combined']['raw'], 0.)


if __name__ == '__main__':
    unittest.main()
