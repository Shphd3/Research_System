"""CPU tests for L9 guest eligibility and next-token frequency decomposition."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import frequency_parts as parts
from guest_test import GUESTS, L9, check_routing, frequency_losses, guest_rules
from home_replay import make_rules


class GuestReplayTest(unittest.TestCase):
    def test_tables_and_control_rank(self):
        counts = np.zeros((10, 224), dtype=np.int64)
        experts = np.arange(224)
        counts[experts % 10, experts] = 50
        counts[L9, list(GUESTS)] = 40
        counts[L9, [2, 3, 4, 5]] = [6, 9, 6, 6]
        history = make_rules(counts)
        arms, controls = guest_rules(counts, history)
        self.assertEqual(tuple(arms), ('native', 'home', 'restore', 'remove', 'other'))
        self.assertIsNone(arms['native'])
        self.assertEqual(controls, [3, 2, 4])
        np.testing.assert_array_equal(arms['home'], history['l9'])
        for name in ('home', 'restore', 'remove', 'other'):
            self.assertTrue(arms[name][:L9].all())
        np.testing.assert_array_equal(np.flatnonzero(arms['restore'][L9] & ~arms['home'][L9]), GUESTS)
        np.testing.assert_array_equal(np.flatnonzero(~arms['remove'][L9]), GUESTS)
        np.testing.assert_array_equal(np.flatnonzero(arms['other'][L9] & ~arms['home'][L9]), [2, 3, 4])
        counts[L9, [2, 4, 5]] = 0
        with self.assertRaisesRegex(ValueError, 'positive-frequency'):
            guest_rules(counts, make_rules(counts))

    def test_routing_checks_before_l9_and_at_affected_positions(self):
        native = np.broadcast_to([0, 1, 2], (1, 2, 10, 3)).copy()
        native[0, 1, L9] = [0, 1, 3]
        allowed = np.ones((10, 5), dtype=bool)
        allowed[L9, 2] = False
        selected = native.copy()
        selected[0, 0, L9] = [0, 1, 3]
        check_routing('home', allowed, native, selected)
        for position, step, top3, message in ((0, 8, [0, 1, 3], 'before L9'),
                                              (0, L9, [0, 1, 2], 'masked'),
                                              (0, L9, [0, 3, 4], 'lost an eligible'),
                                              (1, L9, [1, 0, 3], 'reordered')):
            bad = selected.copy()
            bad[0, position, step] = top3
            with self.subTest(position=position, step=step), self.assertRaisesRegex(ValueError, message):
                check_routing('home', allowed, native, bad)

    def test_frequency_losses_use_next_token_and_validate_column_parts(self):
        ids = torch.tensor([[5, 0, 2, 4], [0, 5, 3, 1]])
        logits = torch.arange(48, dtype=torch.float32).reshape(2, 4, 6) / 4
        logits[:, -1] = torch.nan
        frequency = parts.prepare_groups(np.array([0, 0, 1, 2, 3, 4]), 'cpu')
        ce = torch.stack([F.cross_entropy(row[:-1], tokens[1:], reduction='none')
                          for row, tokens in zip(logits, ids, strict=True)])
        decompose = parts.decompose

        def column_parts(*args):
            return tuple(value.unsqueeze(-1) for value in decompose(*args))

        for evaluator in (decompose, column_parts):
            with patch('guest_test.parts.decompose', side_effect=evaluator):
                group, within = frequency_losses(logits, ids, ce, frequency)
                self.assertEqual(group.shape, (2, 3))
                self.assertEqual(within.shape, (2, 3))
                expected = math.log1p(math.exp(.25))
                torch.testing.assert_close(within[0], torch.full((3,), expected))
                parts.check_torch_sum(ce, group, within)
                with self.assertRaises(AssertionError):
                    frequency_losses(logits, ids, ce + 1, frequency)


if __name__ == '__main__':
    unittest.main()
