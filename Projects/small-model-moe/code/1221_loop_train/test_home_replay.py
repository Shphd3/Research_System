"""CPU checks for home, borrowing, and forced-bias replay."""

import unittest

import numpy as np
import torch

from home_replay import SEED, check_arm, check_top3, make_rules, replay
from test_bias_causality import Toy


def example_counts():
    counts = np.zeros((10, 40), dtype=np.int64)
    experts = np.arange(40)
    counts[experts // 4, experts] = 10
    counts[[2, 3], 0] = 2
    counts[0, 4] = 4
    return counts


class HomeReplayTest(unittest.TestCase):
    def test_ranked_rules_and_wrong_budget(self):
        counts = example_counts()
        rules = make_rules(counts)
        self.assertEqual(tuple(rules), ('home', 'two', 'wrong', 'seen', 'l8', 'l9'))
        home = rules['home']
        np.testing.assert_array_equal(home.argmax(axis=0), np.arange(40) // 4)
        np.testing.assert_array_equal(rules['seen'], counts > 0)
        expected = home.copy()
        expected[2, 0] = expected[0, 4] = True
        np.testing.assert_array_equal(rules['two'], expected)
        wrong = rules['wrong']
        self.assertTrue(wrong[home].all())
        np.testing.assert_array_equal(wrong.sum(axis=1), expected.sum(axis=1))
        rng = np.random.default_rng(SEED)
        for t in range(10):
            n = (expected[t] & ~home[t]).sum()
            extra = rng.choice(np.flatnonzero(~home[t]), size=n, replace=False)
            np.testing.assert_array_equal(np.flatnonzero(wrong[t] & ~home[t]), np.sort(extra))
        for t in (8, 9):
            allowed = rules[f'l{t}']
            np.testing.assert_array_equal(allowed[t], home[t])
            self.assertTrue(allowed[np.arange(10) != t].all())

    def test_invalid_history(self):
        for kind, value in (('Duplicate', [0, 1, 1]), ('out of range', [0, 1, 4]),
                            ('shape or dtype', [0., 1., 2.])):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                check_top3(np.array(value), (3,), 4)
        for kind, change in (('absent', (0, 1, 0)), ('Tied', (2, 0, 10))):
            counts = example_counts()
            t, expert, value = change
            counts[t, expert] = value
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                make_rules(counts)
        counts = example_counts()
        counts[9, 38:] = 0
        counts[8, 38:] = 10
        with self.assertRaisesRegex(ValueError, 'fewer than three'):
            make_rules(counts)

    def test_real_trace_replay_uses_forced_bias_and_restores_buffers(self):
        model = Toy().eval()
        ids = torch.zeros((2, 4), dtype=torch.long)
        with torch.no_grad():
            model.ffn.expert_bias[2:] = torch.tensor([.25, -.25])
        original_bias = model.ffn.expert_bias.clone()
        ce, native = replay(model, ids)
        allowed = np.ones((2, 4), dtype=bool)
        control_ce, control = replay(model, ids, allowed)
        self.assertEqual(ce.tobytes(), control_ce.tobytes())
        np.testing.assert_array_equal(control, native)
        allowed[1, 2] = False
        changed_ce, changed = replay(model, ids, allowed)
        check_arm('masked', allowed, native, changed)
        np.testing.assert_array_equal(changed[:, :, 0], native[:, :, 0])
        self.assertTrue((changed[:, :, 1, 2] == 3).all())
        self.assertFalse(np.array_equal(changed_ce, ce))
        self.assertTrue(torch.equal(model.ffn.expert_bias, original_bias))
        self.assertFalse(model.ffn.usage_ema.any())
        self.assertEqual(model.calls, 3)
        premature = changed.copy()
        premature[:, :, 0] = premature[:, :, 0, ::-1]
        with self.assertRaisesRegex(ValueError, 'before the first loop'):
            check_arm('premature', allowed, native, premature)
        with self.assertRaisesRegex(ValueError, 'masked expert'):
            check_arm('illegal', allowed, native, native)


if __name__ == '__main__':
    unittest.main()
