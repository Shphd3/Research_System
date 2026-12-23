"""CPU checks for the single-arm configuration and initialization receipt."""

from types import SimpleNamespace
import unittest

import torch

import runner
from single import MILESTONES, PARENT, model_config, parameter_digest


class SingleTests(unittest.TestCase):
    def test_only_width_and_budget_override_the_parent(self):
        parent = dict(name=PARENT, d_model=640, steps=6000, head_dim=128, micro_batch=8,
                      global_batch=128, seq=1024, seed=42)
        source = SimpleNamespace(get_d3_v6_configs=lambda: {PARENT: parent})
        self.assertEqual(model_config(source), dict(parent, d_model=384, steps=76294))
        self.assertEqual(parent['d_model'], 640)
        self.assertEqual(parent['steps'], 6000)
        self.assertEqual(MILESTONES, runner.MILESTONES | {100, 250, 500, 1000, 3000, 6000})

    def test_initial_parameter_digest_matches_and_detects_changes(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            full = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
            torch.manual_seed(42)
            latest = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        receipt = parameter_digest(full)
        self.assertEqual(len(receipt), 64)
        self.assertEqual(receipt, parameter_digest(latest))
        with torch.no_grad():
            latest[-1].bias[-1].add_(1)
        self.assertNotEqual(receipt, parameter_digest(latest))


if __name__ == '__main__':
    unittest.main()
