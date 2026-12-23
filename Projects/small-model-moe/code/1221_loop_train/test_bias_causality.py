"""Exercise the audit on a deterministic CPU router with batch-wide bias updates."""

import unittest

import torch
from torch import nn

from bias_causality import audit_batch, compare, forward, prefix_matches


class Router(nn.Module):
    E = 4

    def __init__(self):
        super().__init__()
        self.register_buffer('expert_bias', torch.zeros(4))
        self.register_buffer('usage_ema', torch.zeros(4))

    def forward(self, ids, *, step_idx):
        scores = ids.new_tensor([[3., 2., 1., -.4], [3., 2., -.4, 1.]], dtype=torch.float32)[ids.flatten()]
        selected = (scores + self.expert_bias).topk(3, dim=-1).indices
        if self.training:
            counts = selected.flatten().bincount(minlength=self.E)
            self.expert_bias.sub_(2 * counts / ids.numel())
            self.usage_ema.add_(counts)
        return selected[:, 2].reshape_as(ids).float()


class Toy(nn.Module):
    n_loops = 2

    def __init__(self):
        super().__init__()
        self.ffn = Router()
        self.calls = 0
        self.fail = False

    def forward(self, ids):
        self.calls += 1
        for step in range(self.n_loops):
            score = self.ffn(ids, step_idx=step)
            if self.fail:
                torch.rand(1)
                raise RuntimeError('toy failure')
        return torch.stack((score, -score), dim=-1), None


class BiasCausalityTest(unittest.TestCase):
    def test_replay_controls_and_row_denominators(self):
        model = Toy().eval()
        ids = torch.zeros((2, 4), dtype=torch.long)
        report, evidence = audit_batch(model, ids, torch.ones_like(ids), 2)
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(model.calls, report['forwards'])
        self.assertEqual(model.calls, 4 + 4 * len(ids))
        self.assertTrue(all(report['original_replay_exact'].values()))
        self.assertEqual(evidence['original_train_top3'].shape, (2, 2, 2, 3))
        self.assertEqual(evidence['original_train_bias'].shape, (2, 4))
        for edit in report['interventions']:
            comparisons = edit['comparisons']
            altered = comparisons['suffix_train_vs_original_train']
            self.assertEqual(altered['first_bias_changed_loop'], 1)
            for row in altered['rows']:
                self.assertEqual(row['first_routing_changed_loop'], 1)
                self.assertEqual(row['top3_set_changed'], [0, 2])
                self.assertEqual(row['top1_changed'], [0, 0])
                self.assertEqual(row['logits_changed_positions'], 2)
                self.assertEqual(row['logits_max_abs_diff'], 1.)
                self.assertGreater(row['ce_delta_sum'], 0.)
                self.assertEqual(row['ce_delta_sum'], row['ce_abs_delta_sum'])
            for group in ('changed_row', 'other_rows'):
                stats = altered['groups'][group]
                self.assertEqual((stats['rows'], stats['prefix_positions'], stats['ce_targets']), (1, 2, 1))
            for control in ('suffix_eval_vs_original_eval', 'suffix_fixed_vs_original_fixed', 'transplant_vs_suffix_train'):
                self.assertTrue(prefix_matches(comparisons[control]))
                self.assertIsNone(comparisons[control]['first_bias_changed_loop'])
        self.assertTrue(prefix_matches(report['baseline']['fixed_vs_eval']))
        self.assertFalse(model.training)
        self.assertEqual(model.ffn.expert_bias.count_nonzero().item(), 0)
        self.assertEqual(model.ffn.usage_ema.count_nonzero().item(), 0)

    def test_ce_omits_target_at_suffix_boundary(self):
        model = Toy()
        ids = torch.zeros((2, 4), dtype=torch.long)
        edited = ids.clone()
        edited[0, 2] = 1
        baseline = forward(model, ids, 2, training=False)
        suffix = forward(model, edited, 2, training=False)
        self.assertEqual(baseline.ce.shape, (2, 1))
        self.assertTrue(prefix_matches(compare(suffix, baseline, 0)))

    def test_exception_removes_hook_and_restores_mode_buffers_and_rng(self):
        model = Toy().eval()
        model.fail = True
        topk = torch.Tensor.topk
        rng = torch.random.get_rng_state()
        with self.assertRaisesRegex(RuntimeError, 'toy failure'):
            forward(model, torch.zeros((2, 4), dtype=torch.long), 2, training=True)
        self.assertFalse(model.ffn._forward_pre_hooks)
        self.assertIs(torch.Tensor.topk, topk)
        self.assertFalse(model.training)
        self.assertFalse(model.ffn.training)
        self.assertEqual(model.ffn.expert_bias.count_nonzero().item(), 0)
        self.assertEqual(model.ffn.usage_ema.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))


if __name__ == '__main__':
    unittest.main()
