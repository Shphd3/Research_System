"""CPU checks of update geometry and compact W2 activation capture."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import bank_ops
import frequency_parts as frequency
from template_transfer import ARMS, capture_activations, loss_parts, project, unit_direction, weight_arms


class TemplateTransferTest(unittest.TestCase):
    def test_decomposition_norm_control_and_degenerate_directions(self):
        zero = torch.full((3, 2, 2), 2.)
        delta = torch.tensor([[[3., 0.], [4., 0.]], [[1., 2.], [3., 4.]], [[0., 0.], [0., 0.]]])
        shared = zero + delta
        mean = torch.tensor([[2., 0.], [0., 0.], [1., 0.]])
        direction = unit_direction(mean)
        projected = project(delta, direction)
        remaining = delta - projected
        torch.testing.assert_close(project(remaining, direction), torch.zeros_like(delta))
        torch.testing.assert_close(remaining + projected, delta)
        torch.testing.assert_close(projected[1:], torch.zeros_like(projected[1:]))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            weights, norms = weight_arms(zero, zero, shared, mean)
        self.assertEqual(tuple(weights), ARMS)
        self.assertTrue(all(w.dtype == torch.bfloat16 for w in weights.values()))
        np.testing.assert_allclose(norms['delta_norm'], [5., np.sqrt(30.), 0.])
        np.testing.assert_array_equal(norms['projected_norm'], [3., 0., 0.])
        torch.testing.assert_close(weights['residual'].float() + weights['template'].float() - zero, shared)
        torch.testing.assert_close(weights['wrong'][0].float(), torch.tensor([[5., 2.], [2., 2.]]))
        torch.testing.assert_close(weights['constant'].float() - zero,
                                   delta - delta.mean(dim=1, keepdim=True))
        matched = torch.linalg.vector_norm(weights['norm'].float() - zero, dim=(1, 2))
        torch.testing.assert_close(matched, torch.linalg.vector_norm(remaining, dim=(1, 2)), atol=.02, rtol=0.)
        for name in ('residual', 'wrong', 'norm'):
            torch.testing.assert_close(weights[name][1], weights['shared'][1])
            torch.testing.assert_close(weights[name][2], weights['zero'][2])

    def test_activation_capture_uses_exact_weight_identity_and_expert_counts(self):
        weights = (torch.zeros(4, 1, 2), torch.zeros(4, 1, 2), torch.zeros(4, 2, 1))
        ffn = SimpleNamespace(w2=weights[2])
        counts = torch.tensor([0, 2, 0, 1])
        h = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
        bank = bank_ops.ExpertBank(weights, 1, 'compact', torch.float32)
        bank_method = bank_ops.ExpertBank.for_loop

        kernel_rows = []

        def fake_kernel(x, w, *, offs):
            kernel_rows.append((x.shape[0], offs.tolist()))
            return x

        def padded_mm(x, w, *, offs):
            rows = torch.arange(len(x), dtype=offs.dtype)
            real_rows = rows + torch.searchsorted(offs, rows, right=True)
            padded_ends = offs + torch.arange(1, len(w) + 1, dtype=offs.dtype)
            padded = x.new_zeros((len(x) + len(w), x.shape[1])).index_copy_(0, real_rows, x)
            return torch._grouped_mm(padded, w, offs=padded_ends).index_select(0, real_rows)

        h100 = SimpleNamespace(grouped_mm=padded_mm)
        with (patch.dict(sys.modules, {'h100_progress': h100}),
              patch.object(torch, '_grouped_mm', fake_kernel, create=True)):
            with capture_activations(ffn, 1) as (sums, hits, calls):
                offs, (_, _, w2) = bank.for_loop(0, counts)
                h100.grouped_mm(10 * h, w2.clone(), offs=offs)
                torch.testing.assert_close(h100.grouped_mm(h, w2, offs=offs), h)
            self.assertEqual(kernel_rows, [(5, [3, 5]), (5, [3, 5])])
            torch.testing.assert_close(hits, counts)
            torch.testing.assert_close(sums, torch.tensor([[0., 0.], [4., 6.], [0., 0.], [5., 6.]]))
            self.assertFalse(sums.requires_grad)
            self.assertEqual(calls, [1])
            self.assertIs(h100.grouped_mm, padded_mm)
            self.assertIs(bank_ops.ExpertBank.for_loop, bank_method)
            with self.assertRaisesRegex(ValueError, 'unpadded input rows'), capture_activations(ffn, 1):
                offs, (_, _, w2) = bank.for_loop(0, counts)
                h100.grouped_mm(h, w2, offs=offs + 1)
            self.assertEqual(len(kernel_rows), 2)
            self.assertIs(h100.grouped_mm, padded_mm)
            with self.assertRaisesRegex(RuntimeError, 'test error'), capture_activations(ffn, 1):
                bank.for_loop(0, counts)
                raise RuntimeError('test error')
            self.assertIs(h100.grouped_mm, padded_mm)
            self.assertIs(bank_ops.ExpertBank.for_loop, bank_method)
            self.assertIs(torch._grouped_mm, fake_kernel)

    def test_receiver_loss_parts_align_with_next_tokens(self):
        groups = frequency.prepare_groups(np.array([0, 1, 2, 3, 4]), 'cpu')
        logits = torch.tensor([[[0., 0., 0., 1., 0.], [0., 1., 0., 0., 0.], [0., 0., 0., 0., 0.]]])
        ids = torch.tensor([[0, 3, 1]])
        ce, group, within = loss_parts(logits, ids, groups)
        self.assertEqual(ce.shape, (1, 2))
        self.assertEqual(ce.dtype, np.float32)
        np.testing.assert_allclose(ce, torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:],
                                                                          reduction='none').numpy()[None])
        np.testing.assert_allclose(group + within, ce, atol=frequency.ATOL, rtol=frequency.RTOL)


if __name__ == '__main__':
    unittest.main()
