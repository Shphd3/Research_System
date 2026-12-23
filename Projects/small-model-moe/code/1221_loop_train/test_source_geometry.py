"""CPU tests for the local E182 response, projection and causal attention."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from source_geometry import (dense_attention, expert_responses, full_prefix_mask, projection_energies,
                             residual_energy, roster, swiglu_direction)


class SourceGeometryTest(unittest.TestCase):
    def test_grouped_swiglu_values_and_direction_match_independent_autograd(self):
        torch.manual_seed(182)
        x, v = torch.randn(2, 3, 2)
        ffn = SimpleNamespace(w1=torch.randn(4, 2, 3), w3=torch.randn(4, 2, 3), w2=torch.randn(4, 3, 2))
        idx = torch.tensor([[3, 0, 1], [0, 2, 3], [2, 1, 0]])
        values, tangents, errors = expert_responses(ffn, x, v, idx)
        self.assertEqual(errors.numel(), idx.numel())
        self.assertLess(float(errors.max()), 1e-3)
        for i, ids in enumerate(idx):
            for slot, expert in enumerate(ids):
                def expert_output(row):
                    return (F.silu(row @ ffn.w1[expert]) * (row @ ffn.w3[expert])) @ ffn.w2[expert]

                value, tangent = torch.autograd.functional.jvp(expert_output, x[i], v[i])
                torch.testing.assert_close(values[i, slot], value)
                torch.testing.assert_close(tangents[i, slot], tangent)

    def test_known_spans_and_rank_deficiency(self):
        values = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.]]], dtype=torch.float64)
        tangents = torch.tensor([[[3., 0., 2., 1.], [0., 0., 0., 1.], [0., 0., 1., 1.]]], dtype=torch.float64)
        weights = torch.ones(1, 3, dtype=torch.float64)
        energies = projection_energies(values, tangents, weights)[0]
        torch.testing.assert_close(energies[0], torch.tensor(8 / 9, dtype=torch.float64))
        torch.testing.assert_close(energies[1], torch.tensor(2 / 9, dtype=torch.float64))
        # The common direction has equal third and fourth coordinates outside the first span.
        torch.testing.assert_close(energies[2], torch.tensor(1 / 9, dtype=torch.float64))
        rank_one = values[:, :1].transpose(1, 2).expand(-1, -1, 2)
        torch.testing.assert_close(residual_energy(values, rank_one), torch.ones(1, dtype=torch.float64))
        zero = projection_energies(values, tangents, torch.zeros_like(weights))
        torch.testing.assert_close(zero, torch.zeros_like(zero))

    def test_roster_uses_bias_for_membership_only(self):
        gate = nn.Linear(1, 4, bias=False)
        with torch.no_grad():
            gate.weight[:, 0] = torch.tensor([1., .5, 0., -1.])
        ffn = SimpleNamespace(gates=[gate], expert_bias=torch.tensor([0., 0., 0., 1.]))
        idx, weights = roster(ffn, torch.ones(1, 1), 0)
        self.assertEqual(idx.tolist(), [[3, 0, 1]])
        scores = torch.tensor([[-1., 1., .5]]).sigmoid()
        torch.testing.assert_close(weights, scores / (scores.sum(dim=-1, keepdim=True) + 1e-9))

    def test_dense_attention_gqa_scaling_softcap_and_causality(self):
        q = torch.tensor([[[[4., 2.], [9., 4.]], [[2., 4.], [4., 9.]]]])
        k = torch.tensor([[[[2., 0.], [0., 2.]]]])
        v = torch.tensor([[[[1., 3., 5.], [4., 2., 0.]]]])
        self.assertIsNone(full_prefix_mask(2, 256, q.device))
        with self.assertRaisesRegex(ValueError, 'full causal window'):
            full_prefix_mask(2, 1, q.device)
        actual = dense_attention(q, k, v, score_mod=object(), block_mask=None, enable_gqa=True)
        torch.testing.assert_close(actual[:, :, 0], v[:, :, 0].expand(-1, 2, -1))
        for head in range(2):
            scores = torch.mv(k[0, 0], q[0, head, 1]) / (2 ** .5)
            want = (12 * (scores / 12).tanh()).softmax(0) @ v[0, 0]
            torch.testing.assert_close(actual[0, head, 1], want)

    def test_zero_direction_has_zero_derivative(self):
        x = torch.tensor([[.2, -.3]])
        identity = torch.eye(2)
        _, tangent = swiglu_direction(x, torch.zeros_like(x), identity, identity, identity)
        torch.testing.assert_close(tangent, torch.zeros_like(tangent))


if __name__ == '__main__':
    unittest.main()
