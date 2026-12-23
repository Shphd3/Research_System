"""CPU checks for sign decomposition and leave-one-call-out direction."""

import unittest

import torch
from torch import nn

import loop_write as lw
from role_signs import FIELDS, accumulate, position_stats, shift_documents, summarize_matrix


class RoleSignsTest(unittest.TestCase):
    def test_quadrants_and_projection_energy_with_zero_key(self):
        u = torch.tensor([[2.], [2.], [-2.], [-2.], [0.]])
        v = torch.tensor([[3.], [-4.], [5.], [-6.], [7.]])
        h = torch.ones_like(u)
        g = torch.tensor([[1.], [1.], [1.], [1.], [2.]])
        expected = [1, 1, 1, 1, 6, 8, 10, 12, 1, 5, 36, 18, 18, 2, 1, .5, 5, 2, .5, 135]
        torch.testing.assert_close(position_stats(u, v, h, g), torch.tensor(expected, dtype=torch.float64))

    def test_shift_moves_keys_and_adjoints_as_whole_documents(self):
        u = torch.tensor([[1.], [2.], [3.], [4.]])
        v = torch.tensor([[1.], [-2.], [-3.], [4.]])
        shifted_u, shifted_v = shift_documents(u, v, 2)
        torch.testing.assert_close(shifted_u, u[[2, 3, 0, 1]])
        torch.testing.assert_close(shifted_v, v[[2, 3, 0, 1]])
        grams = torch.zeros(2, 1, 1)
        summary = torch.zeros(1, 2, len(FIELDS), dtype=torch.float64)
        accumulate([(u, v), (u, v)], grams, summary, 2)
        torch.testing.assert_close(grams[:, 0, 0], torch.tensor([4., 4.]))
        field = FIELDS.index('negative_abs_mass')
        self.assertEqual(summary[0, 0, field].item(), 0.)
        self.assertEqual(summary[0, 1, field].item(), 146.)

    def test_matrix_influence_sign_uses_full_minus_omitted_with_momentum(self):
        class MomentumStep:
            def __init__(self, params):
                self.param, = params
                self.bufs = [torch.zeros_like(self.param)]

            def step(self, lr):
                self.bufs[0].mul_(.5).add_(self.param.grad)
                self.param.add_(self.bufs[0], alpha=-lr)

        layer = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(2.)
        m = lw.Matrix('toy', 2, 'ffn', (7, 9), layer)
        gradients = torch.tensor([[[2., 0.]], [[1., 1.]]])
        momentum = torch.tensor([[2., 4.]])
        positions = torch.zeros(1, 2, len(FIELDS), dtype=torch.float64)
        report = summarize_matrix(m, gradients.sum(0), gradients, positions, momentum, MomentumStep, {}, .5)
        pair, = report['pairs']
        self.assertEqual((pair['earlier'], pair['later']), (7, 9))
        self.assertEqual(report['full_update_norm'], 2.5)
        self.assertEqual(report['calls'][0]['delta_relative_to_full_update'], .4)
        self.assertEqual(pair['aggregated_gradient_overlap']['inner_product'], 2.)
        self.assertEqual(pair['earlier_kept_on_later']['inner_product'], -1.)
        self.assertEqual(pair['later_kept_on_earlier']['inner_product'], -1.)
        self.assertAlmostEqual(pair['earlier_kept_on_later']['cosine'], -2 ** -.5)
        torch.testing.assert_close(layer.weight, torch.tensor([[2., 2.]]))
        torch.testing.assert_close(momentum, torch.tensor([[2., 4.]]))


if __name__ == '__main__':
    unittest.main()
