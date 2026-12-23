"""Small CPU references for RMSNorm, the label null, and opposite-half fitting."""

from itertools import product
import unittest

import numpy as np
import torch

import credit_null as credit
import panels


class CreditNullTest(unittest.TestCase):
    def test_rms_jacobian_transpose_matches_autograd(self):
        z = torch.tensor([[1.2, -2., 0.5], [0., 0., 0.]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([1., 2., -.5], dtype=z.dtype)
        a = torch.tensor([[3., 1., -1.], [1., 2., 3.]], dtype=z.dtype)
        eps = 1e-6
        native = z * (z.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * w
        expected, = torch.autograd.grad(native, z, a)
        torch.testing.assert_close(credit.rms_vjp(z, w, a, eps), expected, rtol=1e-13, atol=1e-13)

    def test_binary_label_enumeration_matches_centering_factor(self):
        p = torch.tensor([.25, .75], dtype=torch.float64)
        # Two distinct fixed-prefix distributions with E[g_i] = 0.
        gradients = torch.stack((-p, 1. - p), dim=1)[..., None]
        s = torch.tensor([[1.], [-2.]], dtype=p.dtype)
        q = credit.signed_credit(gradients, s[:, None])
        expected = torch.zeros_like(s)
        for labels in product(range(2), repeat=2):
            probability = (p[0] if labels[0] else 1 - p[0]) * (p[1] if labels[1] else 1 - p[1])
            picked_g = gradients[torch.arange(2), list(labels)]
            picked_q = q[torch.arange(2), list(labels)]
            expected += probability * .25 * (picked_q - picked_q.mean())[:, None] * picked_g
        mass = torch.stack((1 - p, p), dim=1)
        direct = ((mass * q)[..., None] * gradients).sum(1)
        torch.testing.assert_close(credit.null_factor(2) * direct, expected, rtol=0., atol=1e-15)

    def test_opposite_half_only_with_missing_expert_and_row_roll(self):
        q = torch.arange(16., dtype=torch.float64).reshape(8, 2)
        ids = torch.tensor([[0, 1], [1, 0], [2, 1], [1, 2], [0, 1], [1, 0], [3, 1], [1, 3]])[..., None]
        p = torch.ones_like(q)[..., None]
        prediction = credit.crossfit(q, ids, p, 4)
        for start, end in ((0, 4), (4, 8)):
            send = slice(4, 8) if start == 0 else slice(0, 4)
            source_ids = ids[send, :, 0]
            for shift in (False, True):
                source_q = q[send].roll(2, dims=0) if shift else q[send]
                means = [source_q[source_ids == i].mean() if (source_ids == i).any() else source_q.mean()
                         for i in range(4)]
                expected = torch.stack(means)[ids[start:end, :, 0]]
                actual = credit.crossfit(q, ids, p, 4, shift=shift)
                torch.testing.assert_close(actual[start:end], expected - expected.mean())
        altered = q.clone()
        altered[:4] *= -50
        torch.testing.assert_close(credit.crossfit(altered, ids, p, 4)[:4], prediction[:4], rtol=0., atol=0.)
        self.assertFalse(torch.equal(credit.crossfit(q, ids, p, 4, shift=True), prediction))

    def test_final_gate_and_effective_w2_vjps_match_full_graph(self):
        w2 = torch.tensor([[[.25, .5], [-.5, .75]], [[1., -.25], [.5, .25]],
                           [[.5, -.25], [.75, .5]]], requires_grad=True)
        gate = torch.tensor([[.25, -.5], [.75, .5]], requires_grad=True)
        source = torch.tensor([[[1., 2.]], [[-1., .5]]], requires_grad=True)
        fixed = torch.zeros_like(w2)
        cotangent = torch.tensor([[[.5, -1.]], [[2., .25]]])

        def forward(bank, x, logit_weight, captures):
            _, early = bank.for_loop(8, torch.tensor([0, 1, 1]))
            if captures is not None:
                self.assertIs(credit.isolate_last_w2(8, early, captures), early)
                self.assertFalse(early[2].requires_grad)
            incoming = x + torch.bmm(x, early[2])
            _, last = bank.for_loop(9, torch.tensor([1, 0, 1]))
            if captures is not None:
                native_w2 = last[2]
                last = credit.isolate_last_w2(9, last, captures)
                self.assertEqual(last[2].data_ptr(), native_w2.data_ptr())
                self.assertIs(last[2], captures['w2'])
                self.assertTrue(last[2].is_leaf)
                self.assertFalse(incoming.requires_grad)
            score = (incoming.squeeze(1) @ logit_weight.T).sigmoid()
            probabilities = score / score.sum(dim=-1, keepdim=True)
            mixture = probabilities.diagonal().reshape(2, 1, 1)
            return incoming + mixture * torch.bmm(incoming, last[2]), last[2]

        bank = credit.bank_ops.ExpertBank((fixed, fixed, w2), 10, 'compact', torch.float32)
        expected, native_last = forward(bank, source, gate, None)
        self.assertFalse(native_last.is_leaf)
        expected_grads = torch.autograd.grad(expected, (gate, native_last), cotangent)
        frozen = credit.bank_ops.ExpertBank((fixed, fixed, w2.detach()), 10, 'compact', torch.float32)
        local_gate = gate.detach().requires_grad_(True)
        found, effective_last = forward(frozen, source.detach(), local_gate, {})
        torch.testing.assert_close(found, expected, rtol=0., atol=0.)
        actual_grads = torch.autograd.grad(found, (local_gate, effective_last), cotangent)
        for actual, reference in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0., atol=0.)
            self.assertGreater(actual.norm().item(), 0.)

    def test_prediction_metrics_keep_fixed_denominators(self):
        q = torch.tensor([[1., 3.], [2., 4.], [-1., 1.], [0., 2.]])
        prediction = q - torch.tensor([[2.5], [2.5], [.5], [.5]])
        masks = {name: np.ones((4, 2), dtype=bool) for name in panels.NAMES}
        masks['rare_first'][:] = False
        masks['rare_first'][0, 0] = True
        stats = credit.prediction_stats(q, {'held': prediction}, masks)['held']
        self.assertAlmostEqual(stats['held_correlation'], 1.)
        self.assertEqual(stats['residual_mse'], 0.)
        self.assertEqual(stats['constant_mse'], 1.25)
        self.assertEqual(stats['groups']['rare_first']['count'], 1)
        self.assertEqual(stats['groups']['rare_first']['q_mean'], 1.)
        self.assertEqual(stats['groups']['rare_first']['prediction_mean'], -1.5)


if __name__ == '__main__':
    unittest.main()
