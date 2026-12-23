"""CPU checks for X196 loss components, shared axes and partial VJPs."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

import credit_axis as axis
import credit_null as credit
import frequency_parts as frequency
import panels


class CreditAxisTest(unittest.TestCase):
    def test_local_cotangents_match_autograd_and_reconstruct(self):
        z = torch.tensor([[[.25, -.5], [1., .5], [-.5, .25], [8., 8.]]], requires_grad=True)
        w = torch.tensor([1., .75])
        eps = 1e-5
        head = torch.tensor([[1., 0.], [0., 1.], [-.5, .25], [.5, -1.], [0., -.5]])
        ids, _ = frequency.prepare_groups(np.arange(5), 'cpu')
        gold = torch.tensor([[0, 2, 4]])
        scores = F.linear(w * z * (z.square().mean(-1, keepdim=True) + eps).rsqrt(), head)
        # This gap underflows the gold group's global mass. Its local softmax is still defined.
        scores = scores + torch.tensor([0., -200., -201., -202., -203.])
        parts, ce = axis.local_gradients(scores.detach(), z.detach(), gold, head, w, eps, ids)
        # Keep the same rounded scores and evaluate the reference losses in FP64.
        valid = scores[:, :-1].double()
        within = torch.stack([torch.logsumexp(valid[0, i, members], dim=0) - valid[0, i, y]
                              for i, (y, members) in enumerate(zip(gold[0], ([0], [1, 2], [3, 4]), strict=True))]).sum()
        whole = F.cross_entropy(valid.flatten(0, 1), gold.flatten(), reduction='sum')
        torch.testing.assert_close(torch.tensor(ce, dtype=whole.dtype), whole.detach())
        for name, loss in zip(axis.COMPONENTS, (whole, whole - within, within), strict=True):
            expected, = torch.autograd.grad(loss, z, retain_graph=True)
            torch.testing.assert_close(parts[name], expected[:, :-1], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(parts['g'], parts['b'] + parts['h'])
        torch.testing.assert_close(parts['h'][0, 0], torch.zeros(2))

    def test_projection_signs_row_shift_and_panel_conditioning(self):
        s = torch.zeros(8, 3, 2)
        s[0, 0, 0], s[0, 1, 1], s[4, 0, 1] = 2., 4., -3.
        g = torch.tensor([2., -1.]).expand(8, 2, 2)
        b = torch.tensor([3., 1.]).expand_as(g)
        probes, directions = axis.axis_probes(dict(g=g, b=b, h=g - b), s)
        torch.testing.assert_close(probes['Pg'], probes['Pb'] + probes['Ph'])
        torch.testing.assert_close(probes['Pg'][0, 0], torch.tensor([2., 0.]))
        torch.testing.assert_close(probes['Pshift_g'][0, 0], torch.tensor([0., -1.]))
        torch.testing.assert_close(probes['Pshift_g'][0, 1], torch.zeros(2))
        self.assertEqual(float(directions['shifted']['g'][0, 0]), 1.)
        self.assertEqual(float(directions['aligned']['g'][0, 1]), -1.)
        mask = np.zeros((8, 2), dtype=bool)
        masks = {name: mask.copy() for name in panels.NAMES}
        masks['all'][:] = True
        masks['rare_first'][0, 0] = True
        masks['rare_repeat'][0, 1] = True
        report = axis.direction_summary(directions, masks)
        self.assertEqual(report['aligned']['all']['count'], 16)
        self.assertEqual(report['aligned']['rare_first']['means'], dict(g=2., b=3., h=-1.))
        self.assertEqual(report['aligned']['rare_repeat']['means']['g'], -1.)
        self.assertEqual(report['shifted']['rare_first']['means']['g'], 1.)
        self.assertIsNone(report['aligned']['common']['means']['g'])
        totals = axis.total_directions([dict(directions=report)] * 2)
        self.assertEqual(totals['shifted']['rare_first']['count'], 2)
        self.assertEqual(totals['aligned']['rare_repeat']['means']['g'], -1.)

    def test_isolated_vjps_match_full_graph_partials_and_report_reconstruction(self):
        upstream = torch.tensor([[[1., 2.], [-2., 1.], [3., -1.]]], requires_grad=True)
        full_w2 = torch.tensor([[.5, .25], [-.75, 1.]], requires_grad=True)
        gate = torch.tensor([[.5], [-.5]], requires_grad=True)
        x = upstream + upstream @ full_w2
        effective = full_w2 * 1.

        def residual(hidden, w2):
            return hidden + (hidden @ w2) * (hidden @ gate).sigmoid()

        full_z = residual(x, effective)
        captures = {}
        early_weights = (full_w2, full_w2, effective)
        self.assertIs(credit.isolate_last_w2(8, early_weights, captures), early_weights)
        _, _, leaf = credit.isolate_last_w2(9, early_weights, captures)
        self.assertIs(leaf, captures['w2'])
        self.assertTrue(leaf.is_leaf)
        local_z = residual(x.detach(), leaf)
        torch.testing.assert_close(local_z, full_z)
        g = torch.tensor([[[1., 2.], [3., -1.]]])
        b = torch.tensor([[[.25, .75], [1., .5]]])
        s = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
        probes, _ = axis.axis_probes(dict(g=g, b=b, h=g - b), s)
        actual = axis.isolated_vjps(local_z, (gate, leaf), probes)
        for name, value in probes.items():
            padded = F.pad(value / 130944, (0, 0, 0, 1))
            expected = torch.autograd.grad(full_z, (gate, effective), padded, retain_graph=True)
            for vectors, grad in zip(actual.values(), expected, strict=True):
                torch.testing.assert_close(vectors[name], grad, rtol=0., atol=0.)
        for by_probe in actual.values():
            report = axis.vjp_stats(by_probe)
            self.assertGreater(report['norms']['g'], 0.)
            self.assertLess(report['g_reconstruction_relative'], 1e-6)
            self.assertLess(report['pg_reconstruction_relative'], 1e-6)

    def test_vjp_diagnostics_keep_signs_and_undefined_denominators(self):
        direction = torch.tensor([1., 0.])
        zero = torch.zeros_like(direction)
        vectors = dict(g=direction, b=-direction, h=2 * direction, Pg=direction,
                       Pb=-direction, Ph=2 * direction, Pshift_g=zero)
        report = axis.vjp_stats(vectors)
        self.assertEqual(report['pg_cosines'], dict(g=1., b=-1., h=1.))
        self.assertEqual(report['pg_over_g'], 1.)
        self.assertEqual(report['pshift_g_over_g'], 0.)
        self.assertEqual(report['pg_reconstruction_relative'], 0.)
        self.assertIsNone(axis.vjp_stats(dict.fromkeys(axis.PROBES, zero))['pg_over_g'])


if __name__ == '__main__':
    unittest.main()
