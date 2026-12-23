"""CPU tests for the final-slot intervention and its matched control."""

import unittest
from unittest.mock import patch

import torch

from route import SLOT_MODES, attach
from slot_credit import sample_probes, slot_weights
from test_bias_read import SmallLoop, exact


def native(scores, selection):
    idx = selection.topk(3, dim=1).indices
    mass = scores.gather(1, idx)
    return idx, mass / (mass.sum(dim=1, keepdim=True) + 1e-9)


class SlotCreditTest(unittest.TestCase):
    def test_endpoint_outputs_and_rival_under_ties(self):
        scores = torch.tensor([[.8, .7, .4, .5, .6], [.7, .8, .5, .4, .3]], dtype=torch.float64)
        # Three of the tied experts were already selected. Among the remaining
        # tied rivals, argmax takes the lower index.
        rank = torch.ones_like(scores)
        idx = torch.tensor([[4, 0, 2], [0, 1, 2]])
        base = scores.gather(1, idx)
        base /= base.sum(dim=1, keepdim=True) + 1e-9
        values = torch.tensor([2., 6., -1., 5., 8.], dtype=scores.dtype)
        tokens = torch.tensor([0])
        for t in (0., .3, 1.):
            mixed, rival, extra = slot_weights(scores, rank, idx, base, tokens, scores.new_tensor([t]), credit=False)
            self.assertEqual(rival.tolist(), [1])
            exact(mixed[1], base[1])
            old = (.6 * 8 + .8 * 2 + .4 * -1) / (1.8 + 1e-9)
            new = (.6 * 8 + .8 * 2 + .7 * 6) / (2.1 + 1e-9)
            output = (mixed[0] * values[idx[0]]).sum() + extra[0] * values[rival[0]]
            self.assertAlmostEqual(output.item(), t * old + (1 - t) * new)
            self.assertAlmostEqual((mixed[0].sum() + extra[0]).item(), 1.)

    def test_random_probes_replay_and_forward_match(self):
        scores = torch.linspace(.05, .9, 105).view(21, 5)
        idx, base = native(scores, scores)
        with torch.random.fork_rng(devices=[]):
            state = torch.get_rng_state()
            tokens, t = sample_probes(scores)
            mix = slot_weights(scores, scores, idx, base, tokens, t, credit=False)
            torch.set_rng_state(state)
            repeated, t2 = sample_probes(scores)
            credit = slot_weights(scores, scores, idx, base, repeated, t2, credit=True)
        exact(tokens, repeated)
        exact(t, t2)
        exact(tokens // 4, torch.arange(5))
        self.assertTrue(((t >= 0) & (t < 1)).all())
        for left, right in zip(mix, credit, strict=True):
            exact(left, right)

    def test_gate_credit_matches_independent_signed_derivative(self):
        logits = torch.tensor([[1., .5, .1, -.3]], dtype=torch.float64, requires_grad=True)
        bias = logits.new_tensor([0., 0., .02, .03])
        scores = logits.sigmoid()
        selection = scores + bias
        idx, base = native(scores, selection)
        exact(idx, torch.tensor([[0, 1, 2]]))
        tokens = torch.tensor([0])
        for sign in (1., -1.):
            t = logits.new_tensor([.2], requires_grad=True)
            values = logits.new_tensor([2., 2., 5., -3.]).mul_(sign).requires_grad_()
            gradients = []
            for credit in (False, True):
                w, rival, extra = slot_weights(scores, selection, idx, base, tokens, t, credit=credit)
                loss = (w * values[idx]).sum() + (extra * values[rival]).sum()
                gradients.append(torch.autograd.grad(loss, (logits, t, values), retain_graph=True))
            a, b, c, d = scores.detach()[0]
            y_a, y_b, y_c, y_d = values.detach()
            slope = (a * y_a + b * y_b + c * y_c) / (a + b + c + 1e-9)
            slope -= (a * y_a + b * y_b + d * y_d) / (a + b + d + 1e-9)
            p = (2 * (c + bias[2] - d - bias[3]) / (c + d)).sigmoid()
            direct = slope * p * (1 - p) * 2 / (c + d)
            expected = torch.zeros_like(logits)
            expected[0, 2] = direct * c * (1 - c)
            expected[0, 3] = -direct * d * (1 - d)
            self.assertGreater((sign * slope).item(), 0.)
            torch.testing.assert_close(gradients[1][0] - gradients[0][0], expected)
            for _, found_slope, _ in gradients:
                torch.testing.assert_close(found_slope.squeeze(), slope)
            exact(gradients[0][2], gradients[1][2])

    def test_binding_and_eval_or_no_grad_bypass(self):
        ref = SmallLoop()
        attach(ref, 'defer')
        x = torch.ones(1, 4, 2)
        for mode in SLOT_MODES:
            model = SmallLoop()
            self.assertIsNone(attach(model, mode))
            self.assertEqual((model.ffn.bias_policy, model.ffn.bank_policy, model.ffn.slot_policy), ('defer', 'compact', mode))
            model.load_state_dict(ref.state_dict(), strict=True)
            bad = SmallLoop()
            bad.ffn.route_norm = False
            with self.assertRaisesRegex(ValueError, 'normalized routing'):
                attach(bad, mode)
            with patch('train_qwen3_vs_loop.sample_probes', side_effect=AssertionError('unexpected sampling')):
                rng = torch.get_rng_state()
                for training in (False, True):
                    model.train(training)
                    ref.train(training)
                    with torch.set_grad_enabled(not training):
                        a = model.ffn(x, step_idx=9, return_mask=True, bias_snapshot=model.ffn.snapshot_bias())
                        b = ref.ffn(x, step_idx=9, return_mask=True, bias_snapshot=ref.ffn.snapshot_bias())
                    for left, right in zip(a, b, strict=True):
                        exact(left, right)
                    exact(model.ffn.expert_bias, ref.ffn.expert_bias)
                    exact(model.ffn.usage_ema, ref.ffn.usage_ema)
                exact(torch.get_rng_state(), rng)
                with self.assertRaisesRegex(RuntimeError, 'compact expert bank'):
                    model.ffn(x, step_idx=9, bias_snapshot=model.ffn.snapshot_bias())


if __name__ == '__main__':
    unittest.main()
