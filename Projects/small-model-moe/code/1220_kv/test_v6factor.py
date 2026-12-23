import unittest
from unittest.mock import patch

import torch

from v6factor import check_controls, factor_forward, fused_candidate
from v6score import V6_WRITES, forward_policy
from model import build_model, model_config


class V6FactorTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=17, seq=6, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [6, 5, 4, 3, 2]])

    @torch.inference_mode()
    def test_native_and_old_controls(self):
        check_controls(self.net, self.ids)
        for write in (4, 6):
            skipped = V6_WRITES.replace(str(write), '')
            for mode, policy in (('K_oo', (skipped, V6_WRITES)), ('F_old', (V6_WRITES, skipped))):
                with self.subTest(write=write, mode=mode):
                    expected = forward_policy(self.net, self.ids, policy)
                    actual = factor_forward(self.net, self.ids, write, mode)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_l6_old_input_projection_is_identical_within_group(self):
        old = factor_forward(self.net, self.ids, 6, 'K_oo')
        current = factor_forward(self.net, self.ids, 6, 'K_on')
        torch.testing.assert_close(current, old, rtol=0, atol=0)

    def test_fusion_increment_identity_and_source_replacements(self):
        raw = tuple(torch.tensor([[[[value, -value]]]]) for value in (1., 2., 4., 8., 16.))
        old_gates = (0.125, 0.125, 0.25, 0.5)
        gates = torch.tensor([[[[0.25, 0.125, 0.125, 0.25, 0.25]]]])
        previous = sum(prob * slot for prob, slot in zip(old_gates, raw[:-1], strict=True))
        fused = sum(gates[..., i:i + 1] * slot for i, slot in enumerate(raw))
        old_input = torch.tensor([[[[32., -32.]]]])
        before = tuple(slot.clone() for slot in raw)

        def candidate(mode):
            return fused_candidate(mode, previous, fused, raw, gates, old_input)

        latest_prob = gates[..., -1:]
        insertion = latest_prob * (raw[-1] - previous)
        reweight = sum((gates[..., i:i + 1] - (1 - latest_prob) * prob) * raw[i]
                       for i, prob in enumerate(old_gates))
        torch.testing.assert_close(candidate('F_insert') - previous, insertion, rtol=0, atol=0)
        torch.testing.assert_close(candidate('F_reweight') - previous, reweight, rtol=0, atol=0)
        torch.testing.assert_close(previous + insertion + reweight, fused, rtol=0, atol=0)
        torch.testing.assert_close(candidate('F_two'), (raw[0] + raw[-1]) / 2, rtol=0, atol=0)
        for mode, index, value in (('F_input', 4, old_input), ('F_swap4', 3, raw[2])):
            expected = sum(gates[..., i:i + 1] * (value if i == index else slot)
                           for i, slot in enumerate(raw))
            torch.testing.assert_close(candidate(mode), expected, rtol=0, atol=0)
        for slot, saved in zip(raw, before, strict=True):
            torch.testing.assert_close(slot, saved, rtol=0, atol=0)

    @torch.inference_mode()
    def test_hooks_restored_on_return_and_failure(self):
        net = self.net
        original = net._proj_kv

        def original_fusion(loop, v0, raw_slots, gates, fused):
            return fused

        net.fusion_transform = original_fusion
        baseline = net(self.ids)
        for mode in ('K_on', 'F_input', 'F_two'):
            factor_forward(net, self.ids, 4, mode)
            self.assertEqual(net._proj_kv, original)
            self.assertIs(net.fusion_transform, original_fusion)
        torch.testing.assert_close(net(self.ids), baseline, rtol=0, atol=0)

        def fail(*args):
            raise RuntimeError('forward failed')

        with patch.object(net, '_proj_kv', new=fail):
            with self.assertRaisesRegex(RuntimeError, 'forward failed'):
                factor_forward(net, self.ids, 4, 'F_input')
            self.assertIs(net._proj_kv, fail)
            self.assertIs(net.fusion_transform, original_fusion)


if __name__ == '__main__':
    unittest.main()
