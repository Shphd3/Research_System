import unittest

import numpy as np
import torch

from context_swap import capture_path, donor_input, interventions, replace_forward, score_panel
from model import build_model, model_config


class ContextSwapTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=12, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(182)
            self.net = build_model('v6', cfg).eval()
            with torch.no_grad():
                self.net.slot_gates[-1].weight.normal_(std=0.25)
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9],
                                 [1, 9, 8, 7, 6, 5, 4, 3, 2],
                                 [1, 3, 4, 5, 6, 8, 7, 2, 9]])
        self.donors = self.ids.flip(0).clone()
        self.donors[1, 1:6] = torch.tensor([12, 13, 14, 15, 16])
        self.start, self.width = 4, 2

    def test_donor_uses_original_positions_and_never_changes_the_suffix(self):
        for gap, end in ((0, 4), (2, 2), (128, 1), ('other', 6)):
            with self.subTest(gap=gap):
                ids = donor_input(self.ids, self.donors, self.start, self.width, gap)
                self.assertTrue(torch.equal(ids[:, :1], self.ids[:, :1]))
                self.assertTrue(torch.equal(ids[:, 1:end], self.donors[:, 1:end]))
                self.assertTrue(torch.equal(ids[:, end:], self.ids[:, end:]))

    @torch.inference_mode()
    def test_self_replay_is_exact_and_restores_attention_and_fusion(self):
        net = self.net

        def original_attention(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        def original_fusion(loop, v0, raw, gates, fused):
            return fused

        net.attention_transform = original_attention
        net.fusion_transform = original_fusion
        expected = net(self.ids)
        logits, host = capture_path(net, self.ids, self.start, self.width)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        self.assertEqual(host[6]['K'].shape, (3, 2, 2, 8))
        self.assertEqual(host[6]['gates'].shape, (3, 2, 2, 5))
        for _, write, side, value in interventions(host, {0: host, 128: host, 'other': host}, (0, 128)):
            actual = replace_forward(net, self.ids, write, side, self.start, value)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIs(net.attention_transform, original_attention)
        self.assertIs(net.fusion_transform, original_fusion)

    @torch.inference_mode()
    def test_gates_and_values_use_the_opposite_trajectory_without_editing_raw_slots(self):
        net = self.net
        _, host = capture_path(net, self.ids, self.start, self.width)
        changed = donor_input(self.ids, self.donors, self.start, self.width, 0)
        _, donor = capture_path(net, changed, self.start, self.width)
        arms = {name: value for name, _, _, value in interventions(host, {0: donor, 'other': donor}, (0,))}
        self.assertFalse(torch.equal(donor[6]['gates'], host[6]['gates']))
        for name, gates, raw in (('g0_G6', donor[6]['gates'], host[6]['raw']),
                                 ('g0_V6all', host[6]['gates'], donor[6]['raw'])):
            expected = sum(gates[..., idx:idx + 1] * value for idx, value in enumerate(raw))
            torch.testing.assert_close(arms[name], expected, rtol=0, atol=0)
            seen = []

            def observe(loop, v0, slots, gate, fused):
                if loop == 6:
                    for original, slot in zip(host[6]['raw'], slots, strict=True):
                        torch.testing.assert_close(slot[:, :, 4:6], original, rtol=0, atol=0)
                    seen.append(loop)
                return fused

            net.fusion_transform = observe
            actual = replace_forward(net, self.ids, 6, 'F', self.start, arms[name])
            self.assertEqual(seen, [6])
            self.assertIs(net.fusion_transform, observe)
            net.fusion_transform = None
            baseline = net(self.ids)
            torch.testing.assert_close(actual[:, :self.start], baseline[:, :self.start], rtol=0, atol=0)

        def observe_l4(loop, v0, slots, gate, fused):
            if loop == 6:
                torch.testing.assert_close(slots[3][:, :, 4:6], host[6]['raw'][3], rtol=0, atol=0)
            return fused

        net.fusion_transform = observe_l4
        replace_forward(net, self.ids, 4, 'F', self.start, donor[4]['F'])
        self.assertIs(net.fusion_transform, observe_l4)

    def test_panel_keeps_teacher_forcing_fields_and_tail_batch(self):
        rows, donors = self.ids.numpy(), self.donors.numpy()
        buckets = np.arange(19) % 3
        result = score_panel(self.net, rows, donors, buckets, gaps=(0, 128), start=4, width=2,
                             batch=2, device='cpu')
        self.assertEqual(tuple(result)[:7], ('names', 'targets', 'bucket', 'nll', 'kl', 'hit', 'flip'))
        self.assertEqual(result['names'].tolist(), ['native', 'g0_K4', 'g0_F4', 'g0_K6', 'g0_F6', 'g0_G6',
                         'g0_V6all', 'g128_K4', 'g128_F4', 'g128_K6', 'g128_F6', 'g128_G6', 'g128_V6all',
                         'other_K4', 'other_F4', 'other_K6', 'other_F6'])
        self.assertEqual(result['nll'].shape, (17, 3, 8))
        self.assertEqual(result['source_delta_sq'].shape, (3, 2, 4, 2))
        self.assertEqual(result['source_energy_sq'].shape, (3, 2, 4, 2))
        np.testing.assert_array_equal(result['targets'], rows[:, 1:])
        np.testing.assert_array_equal(result['bucket'], buckets[rows[:, 1:]])
        np.testing.assert_array_equal(result['prefix_max_abs'], np.zeros((17, 3)))
        np.testing.assert_array_equal(result['prefix_sum_abs'], np.zeros((17, 3)))
        np.testing.assert_array_equal(result['v0_max_abs'], np.zeros((3, 2, 2)))
        np.testing.assert_array_equal(result['source_delta_sq'][:, 1], 0)
        self.assertTrue((result['source_delta_sq'][:, 0] > 0).any())
        self.assertIsNone(self.net.attention_transform)
        self.assertIsNone(self.net.fusion_transform)


if __name__ == '__main__':
    unittest.main()
