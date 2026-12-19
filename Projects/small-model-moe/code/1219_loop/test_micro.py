"""CPU checks for the d64 controls and the endpoint fusion restriction."""

import unittest

import torch

import model
from micro import ARMS, build_model, keep_end_sources, model_config


class MicroTests(unittest.TestCase):
    def test_masks_only_middle_logits_of_each_kv_head(self):
        logits = torch.tensor([[[1., 100., 3., -4., 200., -2.]]])
        masked = keep_end_sources(logits, kv_heads=2).view(1, 1, 2, 3)
        torch.testing.assert_close(masked[..., 0], torch.tensor([[[1., -4.]]]), rtol=0, atol=0)
        torch.testing.assert_close(masked[..., -1], torch.tensor([[[3., -2.]]]), rtol=0, atol=0)
        self.assertTrue(torch.isneginf(masked[..., 1]).all())
        torch.testing.assert_close(masked.softmax(-1)[..., 1], torch.zeros((1, 1, 2)), rtol=0, atol=0)
        two_sources = torch.zeros((1, 1, 4))
        self.assertIs(keep_end_sources(two_sources, kv_heads=2), two_sources)

    def test_ends_fuses_first_and_latest_and_preserves_raw_v0_read(self):
        cfg = {**model_config("ends"), "vocab": 17, "seq": 4}
        net = build_model("ends", cfg).eval()
        refreshes = []
        entry_values = []

        def inspect_fusion(loop, v0, slots, gates, fused):
            refreshes.append(loop)
            self.assertIs(slots[0], v0)
            torch.testing.assert_close(gates[..., 1:-1], torch.zeros_like(gates[..., 1:-1]))
            torch.testing.assert_close(gates[..., 0], torch.full_like(gates[..., 0], 0.5))
            torch.testing.assert_close(gates[..., -1], torch.full_like(gates[..., -1], 0.5))
            torch.testing.assert_close(fused, 0.5 * slots[0] + 0.5 * slots[-1])
            return fused

        def inspect_attention(loop, q, k, values, mask, _window, native):
            if loop == 0:
                entry_values.append(values)
            else:
                torch.testing.assert_close(values[..., :net.dh], entry_values[0], rtol=0, atol=0)
            return native(q, k, values, mask)

        net.fusion_transform = inspect_fusion
        net.attention_transform = inspect_attention
        with torch.inference_mode():
            logits = net(torch.tensor([[1, 2, 3]]))
        self.assertEqual(logits.shape, (1, 3, 17))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(refreshes, list(cfg["kv_refresh_loops"]))

    def test_all_arms_share_config_parameter_layout_and_initial_state(self):
        expected = {**model.model_config("v6"), "d_model": 64, "n_heads": 4, "n_kv_heads": 2,
                    "head_dim": 16, "n_routed": 8, "d_expert": 96, "top_k": 3,
                    "d_shared": 48, "og_rank": 8}
        torch.manual_seed(1213)
        base = build_model("v6")
        reference = base.state_dict()
        parameters = list(dict(base.named_parameters()))
        rng_after_init = torch.get_rng_state()
        for arm in ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(model_config(arm), expected)
                torch.manual_seed(1213)
                net = build_model(arm)
                state = net.state_dict()
                self.assertEqual(list(state), list(reference))
                self.assertEqual(list(dict(net.named_parameters())), parameters)
                for key, value in state.items():
                    torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
                torch.testing.assert_close(torch.get_rng_state(), rng_after_init, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
