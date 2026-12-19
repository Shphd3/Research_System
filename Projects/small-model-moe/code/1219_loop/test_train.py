"""Small CPU tests for model contracts and the training data path."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from model import build_model, causal_mask, model_config
from train import BASE_LR, learning_rate, save_exclusive, split_batch, train_rows


def tiny_v6():
    return {**model_config("v6"), "vocab": 17, "seq": 8, "d_model": 8, "n_heads": 2,
            "n_kv_heads": 1, "head_dim": 4, "n_routed": 4, "d_expert": 8,
            "d_shared": 4, "og_rank": 2, "swa_window": 2}


class TrainTests(unittest.TestCase):
    def test_dense_controls_share_starting_values_and_have_distinct_stack_blocks(self):
        cfg = {**model_config("loop"), "vocab": 17, "seq": 8, "d_model": 8,
               "n_heads": 2, "head_dim": 4, "d_ff": 12}
        torch.manual_seed(41)
        loop = build_model("loop", cfg)
        torch.manual_seed(41)
        stack = build_model("stack", cfg)
        torch.testing.assert_close(loop.emb.weight, stack.emb.weight, rtol=0, atol=0)
        for name, value in loop.blocks[0].state_dict().items():
            torch.testing.assert_close(value, stack.blocks[0].state_dict()[name], rtol=0, atol=0)
        self.assertEqual(len(loop.blocks), 1)
        self.assertEqual(len(stack.blocks), 6)
        self.assertFalse(torch.equal(stack.blocks[0].wq.weight, stack.blocks[1].wq.weight))
        self.assertIs(stack.emb.weight, stack.head.weight)
        calls = []

        def attend(layer, q, k, v, mask, window, native):
            calls.append((layer, mask, window))
            return native(q, k, v, mask)

        loop.attention_transform = attend
        self.assertEqual(loop(torch.tensor([[1, 2, 3]])).shape, (1, 3, 17))
        self.assertEqual(calls, [(layer, None, None) for layer in range(6)])

    def test_v6_arms_share_entire_state_and_refresh_at_the_declared_rounds(self):
        cfg = tiny_v6()
        reference = None
        ids = torch.tensor([[1, 2, 3]])
        for arm, expected in (("v6", [1, 2, 4, 6]), ("latest", [1, 2, 4, 6]),
                              ("full", list(range(1, 10)))):
            torch.manual_seed(19)
            net = build_model(arm, cfg).eval()
            if reference is None:
                reference = {key: value.clone() for key, value in net.state_dict().items()}
            self.assertEqual(reference.keys(), net.state_dict().keys())
            for key, value in net.state_dict().items():
                torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
            refreshed, attended = [], []

            def fusion(layer, v0, slots, gates, fused):
                refreshed.append(layer)
                self.assertIs(v0, slots[0])
                if arm == "v6":
                    self.assertEqual(gates.shape[-1], len(slots))
                    torch.testing.assert_close(fused, torch.stack(slots).mean(0))
                else:
                    self.assertIsNone(gates)
                    self.assertIs(fused, slots[-1])
                return fused

            def attend(layer, q, k, v, mask, window, native):
                attended.append(layer)
                self.assertEqual((q.shape[1], k.shape[1]), (2, 1))
                self.assertEqual(v.shape[-1], 4 if layer == 0 else 8)
                self.assertEqual(window, 2 if layer in cfg["swa_loops"] else None)
                return native(q, k, v, mask)

            net.attention_transform, net.fusion_transform = attend, fusion
            with torch.inference_mode():
                self.assertTrue(torch.isfinite(net(ids)).all())
            self.assertEqual(refreshed, expected)
            self.assertEqual(attended, list(range(10)))
            torch.testing.assert_close(net.ffn.expert_bias, reference["ffn.expert_bias"], rtol=0, atol=0)
            torch.testing.assert_close(net.ffn.usage_ema, reference["ffn.usage_ema"], rtol=0, atol=0)

    def test_v6_backward_and_auxfree_update(self):
        torch.manual_seed(12)
        net = build_model("v6", tiny_v6()).train()
        ids = torch.tensor([[1, 2, 3]])
        loss = torch.nn.functional.cross_entropy(net(ids).flatten(0, 1), torch.tensor([2, 3, 4]))
        loss.backward()
        self.assertTrue(torch.isfinite(net.ffn.w1.grad).all())
        self.assertTrue(torch.isfinite(net.slot_gates[0].weight.grad).all())
        self.assertFalse(torch.equal(net.ffn.usage_ema, torch.full((4,), 0.25)))
        self.assertAlmostEqual(float(net.ffn.expert_bias.mean()), 0.0, places=7)

    def test_window_schedule_and_fixed_training_rows(self):
        expected = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=torch.bool)
        torch.testing.assert_close(causal_mask(3, "cpu", 2), expected)
        rows = np.arange(20, dtype=np.uint16).reshape(4, 5)
        x, y = split_batch(train_rows(rows, 2, 2), "cpu")
        torch.testing.assert_close(x, torch.tensor([[10, 11, 12, 13], [15, 16, 17, 18]]))
        torch.testing.assert_close(y, torch.tensor([[11, 12, 13, 14], [16, 17, 18, 19]]))
        with self.assertRaises(ValueError):
            train_rows(rows, 3, 2)
        self.assertAlmostEqual(learning_rate(1, 100, 5), BASE_LR / 5)
        self.assertAlmostEqual(learning_rate(5, 100, 5), BASE_LR)
        self.assertAlmostEqual(learning_rate(100, 100, 5), BASE_LR / 10)

    def test_checkpoint_publish_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step_000001.pt"
            save_exclusive(path, {"step": 1, "model": {"weight": torch.ones(2)}})
            with self.assertRaises(FileExistsError):
                save_exclusive(path, {"step": 2})
            state = torch.load(path, weights_only=True)
            self.assertEqual(state["step"], 1)
            torch.testing.assert_close(state["model"]["weight"], torch.ones(2))


if __name__ == "__main__":
    unittest.main()
