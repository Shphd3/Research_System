import copy
import unittest

import torch
from torch import nn

from rankone import (
    ExtractionScheduler,
    GeometryAdamW,
    RankOneLinear,
    convert_rankone,
    spectral_check,
)


class Holder(nn.Module):
    def __init__(self, weight, mode="fixed_tau"):
        super().__init__()
        self.layer = RankOneLinear(weight, expert_scale_mode=mode)


class FourSettingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(2)

    def test_learnable_scale_extraction_is_continuous_and_updates(self):
        model = Holder(torch.randn(7, 5), "learnable")
        model.layer.expert_mutual_orthogonality = False
        before = model.layer.effective_weight().clone()
        result = spectral_check(model, 1, extraction_mode="batch")
        self.assertTrue(result.changed)
        self.assertIn("layer.expert_scales", result.replacements)
        torch.testing.assert_close(model.layer.effective_weight(), before, rtol=2e-5, atol=2e-5)
        self.assertIsInstance(model.layer.expert_scales, nn.Parameter)
        optimizer = GeometryAdamW(model, 1e-3, step_mode="grouped")
        old = model.layer.expert_scales.detach().clone()
        loss = model.layer(torch.randn(8, 5)).square().mean()
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(old, model.layer.expert_scales))

    def test_learnable_scale_optimizer_expands_and_resumes(self):
        model = Holder(torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0])), "learnable")
        model.layer.tau.fill_(4.0)
        first = spectral_check(model, 1, extraction_mode="batch")
        optimizer = GeometryAdamW(model, 1e-3, step_mode="grouped")
        optimizer.on_extraction(first.replacements)
        x = torch.randn(6, 4)
        model.layer(x).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        second = spectral_check(model, 2, extraction_mode="batch", threshold_multiplier=0.2)
        optimizer.on_extraction(second.replacements)
        self.assertEqual(optimizer.state["layer.expert_scales"]["exp_avg"].shape, (4,))
        clone = copy.deepcopy(model)
        resumed = GeometryAdamW(clone, 1e-3, step_mode="grouped")
        resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for current_model, current_optimizer in [(model, optimizer), (clone, resumed)]:
            current_optimizer.zero_grad()
            current_model.layer(x).square().mean().backward()
            current_optimizer.step()
        for left, right in zip(model.parameters(), clone.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_threshold_four_is_real_and_continuous(self):
        model = Holder(torch.diag(torch.tensor([3.9, 2.0, 1.0])), "fixed_at_extraction")
        model.layer.tau.fill_(1.0)
        first = spectral_check(model, 1, extraction_mode="batch", threshold_multiplier=4.0)
        self.assertFalse(first.changed)
        with torch.no_grad():
            model.layer.residual.copy_(torch.diag(torch.tensor([4.1, 2.0, 1.0])))
        before = model.layer.effective_weight().clone()
        second = spectral_check(model, 2, extraction_mode="batch", threshold_multiplier=4.0)
        self.assertTrue(second.changed)
        self.assertEqual(model.layer.rank, 1)
        self.assertAlmostEqual(float(model.layer.expert_scales[0]), 4.1, places=5)
        self.assertAlmostEqual(second.events[0]["sigma_over_extraction_threshold"], 1.025, places=5)
        torch.testing.assert_close(model.layer.effective_weight(), before, rtol=1e-6, atol=1e-6)

    def test_direction_stability_requires_consecutive_windows(self):
        model = Holder(torch.diag(torch.tensor([4.0, 2.0, 1.0])), "fixed_at_extraction")
        scheduler = ExtractionScheduler({
            "strategy": "direction_stability",
            "direction_stability": {
                "interval_steps": 1,
                "score_threshold": 0.995,
                "required_consecutive_windows": 2,
                "min_spectral_gap_ratio": 1.02,
            },
        }, model)
        self.assertFalse(scheduler.run(model, 1, 1e-6).changed)
        self.assertFalse(scheduler.run(model, 2, 1e-6).changed)
        before = model.layer.effective_weight().clone()
        third = scheduler.run(model, 3, 1e-6)
        self.assertTrue(third.changed)
        self.assertEqual(third.events[0]["reason"], "direction_stability")
        self.assertEqual(third.events[0]["direction_stability_windows"], 2)
        torch.testing.assert_close(model.layer.effective_weight(), before, rtol=1e-6, atol=1e-6)
        clone = ExtractionScheduler(copy.deepcopy(scheduler.cfg), model)
        clone.load_state_dict(scheduler.state_dict())
        self.assertEqual(clone.stability_streak, scheduler.stability_streak)

    def test_ffn_only_scope_leaves_attention_dense(self):
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.mlp = nn.Module()
                for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                    setattr(self.self_attn, name, nn.Linear(4, 4, bias=False))
                for name in ["gate_proj", "up_proj", "down_proj"]:
                    setattr(self.mlp, name, nn.Linear(4, 4, bias=False))

        model = nn.Module()
        model.layers = nn.ModuleList([Layer(), Layer()])
        selected = convert_rankone(
            model, ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), "fixed_tau"
        )
        self.assertEqual(len(selected), 6)
        self.assertIsInstance(model.layers[0].mlp.gate_proj, RankOneLinear)
        self.assertIsInstance(model.layers[0].self_attn.q_proj, nn.Linear)


if __name__ == "__main__":
    unittest.main()
