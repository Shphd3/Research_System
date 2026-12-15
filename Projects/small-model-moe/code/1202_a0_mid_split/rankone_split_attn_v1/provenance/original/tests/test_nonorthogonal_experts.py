import unittest

import torch
import torch.nn as nn

from rankone import GeometryAdamW, RankOneLinear, span_complement


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = RankOneLinear(torch.zeros(6, 6))
        self.layer.expert_mutual_orthogonality = False
        self.layer.tau.fill_(1.0)
        self.layer.u = nn.Parameter(torch.eye(6)[:, :2].clone())
        self.layer.v = nn.Parameter(torch.eye(6)[:, :2].clone())
        residual = torch.randn(6, 6)
        self.layer.residual = nn.Parameter(span_complement(residual, self.layer.u, self.layer.v))


class NonorthogonalExpertTests(unittest.TestCase):
    def test_forward_is_rankone_sum_plus_stored_residual(self):
        model = Tiny()
        x = torch.randn(4, 6)
        expected = torch.nn.functional.linear(
            x, model.layer.u @ model.layer.v.T + model.layer.residual
        )
        torch.testing.assert_close(model.layer(x), expected)

    def test_u1_v2_update_is_not_forced_to_move_second_expert(self):
        model = Tiny()
        before = model.layer.v.detach().clone()
        model.layer.v.grad = torch.zeros_like(model.layer.v)
        model.layer.v.grad[:, 0] = -model.layer.v[:, 1]
        opt = GeometryAdamW(model, lr=1e-3, betas=(0.0, 0.0), eps=1e-12,
                            weight_decay=0.0)
        opt.step()
        self.assertGreater(float((model.layer.v[:, 0] - before[:, 0]).norm()), 5e-4)
        torch.testing.assert_close(model.layer.v[:, 1], before[:, 1])

    def test_optimizer_preserves_unit_columns_and_residual_subspace(self):
        model = Tiny()
        for parameter in model.parameters():
            parameter.grad = torch.randn_like(parameter)
        opt = GeometryAdamW(model, lr=1e-3, betas=(0.0, 0.0), eps=1e-8,
                            weight_decay=0.1, step_mode="grouped")
        opt.step()
        torch.testing.assert_close(
            model.layer.u.norm(dim=0), torch.ones(2), atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            model.layer.v.norm(dim=0), torch.ones(2), atol=1e-6, rtol=1e-6
        )
        self.assertLess(float((model.layer.u.T @ model.layer.residual).abs().max()), 2e-6)
        self.assertLess(float((model.layer.residual @ model.layer.v).abs().max()), 2e-6)


if __name__ == "__main__":
    unittest.main()
