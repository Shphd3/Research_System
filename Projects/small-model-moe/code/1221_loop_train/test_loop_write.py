"""CPU checks for the aligned-position rotation and single-write controls."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from loop_write import accumulate, capture_call, corrected_gradient, key_rotation, matrix_specs, oriented_calls


class LoopWriteTest(unittest.TestCase):
    def test_rotation_geometry_and_nominal_local_loss_invariance(self):
        h = torch.tensor([[1., 1.], [1., 1.], [1., 0.], [1., 0.], [0., 0.]])
        u = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.], [1., 0.]])
        g = torch.ones((5, 1))
        v = torch.tensor([[-1.], [1.], [-1.], [-1.], [-1.]])
        dh, conflict, stats = key_rotation(h, g, u, v)
        torch.testing.assert_close(dh, torch.tensor([[-.5, .5], [-.5, .5], [0., 0.], [0., 0.], [0., 0.]]))
        torch.testing.assert_close(conflict, torch.tensor([True, False, True, False, False]))
        torch.testing.assert_close(stats, torch.tensor([3., 2., 2., 1.5, 1.], dtype=torch.float64))
        for i in range(len(h)):
            change = g[i, :, None] @ dh[i, None, :]
            torch.testing.assert_close(change @ h[i], torch.zeros(1))
        u[1] = torch.tensor([9., 7.])
        changed, _, _ = key_rotation(h, g, u, v)
        torch.testing.assert_close(changed[[0, 2, 3, 4]], dh[[0, 2, 3, 4]])

    def test_call_references_and_arm_signs(self):
        h = torch.tensor([[1., 1.]])
        u = torch.tensor([[1., 0.]])
        one = torch.ones(1, 1)
        calls = [(h, one), (u, -one), (u, -one)]
        late, ref = oriented_calls(calls, 'late')
        self.assertEqual(len(late), 2)
        self.assertIs(ref, calls[-1])
        early, ref = oriented_calls(calls, 'early')
        self.assertEqual(len(early), 2)
        self.assertIs(ref, calls[0])
        reconstructed = torch.zeros(1, 2)
        corrections = {name: torch.zeros_like(reconstructed) for name in ('late', 'early', 'always')}
        stats = {name: torch.zeros(5, dtype=torch.float64) for name in ('late', 'early')}
        accumulate(calls, reconstructed, corrections, stats)
        torch.testing.assert_close(reconstructed, torch.tensor([[-1., 1.]]))
        torch.testing.assert_close(corrections['late'], torch.tensor([[-.5, .5]]))
        torch.testing.assert_close(corrections['early'], torch.tensor([[0., 1.]]))
        torch.testing.assert_close(corrections['always'], corrections['late'])
        torch.testing.assert_close(corrected_gradient('reverse', 'attn', reconstructed, corrections),
                                   reconstructed - corrections['late'])
        self.assertIs(corrected_gradient('late_ffn', 'attn', reconstructed, corrections), reconstructed)
        torch.testing.assert_close(corrected_gradient('late_ffn', 'ffn', reconstructed, corrections),
                                   reconstructed + corrections['late'])

    def test_negative_key_overlap_with_positive_gradient_overlap(self):
        h, u, g, v = torch.tensor([[2., 0.], [-1., 2.], [2., -1.], [1., 1.]], dtype=torch.float64)
        dh, conflict, _ = key_rotation(h[None], g[None], u[None], v[None])
        torch.testing.assert_close(conflict, torch.tensor([True]))
        original = torch.outer(g, h)
        rotated = torch.outer(g, h + dh[0])
        torch.testing.assert_close(rotated @ h, original @ h)
        torch.testing.assert_close(v.dot(rotated @ u), v.dot(original @ u) / 5.)

    def test_stage_layout_counts_and_identity(self):
        def layers():
            return [nn.Linear(2, 2, bias=False) for _ in range(3)]

        model = SimpleNamespace(body_layer_map=[0] * 3 + [1] * 3 + [2] * 3,
                                shared_stage_map=[0] * 4 + [1] * 3 + [2] * 3,
                                body_wq=layers(), body_wo=layers(),
                                ffn=SimpleNamespace(sh_w1_list=layers(), sh_w3_list=layers(), sh_w2_list=layers()))
        found = {m.name: m for m in matrix_specs(model)}
        self.assertEqual(len(found), 15)
        self.assertEqual(found['body_wq.0'].loops, (1, 2, 3))
        self.assertEqual(found['ffn.sh_w2_list.0'].loops, (0, 1, 2, 3))
        self.assertEqual(found['ffn.sh_w1_list.1'].loops, (4, 5, 6))
        self.assertEqual(found['body_wo.2'].loops, (7, 8, 9))
        self.assertIs(found['body_wo.2'].layer, model.body_wo[2])

    def test_hooks_match_gradients_to_forward_calls(self):
        layer = nn.Linear(2, 2, bias=False)
        x = torch.tensor([[[1.001, 2.], [3., 4.]]])
        records = []
        with layer.register_forward_hook(capture_call(records)):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                first, last = layer(x), layer(2 * x)
            (3 * last.float().sum() - 2 * first.float().sum()).backward()
        self.assertEqual(len(records), 2)
        torch.testing.assert_close(records[0][0], x.flatten(0, 1).bfloat16())
        torch.testing.assert_close(records[1][0], (2 * x).flatten(0, 1).bfloat16())
        torch.testing.assert_close(records[0][1], torch.full((2, 2), -2., dtype=torch.bfloat16))
        torch.testing.assert_close(records[1][1], torch.full((2, 2), 3., dtype=torch.bfloat16))
        self.assertFalse(layer._forward_hooks)


if __name__ == '__main__':
    unittest.main()
