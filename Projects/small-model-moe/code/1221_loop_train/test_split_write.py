"""CPU checks for the shared FFN split and its matched controls."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

import joint
from route import SPLIT_MODES, attach
from split_write import SplitWrite, opposed_scale
from test_bias_read import SmallLoop, exact
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


def model_with_shared():
    model = SmallLoop()
    model.shared_stage_map = (0, 0, 0, 0, 1, 1, 1, 2, 2, 2)
    model.ffn = FastGroupedSwiGLUMoE(2, n_routed=4, d_expert=3, top_k=3, max_loops=10,
                                   n_shared=1, d_shared=3, shared_gate=True, n_shared_stages=3,
                                   aux_free=True, route_act='sigmoid')
    return model.eval()


class SplitWriteTest(unittest.TestCase):
    def test_opposed_geometry(self):
        earlier = torch.tensor([[1., 0.], [1., 0.], [0., 0.], [1., 0.], [2., 0.]])
        current = torch.tensor([[2., 0.], [-2., 0.], [3., -2.], [0., 2.], [-1., 2.]])
        scale = opposed_scale(current, earlier)
        exact(scale, torch.tensor([[0.], [2.], [0.], [0.], [.5]]))
        isolated = -scale * earlier
        remainder = current - isolated
        self.assertTrue(((remainder * earlier).sum(dim=-1) >= 0).all())
        exact(current.square().sum(-1), remainder.square().sum(-1) + isolated.square().sum(-1))

    def test_projection_controls_and_initial_equivalence_with_autocast(self):
        base = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            base.weight.copy_(torch.eye(2))
        h7 = torch.tensor([[2., 0.], [0., 1.]])
        h9 = torch.tensor([[-1., 2.], [1., 3.]])
        contrast = torch.tensor([[3., 0.], [-1., 2.]])
        for mode in SPLIT_MODES:
            with self.subTest(mode=mode):
                split = SplitWrite(base.weight, mode)
                ref = h7 if split.needs_reference else None
                for autocast in (False, True):
                    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
                        exact(split(base, h9, ref), base(h9))
                with torch.no_grad():
                    split.weight.add_(contrast)
                expected = {
                    'split_full': h9 + h9 @ contrast.T,
                    'split_fraction': h9 + 0.17583124757333185 * (h9 @ contrast.T),
                    'split_constant': h9 - 0.17135391988854337 * (h7 @ contrast.T),
                    'split_opposed': h9 - torch.tensor([[.5], [0.]]) * (h7 @ contrast.T),
                }
                torch.testing.assert_close(split(base, h9, ref), expected[mode])

    def test_opposed_gradients_and_position_independence(self):
        base = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            base.weight.copy_(torch.eye(2))
        split = SplitWrite(base.weight, 'split_opposed')
        with torch.no_grad():
            split.weight.add_(torch.tensor([[3., 0.], [-1., 2.]]))
        h7 = torch.tensor([[2., 0.], [3., 1.]], requires_grad=True)
        h9 = torch.tensor([[-1., 2.], [1., 2.]], requires_grad=True)
        out = split(base, h9, h7)
        grads = torch.autograd.grad(out[0, 0], (base.weight, split.weight, h7, h9))
        for actual, expected in zip(grads, ([[0., 2.], [0., 0.]], [[-1., 0.], [0., 0.]],
                                            [[0., 3.], [0., 0.]], [[4., 0.], [0., 0.]]), strict=True):
            exact(actual, torch.tensor(expected))
        changed_h7 = torch.stack((h7[0], -7 * h7[1]))
        exact(split(base, h9, changed_h7)[0], out[0])

    def test_real_ffn_dispatch_shared_gate_and_reload(self):
        torch.manual_seed(8)
        parent = model_with_shared()
        x7, x9 = torch.randn(1, 3, 2, requires_grad=True), torch.randn(1, 3, 2)
        for mode in SPLIT_MODES:
            model = deepcopy(parent)
            split = attach(model, mode)
            ffn = model.ffn
            self.assertEqual((ffn.bias_policy, ffn.bank_policy), ('defer', 'compact'))
            reads = ffn.snapshot_bias()
            kwargs = dict(shared_stage_idx=2, return_mask=True)
            first = ffn(x7, step_idx=7, bias_snapshot=reads, return_split_hidden=split.needs_reference, **kwargs)
            for found, want in zip(first[:3], parent.ffn(x7, step_idx=7, **kwargs), strict=True):
                exact(found, want)
            ref = first[-1] if split.needs_reference else None
            if ref is not None:
                exact(ref, F.silu(ffn.sh_w1_list[2](x7.flatten(0, 1))) * ffn.sh_w3_list[2](x7.flatten(0, 1)))
            baseline = parent.ffn(x9, step_idx=9, **kwargs)
            actual = ffn(x9, step_idx=9, bias_snapshot=reads, split_reference=ref, **kwargs)
            for found, want in zip(actual, baseline, strict=True):
                exact(found, want)
            with torch.no_grad():
                split.weight.add_(.25)
            restored = model_with_shared()
            attach(restored, mode)
            restored.load_state_dict(model.state_dict(), strict=True)
            actual, _, mask = ffn(x9, step_idx=9, bias_snapshot=reads, split_reference=ref, **kwargs)
            xf = x9.flatten(0, 1)
            h9 = F.silu(ffn.sh_w1_list[2](xf)) * ffn.sh_w3_list[2](xf)
            base = ffn.sh_w2_list[2]
            change = (split(base, h9, ref) - base(h9)) * ffn.sh_gate[9](xf).sigmoid()
            torch.testing.assert_close(actual, baseline[0] + change.reshape_as(x9))
            exact(mask, baseline[2])
            if mode == 'split_constant':
                grad7, gate_grad = torch.autograd.grad(actual.sum(), (x7, ffn.sh_gate[9].bias))
                self.assertGreater(grad7.norm().item(), 0.)
                self.assertGreater(gate_grad.norm().item(), 0.)
                with self.assertRaisesRegex(ValueError, 'reference'):
                    ffn(x9, step_idx=9, bias_snapshot=reads, **kwargs)
                with self.assertRaisesRegex(ValueError, 'shape'):
                    ffn(x9, step_idx=9, bias_snapshot=reads, split_reference=ref[:1], **kwargs)

    def test_muon_append_keeps_adam_and_original_buffers(self):
        for mode in SPLIT_MODES:
            model = model_with_shared()
            base = model.ffn.sh_w2_list[2].weight
            other = model.ffn.w1
            momentum = torch.full_like(base, .25)
            adam = torch.optim.AdamW([model.ffn.gates[9].weight])
            muon = SimpleNamespace(params=[other, base], bufs=[torch.zeros_like(other), momentum])
            arm = SimpleNamespace(model=model, muon=muon, adam=adam)
            rng = torch.get_rng_state()
            joint.add_router(arm, mode, {}, 32)
            exact(torch.get_rng_state(), rng)
            split = model.ffn.split_write
            self.assertEqual(list(split.state_dict()), ['weight'])
            self.assertEqual(split.weight.dtype, torch.float32)
            self.assertIs(muon.params[0], other)
            self.assertIs(muon.params[1], base)
            self.assertIs(muon.params[-1], split.weight)
            self.assertIs(muon.bufs[1], momentum)
            exact(muon.bufs[-1], momentum)
            exact(split.weight, base)
            self.assertNotEqual(split.weight.data_ptr(), base.data_ptr())
            self.assertNotEqual(muon.bufs[-1].data_ptr(), momentum.data_ptr())
            self.assertEqual(len(adam.param_groups), 1)
            self.assertEqual(len(adam.param_groups[0]['params']), 1)
            self.assertIn(mode, joint.MODES)
            self.assertEqual(set(joint.smoke_probes(arm, mode)), {'gate8', 'expert0_w1', 'gate9', 'split_A', 'split_B'})
            with self.assertRaisesRegex(ValueError, 'already attached'):
                attach(model, 'defer')
            with self.assertRaisesRegex(ValueError, 'already attached'):
                attach(model, mode)
        model = model_with_shared()
        attach(model, 'source_split')
        with self.assertRaisesRegex(ValueError, 'already attached'):
            attach(model, 'split_opposed')


if __name__ == '__main__':
    unittest.main()
