"""CPU checks for E182 source controls and real FFN dispatch."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from route import SOURCE_MODES, attach
from source_gate import SourceGate, source_controls
from test_bias_read import SmallLoop, exact
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


def model_with_shared():
    net = SmallLoop()
    net.ffn = FastGroupedSwiGLUMoE(2, n_routed=4, d_expert=3, top_k=3, max_loops=10,
                                   n_shared=1, shared_gate=True, aux_free=True, route_act='sigmoid')
    return net


def naive(ffn, x, delta, step, reads):
    stage = step - 8
    control = ffn.source_gate
    outputs, masks = [], []
    for token, change in zip(x.flatten(0, 1), delta.flatten(0, 1), strict=True):
        scores = ffn.gates[step](token).sigmoid()
        ids = (scores + reads[step]).topk(3).indices
        weights = scores[ids]
        weights = weights / (weights.sum() + 1e-9)
        values = []
        for expert in ids:
            r = control.A[stage, expert]
            if control.B is not None:
                r = r + torch.dot(control.B[stage, expert], change)
            values.append(r.tanh())
        mean = sum(w * r for w, r in zip(weights, values, strict=True)) / weights.sum()
        routed = []
        for expert, w, r in zip(ids, weights, values, strict=True):
            y = token + (mean if control.mode == 'source_tied' else r - mean) * change
            hidden = F.silu(y @ ffn.w1[expert]) * (y @ ffn.w3[expert])
            routed.append(w * (hidden @ ffn.w2[expert]))
        shared = ffn.sh_w2(F.silu(ffn.sh_w1(token)) * ffn.sh_w3(token))
        outputs.append(sum(routed) + shared * ffn.sh_gate[step](token).sigmoid())
        masks.append(torch.zeros_like(scores).scatter_(0, ids, 1.))
    return torch.stack(outputs).reshape_as(x), torch.stack(masks)


class SourceGateTest(unittest.TestCase):
    def test_controls_and_gradient_with_unequal_weights(self):
        r = torch.tensor([[.2, -.3, .8]], requires_grad=True)
        w = torch.tensor([[2., 3., 5.]], requires_grad=True)
        g = torch.tensor([[1., -.5, 2.]])
        mean = (r * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        split = source_controls(r, w, tied=False)
        tied = source_controls(r, w, tied=True)
        torch.testing.assert_close((w * split).sum(dim=-1), torch.zeros(1), atol=2e-7, rtol=0.)
        torch.testing.assert_close(tied, mean.expand_as(r))
        dr, dw = torch.autograd.grad((split * w * g).sum(), (r, w))
        avg_g = (w * g).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        torch.testing.assert_close(dr, w * (g - avg_g))
        self.assertGreater(dw.abs().sum().item(), 0.)
        order = torch.tensor([2, 0, 1])
        torch.testing.assert_close(source_controls(r[:, order], w[:, order], tied=False), split[:, order])
        self.assertTrue(source_controls(r, torch.zeros_like(w), tied=True).eq(0).all())

    def test_expert_permutation_and_static_scores(self):
        change = torch.tensor([[.5, -1.], [2., .25]])
        idx = torch.tensor([[0, 2, 3], [3, 0, 1]])
        w = torch.tensor([[.2, .3, .5], [.4, .3, .3]])
        order = torch.tensor([2, 0, 3, 1])
        for mode in SOURCE_MODES:
            gate = SourceGate(2, 4, mode)
            with torch.no_grad():
                gate.A[1].copy_(torch.tensor([.3, -.1, .8, -.5]))
                if gate.B is not None:
                    gate.B[1].copy_(torch.arange(8).reshape(4, 2) / 10)
                permuted = deepcopy(gate)
                permuted.A.copy_(gate.A[:, order])
                if gate.B is not None:
                    permuted.B.copy_(gate.B[:, order])
            q = gate(change, idx, w, 9)
            torch.testing.assert_close(permuted(change, order.argsort()[idx], w, 9), q)
            if mode == 'source_static':
                exact(gate(7 * change, idx, w, 9), q)

    def test_zero_initialization_and_first_gradients_in_real_ffn(self):
        torch.manual_seed(182)
        parent = model_with_shared()
        ref = deepcopy(parent)
        attach(ref, 'defer')
        x = torch.randn(2, 3, 2)
        delta = torch.randn_like(x)
        upstream = torch.randn_like(x)
        for mode in SOURCE_MODES:
            net = deepcopy(parent)
            control = attach(net, mode)
            base = deepcopy(ref)
            reads = net.ffn.snapshot_bias()
            ref_reads = base.ffn.snapshot_bias()
            terms = []
            for step in (8, 9):
                out = net.ffn(x, step_idx=step, return_mask=True, bias_snapshot=reads, source_delta=delta)
                want = base.ffn(x, step_idx=step, return_mask=True, bias_snapshot=ref_reads)
                for actual, expected in zip(out, want, strict=True):
                    exact(actual, expected)
                terms.append((out[0] * upstream).sum())
            sum(terms).backward()
            for parameter in control.parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertTrue((parameter.grad.flatten(1).abs().sum(1) > 0).all())
            exact(net.ffn.expert_bias, base.ffn.expert_bias)
            exact(net.ffn.usage_ema, base.ffn.usage_ema)

    def test_nonzero_cpu_outputs_and_gradients_match_reference(self):
        torch.manual_seed(183)
        for mode in SOURCE_MODES:
            net = model_with_shared().eval()
            control = attach(net, mode)
            with torch.no_grad():
                for parameter in control.parameters():
                    parameter.normal_(std=.4)
                net.ffn.expert_bias.copy_(torch.tensor([.03, -.02, .1, -.11]))
            ref = deepcopy(net)
            x, delta = (torch.randn(2, 3, 2, requires_grad=True) for _ in range(2))
            xr, dr = (value.detach().clone().requires_grad_() for value in (x, delta))
            reads = net.ffn.snapshot_bias()
            seen = []
            with net.ffn.sh_w1.register_forward_pre_hook(lambda module, args: seen.append(args[0])):
                actual, _, mask = net.ffn(x, step_idx=9, return_mask=True, bias_snapshot=reads, source_delta=delta)
            exact(seen[0], x.flatten(0, 1))
            expected, expected_mask = naive(ref.ffn, xr, dr, 9, reads[1])
            exact(mask, expected_mask)
            torch.testing.assert_close(actual, expected, rtol=3e-6, atol=3e-7)
            upstream = torch.randn_like(actual)
            (actual * upstream).sum().backward()
            (expected * upstream).sum().backward()
            for found, want in ((x.grad, xr.grad), (delta.grad, dr.grad),
                                (net.ffn.gates[9].weight.grad, ref.ffn.gates[9].weight.grad)):
                torch.testing.assert_close(found, want, rtol=2e-5, atol=2e-6)
            self.assertGreater(delta.grad.abs().sum().item(), 0.)

    def test_attachment_scope_checkpoint_and_smoke_probes(self):
        import joint

        for mode in SOURCE_MODES:
            net = SmallLoop()
            parent_keys = set(net.state_dict())
            control = attach(net, mode)
            self.assertEqual((net.ffn.bias_policy, net.ffn.bank_policy), ('defer', 'compact'))
            dynamic = mode != 'source_static'
            expected = {'A', 'B'} if dynamic else {'A'}
            self.assertEqual(set(control.state_dict()), expected)
            self.assertEqual(set(net.state_dict()) - parent_keys, {f'ffn.source_gate.{key}' for key in expected})
            self.assertTrue(all(p.dtype == torch.float32 for p in control.parameters()))
            restored = SmallLoop()
            attach(restored, mode)
            restored.load_state_dict(net.state_dict(), strict=True)
            self.assertIn(mode, joint.MODES)
            names = set(joint.smoke_probes(SimpleNamespace(model=net), mode))
            added = {f'source_{key}{step}' for key in expected for step in (8, 9)}
            self.assertEqual(names, {'gate8', 'expert0_w1'} | added)
            with self.assertRaises(ValueError):
                attach(net, 'defer_credit')
            x = torch.ones(1, 2, 2)
            reads = net.ffn.snapshot_bias()
            net.ffn(x, step_idx=7, bias_snapshot=reads)
            for step, delta in ((7, x), (8, None), (9, x[:, :1])):
                with self.assertRaises(ValueError):
                    net.ffn(x, step_idx=step, bias_snapshot=reads, source_delta=delta)
        for field, value in (('n_loops', 9), ('narrow', True), ('stride', 2), ('aux_ntp', .1),
                             ('route_norm', False), ('route_act', 'softmax'), ('aux_free', False),
                             ('per_loop_bias', True), ('k', 2)):
            net = SmallLoop()
            setattr(net if hasattr(net, field) else net.ffn, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                attach(net, 'source_split')


if __name__ == '__main__':
    unittest.main()
