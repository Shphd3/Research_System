"""CPU checks for V7 microbatch-local bias snapshots."""

from copy import deepcopy
import unittest

import torch
from torch import nn

from route import BIAS_MODES, attach
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


class SmallLoop(nn.Module):
    stride, aux_ntp, n_loops, narrow = 1, 0., 10, False

    def __init__(self):
        super().__init__()
        self.ffn = FastGroupedSwiGLUMoE(2, n_routed=4, d_expert=3, top_k=3, max_loops=10,
                                       bias_lr=.125, aux_free=True, route_act='sigmoid')
        with torch.no_grad():
            for gate in self.ffn.gates:
                gate.weight.zero_()
                gate.weight[:, 0] = torch.tensor([.3, .2, .1, 0.])

    def forward(self, x):
        kwargs = {'bias_snapshot': self.ffn.snapshot_bias()} if hasattr(self.ffn, 'bias_policy') else {}
        return [self.ffn(x, step, None, True, **kwargs) for step in range(self.n_loops)]


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


class BiasReadTest(unittest.TestCase):
    def test_training_visibility_counts_and_history_across_microbatches(self):
        x = torch.ones(1, 2, 2)
        first = torch.tensor([[1., 1., 1., 0.]]).expand(2, -1)
        second = torch.tensor([[1., 1., 0., 1.]]).expand(2, -1)
        for mode in BIAS_MODES:
            with self.subTest(mode=mode), torch.inference_mode():
                model = SmallLoop().train()
                attach(model, mode)
                ffn = model.ffn
                bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
                history = torch.zeros(10, 4)
                for expected in (first, second):
                    base = bias.clone()
                    steps = model(x)
                    for t, (_, _, mask) in enumerate(steps):
                        exact(mask, expected)
                        if mode == 'phase':
                            history[t].lerp_(bias - base, .02)
                        fraction = mask.sum(0) / (mask.shape[0] * ffn.k)
                        usage.mul_(.98).add_(fraction, alpha=.02)
                        bias.add_(ffn.bias_lr * (.25 - fraction).sign())
                        bias.sub_(bias.mean())
                    exact(ffn.expert_bias, bias)
                    exact(ffn.usage_ema, usage)
                    if mode == 'phase':
                        exact(ffn.bias_phase, history)
                        exact(ffn.bias_phase[0], torch.zeros(4))
                        self.assertGreater(ffn.bias_phase[1:].abs().sum().item(), 0.)

    def test_eval_reads_old_phase_and_leaves_buffers_unchanged(self):
        x = torch.ones(1, 2, 2)
        native = SmallLoop().eval()
        for mode in BIAS_MODES:
            with self.subTest(mode=mode):
                model = deepcopy(native)
                attach(model, mode)
                for actual, expected in zip(model(x), native(x), strict=True):
                    for left, right in zip(actual, expected, strict=True):
                        exact(left, right)
                if mode == 'phase':
                    model.ffn.bias_phase[6].copy_(torch.tensor([0., 0., -.5, .5]))
                before = {name: value.clone() for name, value in model.named_buffers()}
                for t, (_, _, mask) in enumerate(model(x)):
                    chosen = [1., 1., 0., 1.] if mode == 'phase' and t == 6 else [1., 1., 1., 0.]
                    exact(mask, torch.tensor([chosen, chosen]))
                for name, value in model.named_buffers():
                    exact(value, before[name])

    def test_real_gradients_and_strict_state_round_trip(self):
        torch.manual_seed(173)
        for mode in BIAS_MODES:
            with self.subTest(mode=mode):
                parent = SmallLoop()
                model = SmallLoop()
                model.load_state_dict(parent.state_dict(), strict=True)
                inherited = dict(model.named_parameters())
                self.assertIsNone(attach(model, mode))
                self.assertEqual(tuple(dict(model.named_parameters())), tuple(inherited))
                self.assertTrue(all(model.get_parameter(name) is p for name, p in inherited.items()))
                extra = {'ffn.bias_phase'} if mode == 'phase' else set()
                self.assertEqual(set(model.state_dict()) - set(parent.state_dict()), extra)
                if mode == 'phase':
                    phase = model.ffn.bias_phase
                    self.assertEqual((phase.shape, phase.dtype, phase.device),
                                     ((10, 4), torch.float32, model.ffn.expert_bias.device))
                    exact(phase, torch.zeros_like(phase))
                    self.assertFalse(phase.requires_grad)
                    with self.assertRaises(RuntimeError):
                        model.load_state_dict(parent.state_dict(), strict=True)
                x = torch.tensor([[[1., .5], [1., -.5]]], requires_grad=True)
                sum(output.square().sum() for output, _, _ in model(x)).backward()
                for gradient in (x.grad, model.ffn.gates[0].weight.grad, model.ffn.gates[9].weight.grad,
                                 model.ffn.w1.grad, model.ffn.w2.grad, model.ffn.w3.grad):
                    self.assertGreater(gradient.abs().sum().item(), 0.)
                restored = SmallLoop()
                attach(restored, mode)
                restored.load_state_dict(model.state_dict(), strict=True)
                for actual, expected in zip(restored.eval()(x), model.eval()(x), strict=True):
                    for left, right in zip(actual, expected, strict=True):
                        exact(left, right)

    def test_binding_guards_and_native_ffn_interface(self):
        for mode in BIAS_MODES:
            model = SmallLoop()
            attach(model, mode)
            for other in (*BIAS_MODES, 'tilt', 'common', 'coupled'):
                with self.subTest(mode=mode, other=other), self.assertRaises(ValueError):
                    attach(model, other)
            with self.assertRaisesRegex(ValueError, 'snapshot'):
                model.ffn(torch.ones(1, 2, 2))
        for field, value in (('n_loops', 9), ('narrow', True), ('stride', 2), ('aux_ntp', .2),
                             ('aux_free', False), ('per_loop_bias', True), ('route_act', 'softmax'), ('k', 2)):
            model = SmallLoop()
            setattr(model if hasattr(model, field) else model.ffn, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                attach(model, 'phase')
        for mode in ('tilt', 'common', 'coupled'):
            model = SmallLoop()
            attach(model, mode)
            with self.assertRaises(ValueError):
                attach(model, 'defer')
        model = SmallLoop().train()
        self.assertIsNone(attach(model, 'native'))
        x = torch.ones(1, 2, 2)
        _, _, before = model.ffn(x, 0, None, True, 0)
        _, _, after = model.ffn(x, 1, None, True, 0)
        exact(before, torch.tensor([[1., 1., 1., 0.]]).expand(2, -1))
        exact(after, torch.tensor([[1., 1., 0., 1.]]).expand(2, -1))


if __name__ == '__main__':
    unittest.main()
