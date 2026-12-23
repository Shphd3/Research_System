"""CPU checks for conditional routed writes and the matched shift control."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import joint
from route import attach
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE, routed_write_scale


def make_model():
    model = nn.Module()
    model.stride, model.aux_ntp, model.n_loops = 1, 0., 10
    model.ffn = FastGroupedSwiGLUMoE(2, n_routed=5, d_expert=3, top_k=3, max_loops=10,
                                    n_shared=1, shared_gate=True, aux_free=True,
                                    per_loop_bias=True, route_act='sigmoid')
    with torch.no_grad():
        for gate in model.ffn.gates:
            gate.weight.zero_()
            gate.weight[:, 0] = torch.tensor([.9, .4, .1, -.4, -.9])
    return model


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


def inputs():
    x = torch.linspace(-.7, .8, 32).reshape(8, 2, 2)
    x[..., 0] = 1.
    x[5:, 1, 0] = -1.
    return x


@torch.no_grad()
def reference_scale(ffn, x, step, mode):
    batch, length, width = x.shape
    scores = ffn.gates[step](x.reshape(-1, width)).sigmoid()
    ids = (scores + ffn.expert_bias[step]).topk(3, dim=-1).indices
    hits = [(ids == expert).sum().item() for expert in range(ffn.E)]
    affinity = []
    for values, selected in zip(scores, ids, strict=True):
        chosen = [values[expert].item() for expert in selected]
        mass = sum(chosen) + 1.e-9
        affinity.append(sum(value * hits[expert] for value, expert in zip(chosen, selected, strict=True))
                        / (mass * batch * length))
    center = sum(affinity) / len(affinity)
    factors = torch.tensor([1. + .75 * (center - value) for value in affinity]).reshape(batch, length, 1)
    if mode == 'shift':
        half = batch // 2
        factors = torch.cat((factors[-half:], factors[:-half]))
    return factors


class WriteTest(unittest.TestCase):
    def test_inclusion_rate_scale_and_row_shift(self):
        ids = torch.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2], [2, 3, 4]])
        weights = torch.tensor([[.5, .25, .25], [.25, .25, .5], [.25, .5, .25], [.5, .25, .25]],
                               requires_grad=True)
        counts = torch.tensor([3, 3, 4, 1, 1])
        affinity = torch.tensor([.8125, .875, .8125, .625])
        expected = (1. + .75 * (affinity.mean() - affinity)).unsqueeze(-1)
        tilt = routed_write_scale(ids, weights, counts, 2, 2, 'tilt')
        shift = routed_write_scale(ids, weights, counts, 2, 2, 'shift')
        exact(tilt, expected)
        exact(shift, tilt[[2, 3, 0, 1]])
        self.assertFalse(tilt.requires_grad or shift.requires_grad)
        for factors in (tilt, shift):
            exact(factors.mean(), torch.tensor(1.))
            self.assertTrue(((factors >= .25) & (factors <= 1.75)).all())

    def test_weighted_routed_gradients_and_unweighted_shared_and_input(self):
        torch.manual_seed(171)
        original = make_model().train()
        for mode in ('tilt', 'shift'):
            with self.subTest(mode=mode):
                actual, native, weighted = (deepcopy(original) for _ in range(3))
                self.assertIsNone(attach(actual, mode))
                weighted.ffn.n_shared = 0
                actual_loss, native_loss, weighted_loss = [], [], []
                input_pairs = []
                # Assemble multiple live graphs before one backward to check call-local scales.
                for i, step in enumerate((8, 8, 9)):
                    x = inputs().roll(i, dims=0)
                    xa, xn = x.clone().requires_grad_(), x.clone().requires_grad_()
                    input_pairs.append((xa, xn))
                    upstream = torch.linspace(.1, 1., x.numel()).reshape_as(x).roll(i, dims=1)
                    scale = reference_scale(weighted.ffn, x, step, mode)
                    self.assertGreater(scale.max().item() - scale.min().item(), .01)
                    found = actual.ffn(xa, step_idx=step, return_mask=True)
                    expected = native.ffn(xn, step_idx=step, return_mask=True)
                    routed = weighted.ffn(x, step_idx=step, return_mask=True)
                    for left, right in zip(found, expected, strict=True):
                        exact(left, right)
                    exact(routed[2], expected[2])
                    exact(actual.ffn.expert_bias, native.ffn.expert_bias)
                    exact(actual.ffn.usage_ema, native.ffn.usage_ema)
                    actual_loss.append((found[0] * upstream).sum())
                    native_loss.append((expected[0] * upstream).sum())
                    weighted_loss.append((routed[0] * upstream * scale).sum())
                for terms in (actual_loss, native_loss, weighted_loss):
                    torch.stack(terms).sum().backward()
                for left, right in input_pairs:
                    torch.testing.assert_close(left.grad, right.grad, atol=2.e-7, rtol=2.e-5)
                for name in ('w1', 'w2', 'w3', 'gates.8.weight', 'gates.9.weight'):
                    get = lambda net: net.ffn.get_parameter(name).grad
                    torch.testing.assert_close(get(actual), get(weighted), atol=2.e-7, rtol=2.e-5)
                self.assertGreater((actual.ffn.w2.grad - native.ffn.w2.grad).abs().max().item(), 1.e-5)
                self.assertGreater((actual.ffn.gates[8].weight.grad - native.ffn.gates[8].weight.grad).abs().max().item(), 1.e-6)
                for name, parameter in actual.ffn.named_parameters():
                    if name.startswith('sh_') and parameter.grad is not None:
                        exact(parameter.grad, native.ffn.get_parameter(name).grad)

    def test_bypass_and_checkpoint_layout(self):
        native = make_model()
        self.assertIsNone(attach(native, 'native'))
        self.assertFalse(hasattr(native.ffn, 'write_policy'))
        for mode in ('tilt', 'shift'):
            actual = deepcopy(native)
            attach(actual, mode)
            self.assertFalse(hasattr(actual.ffn, 'extra_gates'))
            self.assertEqual(tuple(actual.state_dict()), tuple(native.state_dict()))
            actual.load_state_dict(native.state_dict(), strict=True)
            self.assertEqual(tuple(joint.smoke_probes(SimpleNamespace(model=actual), mode)), ('gate8', 'expert0_w1'))
            with self.assertRaises(ValueError):
                attach(actual, 'common')
            residual = deepcopy(native)
            attach(residual, 'common', width=4)
            with self.assertRaises(ValueError):
                attach(residual, mode)
            for step, training in ((7, True), (8, False), (9, False)):
                with self.subTest(mode=mode, step=step, training=training):
                    left, right = deepcopy(actual).train(training), deepcopy(native).train(training)
                    x = inputs().requires_grad_()
                    ref_x = x.detach().clone().requires_grad_()
                    module = 'train_qwen3_vs_loop.routed_write_scale'
                    with patch(module, side_effect=AssertionError('inactive write scaling')):
                        out = left.ffn(x, step_idx=step)[0]
                        ref = right.ffn(ref_x, step_idx=step)[0]
                    exact(out, ref)
                    out.square().sum().backward()
                    ref.square().sum().backward()
                    exact(x.grad, ref_x.grad)
                    for (name, p), (_, q) in zip(left.named_parameters(), right.named_parameters(), strict=True):
                        if q.grad is None:
                            self.assertIsNone(p.grad, name)
                        else:
                            exact(p.grad, q.grad)
            with patch('train_qwen3_vs_loop.routed_write_scale', side_effect=AssertionError('inactive write scaling')):
                actual.train().ffn(inputs(), step_idx=8)
                with torch.no_grad():
                    actual.ffn(inputs().requires_grad_(), step_idx=9)


if __name__ == '__main__':
    unittest.main()
