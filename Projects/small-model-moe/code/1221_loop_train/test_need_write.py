"""CPU regressions for signed L9 sparse-branch credit."""

from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import joint
import need_write
from route import NEED_MODES, attach
from test_bias_read import exact
from test_revisit import loop_fixture, tiny_arch
from test_source_gate import model_with_shared


def shared(ffn, x, step):
    return ffn.sh_w2(F.silu(ffn.sh_w1(x)) * ffn.sh_w3(x)) * ffn.sh_gate[step](x).sigmoid()


def reference_scale(g, s, mode):
    batch, length, width = g.shape
    valid = [g[i, t] for i in range(batch) for t in range(length - 1)]
    rms = math.sqrt(sum(float(v.dot(v)) for v in valid) / len(valid))
    scores = []
    for i in range(batch):
        for t in range(length - 1):
            v, u = g[i, t], s[i, t]
            if mode == 'need_error':
                raw = math.log(max(float(v.norm()), 1e-20) / max(rms, 1e-20))
            else:
                raw = math.sqrt(width) * float(v.dot(u)) / max(float(v.norm() * u.norm()), 1e-20)
            scores.append(math.tanh(raw))
    center = sum(scores) / len(scores)
    sign = -1 if mode == 'need_flip' else 1
    scales = g.new_ones(batch, length, 1)
    for i in range(batch):
        source = (i - batch // 2) % batch if mode == 'need_shift' else i
        for t in range(length - 1):
            scales[i, t] = 1 + sign * .25 * (scores[source * (length - 1) + t] - center)
    return scales


def reference_sparse(ffn, x, reads, scale, mode):
    rows = []
    for token, m in zip(x.reshape(-1, x.shape[-1]), scale.flatten(), strict=True):
        weight = ffn.gates[9].weight
        if mode != 'need_expert':
            weight = weight.detach() + m * (weight - weight.detach())
        scores = F.linear(token, weight).sigmoid()
        idx = (scores + reads[1][9]).topk(3).indices
        p = scores[idx]
        p = p / (p.sum() + 1e-9)
        values = []
        for expert in idx:
            w1, w2, w3 = [w[expert] for w in (ffn.w1, ffn.w2, ffn.w3)]
            if mode != 'need_gate':
                w1, w2, w3 = [w.detach() + m * (w - w.detach()) for w in (w1, w2, w3)]
            values.append((F.silu(token @ w1) * (token @ w3)) @ w2)
        rows.append((p[:, None] * torch.stack(values)).sum(0))
    return torch.stack(rows).reshape_as(x)


class NeedWriteTest(unittest.TestCase):
    def test_direction_zero_last_and_shift(self):
        g = torch.tensor([[[1., 0.], [1., 0.], [100., 0.]], [[1., 0.], [0., 0.], [20., 0.]]], dtype=torch.float64)
        s = torch.tensor([[[1., 0.], [-1., 0.], [1., 0.]], [[0., 0.], [1., 0.], [-1., 0.]]], dtype=g.dtype)
        for mode in NEED_MODES:
            actual = need_write.need_multiplier(g, s, 2, 3, mode).reshape(2, 3, 1)
            torch.testing.assert_close(actual, reference_scale(g, s, mode))
            exact(actual[:, -1], torch.ones_like(actual[:, -1]))
            torch.testing.assert_close(actual[:, :-1].mean(), g.new_tensor(1.))
            exact(need_write.need_multiplier(g[:, :1], s[:, :1], 2, 1, mode), g.new_ones(2, 1))
        scale = need_write.need_multiplier(g, s, 2, 3, 'need_prev').reshape(2, 3)
        self.assertGreater(scale[0, 0].item(), 1.)
        self.assertLess(scale[0, 1].item(), 1.)
        exact(scale[1], g.new_ones(3))

    def test_real_ffn_gradients_against_per_token_reference(self):
        torch.manual_seed(193)
        original = model_with_shared()
        x = torch.randn(3, 4, 2)
        g = torch.randn_like(x)
        g[:, -1] *= 20
        earlier = torch.randn_like(x, requires_grad=True)
        for mode in NEED_MODES:
            with self.subTest(mode=mode):
                actual, baseline, expected = (deepcopy(original) for _ in range(3))
                attach(actual, mode)
                attach(baseline, 'defer_compact')
                inputs = [x.clone().requires_grad_() for _ in range(3)]
                reads = actual.ffn.snapshot_bias()
                kwargs = {} if mode in ('need_here', 'need_error') else {'need_reference': earlier.detach()}
                result = actual.ffn(inputs[0], step_idx=9, bias_snapshot=reads, return_mask=True, **kwargs)
                base = baseline.ffn(inputs[1], step_idx=9, bias_snapshot=reads, return_mask=True)
                for found, want in zip(result, base, strict=True):
                    exact(found, want)
                exact(actual.ffn.expert_bias, baseline.ffn.expert_bias)
                exact(actual.ffn.usage_ema, baseline.ffn.usage_ema)
                ref = shared(expected.ffn, x, 9).detach() if mode == 'need_here' else earlier.detach()
                scale = reference_scale(g, ref, mode)
                routed = reference_sparse(expected.ffn, inputs[2], reads, scale, mode)
                for value in (result[0], base[0], routed + shared(expected.ffn, inputs[2], 9)):
                    (value * g).sum().backward()
                for other in inputs[1:]:
                    torch.testing.assert_close(inputs[0].grad, other.grad, atol=2e-6, rtol=3e-5)
                for name, parameter in actual.ffn.named_parameters():
                    want = expected.ffn.get_parameter(name).grad
                    if want is None:
                        self.assertIsNone(parameter.grad, name)
                    else:
                        torch.testing.assert_close(parameter.grad, want, atol=2e-6, rtol=3e-5, msg=name)
                self.assertIsNone(earlier.grad)
                if mode in ('need_prev', 'need_here'):
                    difference = reference_scale(g, shared(expected.ffn, x, 9).detach(), mode) - reference_scale(g, earlier.detach(), mode)
                    self.assertGreater(difference.abs().max().item(), 1e-3)

    def test_full_loop_carries_detached_shared_reference_and_reloads(self):
        torch.manual_seed(194)
        arch = tiny_arch()
        parent = loop_fixture(arch)
        model, baseline = deepcopy(parent), deepcopy(parent)
        params = dict(model.named_parameters())
        self.assertIsNone(attach(model, 'need_prev'))
        attach(baseline, 'defer')
        self.assertEqual(model.state_dict().keys(), baseline.state_dict().keys())
        for name, parameter in model.named_parameters():
            self.assertIs(parameter, params[name])
        self.assertIn('need_prev', joint.MODES)
        self.assertTrue({'gate9', 'expert0_w2'} <= joint.smoke_probes(SimpleNamespace(model=model), 'need_prev').keys())
        ids = torch.tensor([[0, 1, 2, 3], [4, 2, 1, 0]])
        previous = []

        def capture(module, args, kwargs):
            if kwargs['step_idx'] == 8:
                with torch.no_grad():
                    previous.append(shared(module, args[0].reshape(-1, 2), 8))

        outputs = []
        with (model.ffn.register_forward_pre_hook(capture, with_kwargs=True),
              patch.object(need_write, 'need_multiplier', wraps=need_write.need_multiplier) as multiplier):
            for tokens in (ids, ids.flip(0)):
                found, _ = arch.LoopA.forward(model.train(), tokens)
                want, _ = arch.LoopA.forward(baseline.train(), tokens)
                exact(found, want)
                upstream = torch.randn_like(found)
                outputs.append((found, want, upstream))
            for found, want, upstream in reversed(outputs):
                (found * upstream).sum().backward()
                (want * upstream).sum().backward()
            self.assertEqual(multiplier.call_count, 2)
            for call, s, (_, _, upstream) in zip(multiplier.call_args_list, reversed(previous), reversed(outputs), strict=True):
                self.assertFalse(call.args[1].requires_grad)
                exact(call.args[1], s)
                exact(call.args[0].reshape_as(upstream), upstream)
        exact(model.ffn.expert_bias, baseline.ffn.expert_bias)
        exact(model.ffn.usage_ema, baseline.ffn.usage_ema)
        for name in ('emb.weight', 'ffn.gates.8.weight', 'ffn.sh_w2.weight', 'ffn.sh_gate.9.weight'):
            torch.testing.assert_close(model.get_parameter(name).grad, baseline.get_parameter(name).grad, atol=3e-6, rtol=3e-5)
        restored = deepcopy(parent)
        attach(restored, 'need_prev')
        restored.load_state_dict(model.state_dict(), strict=True)
        with patch.object(need_write, 'need_multiplier', side_effect=AssertionError('unexpected evaluation hook')):
            found, _ = arch.LoopA.forward(restored.eval(), ids)
            want, _ = arch.LoopA.forward(baseline.eval(), ids)
            exact(found, want)
            found.sum().backward()
            with torch.no_grad():
                arch.LoopA.forward(model.train(), ids)
        with self.assertRaisesRegex(ValueError, 'already attached'):
            attach(restored, 'revisit_now')


if __name__ == '__main__':
    unittest.main()
