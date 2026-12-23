"""CPU tests for E172 delta views, without the external Loop model."""

from copy import deepcopy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from route import DELTA_MODES, DeltaView, attach
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


def make_model():
    model = nn.Module()
    model.n_loops, model.stride, model.aux_ntp, model.narrow = 10, 1, 0., False
    model.ffn = FastGroupedSwiGLUMoE(4, n_routed=5, d_expert=3, top_k=3, max_loops=10,
                                    n_shared=1, shared_gate=True, aux_free=True,
                                    per_loop_bias=True, route_act='sigmoid')
    return model


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


def naive(ffn, x, delta, step, mode):
    """Independent per-token reference with a per-expert score and selected expert products."""
    scale = ffn.delta_view.A[step - 8]
    gate = ffn.gates[step].weight
    outputs, selected = [], []
    for token, change in zip(x.reshape(-1, ffn.d), delta.reshape(-1, ffn.d), strict=True):
        inputs = [token + scale[e] * change for e in range(ffn.E)]
        score_inputs = [token] * ffn.E if mode == 'view' else inputs
        scores = torch.stack([torch.dot(value, vector) for value, vector in zip(score_inputs, gate, strict=True)]).sigmoid()
        idx = (scores + ffn.expert_bias[step]).topk(ffn.k).indices
        weights = scores[idx]
        weights = weights / (weights.sum() + 1.e-9)
        routed = []
        for e, weight in zip(idx.tolist(), weights, strict=True):
            value = token if mode == 'pick' else inputs[e]
            activated = F.silu(value @ ffn.w1[e]) * (value @ ffn.w3[e])
            routed.append(weight * (activated @ ffn.w2[e]))
        shared = ffn.sh_w2(F.silu(ffn.sh_w1(token)) * ffn.sh_w3(token))
        outputs.append(torch.stack(routed).sum(0) + shared * ffn.sh_gate[step](token).sigmoid())
        selected.append(idx)
    mask = x.new_zeros(x.shape[0] * x.shape[1], ffn.E).scatter_(1, torch.stack(selected), 1.)
    return torch.stack(outputs).view_as(x), mask


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.e-6)


class DeltaTest(unittest.TestCase):
    def test_zero_init_and_original_loops_are_exact_in_train_and_eval(self):
        torch.manual_seed(172)
        original = make_model()
        x, delta = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
        for mode in DELTA_MODES:
            for training in (False, True):
                with self.subTest(mode=mode, training=training):
                    native, adjusted = (deepcopy(original).train(training) for _ in range(2))
                    view = attach(adjusted, mode)
                    for step in (8, 9):
                        kwargs = dict(step_idx=step, return_mask=True)
                        for a, b in zip(adjusted.ffn(x, delta=x if mode == 'gain' else delta, **kwargs),
                                        native.ffn(x, **kwargs), strict=True):
                            exact(a, b)
                    with torch.no_grad():
                        view.A.fill_(.3)
                    for step in range(8):
                        kwargs = dict(step_idx=step, return_mask=True)
                        for a, b in zip(adjusted.ffn(x, **kwargs), native.ffn(x, **kwargs), strict=True):
                            exact(a, b)
                    exact(adjusted.ffn.expert_bias, native.ffn.expert_bias)
                    exact(adjusted.ffn.usage_ema, native.ffn.usage_ema)

    def test_nonzero_forward_and_gradients_against_naive_reference(self):
        torch.manual_seed(173)
        values, changes, upstream = (torch.randn(2, 3, 4) for _ in range(3))
        for mode in DELTA_MODES:
            with self.subTest(mode=mode):
                actual = make_model().eval()
                view = attach(actual, mode)
                with torch.no_grad():
                    view.A.normal_(std=.25)
                    actual.ffn.expert_bias.copy_(torch.linspace(-.04, .04, 5).expand(10, -1))
                reference = deepcopy(actual)
                x, xr = (values.clone().requires_grad_() for _ in range(2))
                d, dr = (changes.clone().requires_grad_() for _ in range(2))
                outputs, expected = [], []
                for step in (8, 9):
                    pred, _, mask = actual.ffn(x, step_idx=step, return_mask=True, delta=x if mode == 'gain' else d)
                    ref, ref_mask = naive(reference.ffn, xr, xr if mode == 'gain' else dr, step, mode)
                    exact(mask, ref_mask)
                    torch.testing.assert_close(pred, ref, atol=3.e-7, rtol=3.e-6)
                    outputs.append(((step - 7) * upstream * pred).sum())
                    expected.append(((step - 7) * upstream * ref).sum())
                sum(outputs).backward()
                sum(expected).backward()
                torch.testing.assert_close(x.grad, xr.grad, atol=2.e-6, rtol=2.e-5)
                if mode == 'gain':
                    self.assertIsNone(d.grad)
                else:
                    torch.testing.assert_close(d.grad, dr.grad, atol=2.e-6, rtol=2.e-5)
                    self.assertGreater(d.grad.norm().item(), 0.)
                for name, param in actual.named_parameters():
                    other = reference.get_parameter(name)
                    if other.grad is None:
                        self.assertIsNone(param.grad, name)
                    else:
                        torch.testing.assert_close(param.grad, other.grad, atol=2.e-6, rtol=2.e-5, msg=name)
                self.assertTrue((view.A.grad.flatten(1).norm(dim=1) > 0).all())

    def test_registration_scope_and_strict_reload(self):
        self.assertEqual(DeltaView(384, 224, 'coupled').A.numel(), 172032)
        x = torch.ones(1, 2, 4)
        parent = make_model()
        original = dict(parent.named_parameters())
        opt = torch.optim.AdamW(parent.parameters())
        view = attach(parent, 'coupled')
        self.assertEqual(list(view.state_dict()), ['A'])
        self.assertEqual(view.A.shape, (2, 5, 4))
        self.assertEqual(view.A.dtype, torch.float32)
        exact(view.A, torch.zeros_like(view.A))
        self.assertEqual(view.A.device, parent.ffn.w1.device)
        self.assertTrue(all(parent.get_parameter(name) is p for name, p in original.items()))
        opt.add_param_group(dict(params=view.parameters()))
        self.assertEqual(len(opt.param_groups[-1]['params']), 1)
        restored = make_model()
        attach(restored, 'coupled')
        restored.load_state_dict(parent.state_dict(), strict=True)
        with self.assertRaisesRegex(ValueError, 'delta input'):
            restored.ffn(x, step_idx=9)
        with self.assertRaisesRegex(ValueError, 'delta input'):
            restored.ffn(x, step_idx=7, delta=x)
        with self.assertRaisesRegex(ValueError, 'delta input'):
            make_model().ffn(x, step_idx=8, delta=x)
        with self.assertRaises(ValueError):
            attach(parent, 'tilt')
        for name, value in (('stride', 2), ('aux_ntp', .1), ('narrow', True), ('n_loops', 9)):
            model = make_model()
            setattr(model, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                attach(model, 'view')
        for prior in ('common', 'shift'):
            model = make_model()
            attach(model, prior, width=4)
            with self.assertRaises(ValueError):
                attach(model, 'pick')

    def test_delta_uses_same_norm_and_preserves_prefix_and_source_gradients(self):
        torch.manual_seed(174)
        model = make_model().eval()
        view = attach(model, 'coupled')
        norm = nn.RMSNorm(4, eps=1.e-6)
        z = torch.randn(1, 4, 4, requires_grad=True)
        previous = torch.randn_like(z, requires_grad=True)
        xf = norm(z)
        delta = view.input(norm, rms, z, xf, previous)
        exact(delta, norm(rms(z) - previous))
        self.assertIs(DeltaView(4, 5, 'gain').input(norm, rms, z, xf, previous), xf)
        with torch.no_grad():
            view.A.normal_(std=.2)
            z_changed, previous_changed = z.clone(), previous.clone()
            z_changed[:, 2:] += 2.
            previous_changed[:, 2:] -= 3.
            changed_x = norm(z_changed)
            changed_d = view.input(norm, rms, z_changed, changed_x, previous_changed)
            exact(changed_d[:, :2], delta[:, :2])
            ref = model.ffn(xf, step_idx=8, delta=delta)[0]
            new = model.ffn(changed_x, step_idx=8, delta=changed_d)[0]
            torch.testing.assert_close(new[:, :2], ref[:, :2], atol=3.e-7, rtol=3.e-6)
        model.ffn(xf, step_idx=8, delta=delta)[0].square().sum().backward()
        for grad in (z.grad, previous.grad, norm.weight.grad):
            self.assertGreater(grad.norm().item(), 0.)


if __name__ == '__main__':
    unittest.main()
