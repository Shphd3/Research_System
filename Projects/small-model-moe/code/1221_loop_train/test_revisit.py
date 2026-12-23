"""CPU regressions for E189 math and the real routed FFN dispatch."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import joint
from revisit import Revisit, centered_weights
from route import REVISIT_MODES, attach
from test_bias_read import SmallLoop, exact
from test_source_gate import model_with_shared


def tiny_arch():
    identity = nn.Identity()
    source = SimpleNamespace(V6LeanLoopLM=nn.Module, PerTokenSourceMixer=None, RMSNorm=None,
                             _flex_attn_compiled=lambda q, k, v, **kwargs: v,
                             _softcap_12=None, get_d3_v6_configs=None, unit_rms=identity)
    spec = spec_from_file_location('_revisit_test_arch', Path(__file__).with_name('v7_arch.py'))
    arch = module_from_spec(spec)
    with patch.dict(sys.modules, {'train_d3_v6_ceiling': source}):
        spec.loader.exec_module(arch)
    return arch


def loop_fixture(arch):
    model = model_with_shared()
    identity = nn.Identity()
    model.rank = model.order = 0
    model.h = model.hkv = 1
    model.dh = 2
    model.swa_loops, model.ref_set = (), {1}
    model.emb, model.nf, model.head = nn.Embedding(5, 2), identity, identity
    model.cos = model.sin = torch.zeros(1, 1, 4)
    model.body_layer_map, model.shared_stage_map = [0] * 9, [0] * 10
    norm = nn.RMSNorm(model.dh, eps=1e-6, elementwise_affine=False)
    model.n1 = model.n2 = [norm] * 10
    model.body_wq = model.body_wk = model.body_wv = [None]
    model.attn0_wq = model.attn0_wk = model.attn0_wv = None
    model.yn_raw = model.yn_src = model.og_l0 = identity
    model.attn0_wo = lambda x: x * .125
    model.body_wo = [model.attn0_wo]
    model.og_body = [identity]
    model.q_gates = nn.ModuleList(nn.Linear(2, 1) for _ in range(9))
    model.slot_gates = nn.ModuleList([nn.Linear(2, 2)])
    model.tokmix_alpha_attn = model.tokmix_alpha_ffn = model.raw_scale = [.125] * 10
    model.tok_mixer_attn = model.tok_mixer_ffn = lambda t, sources: sources[-1]
    model._proj_q = lambda x, *args: x.unsqueeze(1)
    model._proj_kv = lambda x, *args: (x.unsqueeze(1), x.unsqueeze(1))
    model._get_block_mask = lambda *args: None
    return model


class RevisitTest(unittest.TestCase):
    def test_centered_math_permutation_zero_mass_equal_values_and_live_gradients(self):
        values = torch.tensor([[[[1., 0.], [0., 2.], [-1., 1.]]]], requires_grad=True)
        p = torch.tensor([[[.1, .2, .6]]], requires_grad=True)
        q = torch.tensor([[[.3, -.4]]], requires_grad=True)
        unit = Revisit(2, 'revisit_now')
        exact(unit((values, p, q), q, 8), torch.zeros_like(q))
        with torch.no_grad():
            unit.W[0].copy_(torch.eye(2))
        scores = ((values * q.unsqueeze(-2)).sum(-1) / (values.square().sum(-1) + 2e-6).sqrt()).tanh()
        weights = centered_weights(p, scores)
        torch.testing.assert_close(weights.sum(-1), torch.zeros_like(p[..., 0]), rtol=0., atol=3e-8)
        actual = unit((values, p, q), q, 8)
        expected = .5 * (weights[..., None] * values).sum(-2)
        torch.testing.assert_close(actual, expected)
        order = [2, 0, 1]
        torch.testing.assert_close(actual, unit((values[:, :, order], p[:, :, order], q), q, 8))
        exact(unit((values, torch.zeros_like(p), q), q, 8), torch.zeros_like(q))
        equal = values[..., :1, :].expand_as(values)
        torch.testing.assert_close(unit((equal, p, q), q, 8), torch.zeros_like(q), rtol=0., atol=3e-8)
        for gradient in torch.autograd.grad(actual.square().sum(), (values, p, q, unit.W)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0.)
        old = Revisit(2, 'revisit_old')
        pooled = Revisit(2, 'revisit_pool')
        with torch.no_grad():
            old.W.copy_(unit.W)
            pooled.W.copy_(unit.W)
        exact(old((values, p, q), 4 * q, 8), actual)
        m = (values * p[..., None]).sum(-2)
        scale = ((m * q).sum(-1) / (m.square().sum(-1) + 2e-6).sqrt()).tanh()
        torch.testing.assert_close(pooled((values, p, q), q, 8), .5 * scale[..., None] * m)

    def test_real_ffn_returns_unweighted_top3_and_gate_only_keeps_expert_input(self):
        torch.manual_seed(189)
        model = model_with_shared().eval()
        attach(model, 'revisit_gate')
        ffn = model.ffn
        x = torch.randn(2, 3, 2, requires_grad=True)
        reads = ffn.snapshot_bias()
        f, aux, mask, previous = ffn(x, step_idx=7, return_mask=True, bias_snapshot=reads, return_revisit=True)
        values, p, x_old = previous
        self.assertIs(x_old, x)
        self.assertEqual((values.shape, p.shape), ((2, 3, 3, 2), (2, 3, 3)))
        self.assertEqual(p.dtype, torch.float32)
        scores = ffn.gates[7](x).sigmoid()
        ids = (scores + reads[1][7]).topk(3).indices
        selected = scores.gather(-1, ids)
        exact(p, selected / (selected.sum(-1, keepdim=True) + 1e-9))
        for token, chosen, triplet in zip(x.reshape(-1, 2), ids.reshape(-1, 3), values.reshape(-1, 3, 2), strict=True):
            expected = torch.stack([(F.silu(token @ ffn.w1[e]) * (token @ ffn.w3[e])) @ ffn.w2[e] for e in chosen])
            torch.testing.assert_close(triplet, expected, atol=5e-7, rtol=1e-5)
        for found, want in zip((f, aux, mask), ffn(x, step_idx=7, bias_snapshot=reads, return_mask=True), strict=True):
            exact(found, want)
        logit_input = -x
        _, _, changed, (new_values, new_p, actual_input) = ffn(
            x, step_idx=8, bias_snapshot=reads, return_mask=True, return_revisit=True, revisit_gate_input=logit_input)
        reference = deepcopy(model)
        del reference.ffn.revisit
        with torch.no_grad():
            reference.ffn.gates[8].weight.neg_()
        _, _, want = reference.ffn(x, step_idx=8, bias_snapshot=reads, return_mask=True)
        exact(changed, want)
        self.assertIs(actual_input, x)
        new_scores = ffn.gates[8](logit_input).sigmoid()
        new_ids = (new_scores + reads[1][8]).topk(3).indices
        self.assertGreater(new_values.abs().sum().item(), 0.)
        self.assertGreater(new_p.abs().sum().item(), 0.)
        exact(changed, torch.zeros_like(changed).scatter_(1, new_ids.reshape(-1, 3), 1.))

    def test_loop_zero_initialization_prefix_and_reload(self):
        torch.manual_seed(190)
        arch = tiny_arch()
        parent = loop_fixture(arch)
        ids = torch.tensor([[0, 1, 2, 3], [4, 2, 1, 0]])
        for mode in REVISIT_MODES:
            with self.subTest(mode=mode):
                model, reference = deepcopy(parent), deepcopy(parent)
                attach(reference, 'defer')
                arm = SimpleNamespace(model=model, adam=torch.optim.AdamW(model.parameters()))
                joint.add_router(arm, mode, {'wd': 0.}, 32)
                unit = model.ffn.revisit
                self.assertIs(arm.adam.param_groups[-1]['params'][0], unit.W)
                self.assertEqual(list(unit.state_dict()), ['W'])
                self.assertIn(mode, joint.MODES)
                self.assertTrue({'revisit8', 'revisit9'} <= joint.smoke_probes(arm, mode).keys())
                self.assertEqual((model.ffn.bias_policy, model.ffn.bank_policy), ('defer', 'compact'))
                for training in (True, False):
                    actual, expected = (arch.LoopA.forward(net.train(training), ids) for net in (model, reference))
                    self.assertTrue(torch.isfinite(expected[0]).all(), 'Non-finite reference output')
                    exact(actual[0], expected[0])
                    exact(model.ffn.expert_bias, reference.ffn.expert_bias)
                    exact(model.ffn.usage_ema, reference.ffn.usage_ema)
                torch.testing.assert_close(actual[0][:, :2], arch.LoopA.forward(model, ids[:, :2])[0])
                actual[0].square().mean().backward()
                self.assertIsNotNone(unit.W.grad)
                for step, grad in enumerate(unit.W.grad, start=8):
                    self.assertTrue(torch.isfinite(grad).all(), f'L{step}: non-finite first gradient')
                    self.assertGreater(grad.norm().item(), 0., f'L{step}: zero first gradient')
                with torch.no_grad():
                    unit.W.fill_(.25)
                restored = deepcopy(parent).eval()
                attach(restored, mode)
                restored.load_state_dict(model.state_dict(), strict=True)
                full = arch.LoopA.forward(model, ids)[0]
                exact(full, arch.LoopA.forward(restored, ids)[0])
                torch.testing.assert_close(full[:, :2], arch.LoopA.forward(restored, ids[:, :2])[0])

    def test_unsupported_geometry_and_mutual_exclusion(self):
        for field, value in (('n_loops', 9), ('narrow', True), ('stride', 2), ('aux_ntp', .1),
                             ('route_norm', False), ('route_act', 'softmax'), ('aux_free', False),
                             ('per_loop_bias', True), ('k', 2)):
            model = SmallLoop()
            setattr(model if hasattr(model, field) else model.ffn, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                attach(model, 'revisit_pool')
        model = SmallLoop()
        attach(model, 'revisit_now')
        with self.assertRaisesRegex(ValueError, 'already attached'):
            attach(model, 'source_split')


if __name__ == '__main__':
    unittest.main()
