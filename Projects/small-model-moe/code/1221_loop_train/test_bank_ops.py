"""CPU tests of expert-bank autograd without grouped GEMM."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from bank_ops import ActiveCast, ExpertBank, Split, training_bank
from route import BANK_MODES, DEFER_BANK_MODES, attach
from test_bias_read import SmallLoop
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class ExpertBankTest(unittest.TestCase):
    def test_active_rows_and_sparse_edge(self):
        weight = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(6, 1, 2))
        views = Split.apply(weight, 3)
        self.assertEqual(len({id(view) for view in views}), 3)
        self.assertTrue(all(view.data_ptr() == weight.data_ptr() for view in views))
        active = torch.tensor([1, 4])
        cast = ActiveCast.apply(views[1], active, torch.bfloat16)
        exact(cast, weight.detach()[active].bfloat16())
        sparse, = torch.autograd.grad(cast, views[1], torch.ones_like(cast), retain_graph=True)
        self.assertEqual(sparse.layout, torch.sparse_coo)
        self.assertTrue(sparse.is_coalesced())
        exact(sparse.indices(), active.unsqueeze(0))
        exact(sparse.values(), torch.ones(2, 1, 2))
        expected = torch.zeros_like(weight)
        expected[active] = 1
        dense, = torch.autograd.grad(cast, weight, torch.ones_like(cast))
        exact(dense, expected)

    def test_reverse_fp32_reduction_skips_unused_loop(self):
        counts = torch.tensor([0, 2, 0])
        for policy in ('cached', 'compact'):
            with self.subTest(policy=policy):
                weight = nn.Parameter(torch.zeros(3, 1, 2))
                bank = ExpertBank((weight,), 4, policy, torch.bfloat16)
                outputs, upstreams = [], []
                for t, pair in ((0, (1, -256)), (2, (-2**25, 1)), (3, (2**25, 256))):
                    offsets, (expert_weights,) = bank.for_loop(t, counts)
                    expected = [2] if policy == 'compact' else [0, 2, 2]
                    exact(offsets, torch.tensor(expected, dtype=torch.int32))
                    values = torch.zeros_like(expert_weights)
                    values[0 if policy == 'compact' else 1, 0] = values.new_tensor(pair)
                    outputs.append(expert_weights)
                    upstreams.append(values)
                actual, = torch.autograd.grad(outputs, weight, upstreams)
                expected = torch.zeros_like(weight)
                expected[1] = 1
                exact(actual, expected)

    def test_two_live_forwards_match_dense_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            for policy in ('cached', 'compact'):
                with self.subTest(dtype=dtype, policy=policy):
                    torch.manual_seed(11)
                    weights = [nn.Parameter(torch.randn(5, 2, 4)) for _ in range(3)]
                    refs = [nn.Parameter(w.detach().clone()) for w in weights]
                    terms, ref_terms = [], []
                    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                        for counts in (torch.tensor([2, 0, 1, 0, 0]), torch.tensor([0, 1, 0, 0, 2])):
                            ids = counts.nonzero(as_tuple=True)[0]
                            bank = ExpertBank(weights, 3, policy, dtype)
                            for t in (0, 2):
                                _, cast = bank.for_loop(t, counts)
                                for actual, ref in zip(cast, refs, strict=True):
                                    selected = actual if policy == 'compact' else actual.index_select(0, ids)
                                    want = ref.to(dtype).index_select(0, ids)
                                    exact(selected, want)
                                    x = torch.ones((len(ids), 3, 2), dtype=dtype) * (t + 1)
                                    terms.append((x @ selected).float().sum())
                                    ref_terms.append((x @ want).float().sum())
                    exact(sum(terms), sum(ref_terms))
                    for actual, expected in zip(torch.autograd.grad(sum(terms), weights),
                                                torch.autograd.grad(sum(ref_terms), refs), strict=True):
                        exact(actual, expected)

    def test_binding_has_no_checkpoint_or_parameter_state(self):
        ids = torch.ones(1, 2, dtype=torch.long)
        for mode in BANK_MODES:
            model = nn.Module()
            model.n_loops, model.narrow, model.stride, model.aux_ntp = 10, False, 1, 0.
            model.ffn = FastGroupedSwiGLUMoE(2, n_routed=5, top_k=3, route_act='sigmoid')
            before = model.state_dict()
            parameters = tuple(model.parameters())
            self.assertIsNone(attach(model, mode))
            self.assertEqual(model.ffn.bank_policy, mode.removeprefix('bank_'))
            self.assertEqual(tuple(model.state_dict()), tuple(before))
            model.load_state_dict(before, strict=True)
            self.assertTrue(all(a is b for a, b in zip(model.parameters(), parameters, strict=True)))
            with self.assertRaisesRegex(RuntimeError, 'CUDA GroupedMM'):
                training_bank(model.train().ffn, ids, 10)
            with torch.no_grad():
                self.assertIsNone(training_bank(model.ffn, ids, 10))
            self.assertIsNone(training_bank(model.eval().ffn, ids, 10))
            with self.assertRaises(ValueError):
                attach(model, mode)


class DeferBankTest(unittest.TestCase):
    def test_binding_strict_restore_and_defer_results_without_bank(self):
        x = torch.ones(1, 2, 2)
        for mode in DEFER_BANK_MODES:
            with self.subTest(mode=mode):
                model = SmallLoop()
                parent = model.state_dict()
                inherited = tuple(model.parameters())
                self.assertIsNone(attach(model, mode))
                self.assertEqual(model.ffn.bank_policy, mode.removeprefix('defer_'))
                self.assertEqual(model.ffn.bias_policy, 'defer')
                self.assertEqual(tuple(model.state_dict()), tuple(parent))
                self.assertTrue(all(a is b for a, b in zip(model.parameters(), inherited, strict=True)))
                with self.assertRaises(ValueError):
                    attach(model, 'defer')

                reference = SmallLoop()
                attach(reference, 'defer')
                reference.load_state_dict(parent, strict=True)
                with torch.no_grad():
                    self.assertIsNone(training_bank(model.ffn, x, model.n_loops))
                    for actual, expected in zip(model(x), reference(x), strict=True):
                        for value, target in zip(actual, expected, strict=True):
                            exact(value, target)
                    exact(model.ffn.expert_bias, reference.ffn.expert_bias)
                    exact(model.ffn.usage_ema, reference.ffn.usage_ema)

                restored = SmallLoop().eval()
                attach(restored, mode)
                restored.load_state_dict(model.state_dict(), strict=True)
                self.assertEqual(restored.ffn.bank_policy, model.ffn.bank_policy)
                self.assertEqual(restored.ffn.bias_policy, 'defer')
                self.assertIsNone(training_bank(restored.ffn, x, restored.n_loops))
                for actual, expected in zip(restored(x), model.eval()(x), strict=True):
                    for value, target in zip(actual, expected, strict=True):
                        exact(value, target)

    def test_binding_requires_shared_aux_free_bias(self):
        for mode in DEFER_BANK_MODES:
            for flag, value in (('aux_free', False), ('per_loop_bias', True)):
                model = SmallLoop()
                setattr(model.ffn, flag, value)
                with self.subTest(mode=mode, flag=flag), self.assertRaisesRegex(ValueError, 'shared aux-free'):
                    attach(model, mode)
                self.assertFalse(hasattr(model.ffn, 'bank_policy'))

    def test_loop_forward_passes_both_arguments_to_all_ten_ffns(self):
        identity = nn.Identity()
        source = SimpleNamespace(V6LeanLoopLM=nn.Module, PerTokenSourceMixer=None, RMSNorm=None,
                                 _flex_attn_compiled=lambda q, k, v, **kwargs: v,
                                 _softcap_12=None, get_d3_v6_configs=None, unit_rms=identity)
        spec = spec_from_file_location('_bank_test_arch', Path(__file__).with_name('v7_arch.py'))
        arch = module_from_spec(spec)
        with patch.dict(sys.modules, {'train_d3_v6_ceiling': source}):
            spec.loader.exec_module(arch)

        model = SmallLoop()
        model.rank = 0
        model.order, model.h, model.hkv, model.dh = 0, 1, 1, 2
        model.swa_loops, model.ref_set = (), {1}
        model.emb, model.nf, model.head = nn.Embedding(2, 2), identity, identity
        model.cos = model.sin = torch.zeros(1, 1, 2)
        model.body_layer_map, model.shared_stage_map = [0] * 9, [0] * 10
        model.n1 = model.n2 = [identity] * 10
        model.body_wq = model.body_wk = model.body_wv = [None]
        model.attn0_wq = model.attn0_wk = model.attn0_wv = None
        model.yn_raw = model.yn_src = model.attn0_wo = model.og_l0 = identity
        model.body_wo = model.og_body = [identity]
        model.q_gates = [nn.Linear(2, 1)] * 9
        model.slot_gates = [nn.Linear(2, 2)]
        model.tokmix_alpha_attn = model.tokmix_alpha_ffn = model.raw_scale = [1.] * 10
        model.tok_mixer_attn = model.tok_mixer_ffn = lambda t, sources: torch.zeros_like(sources[-1])
        model._proj_q = lambda x, *args: x.unsqueeze(1)
        model._proj_kv = lambda x, *args: (x.unsqueeze(1), x.unsqueeze(1))
        model._get_block_mask = lambda *args: None
        attach(model, 'defer_cached')
        ids = torch.zeros(1, 2, dtype=torch.long)
        bank = object()
        with (patch.object(arch, 'training_bank', return_value=bank) as make_bank,
              patch.object(model.ffn, 'snapshot_bias', wraps=model.ffn.snapshot_bias) as snapshot,
              patch.object(model.ffn, 'forward', side_effect=lambda x, **kwargs: (torch.zeros_like(x), None)) as ffn):
            arch.LoopA.forward(model, ids)
        make_bank.assert_called_once()
        snapshot.assert_called_once()
        self.assertEqual([call.kwargs['step_idx'] for call in ffn.call_args_list], list(range(10)))
        shared_snapshot = ffn.call_args_list[0].kwargs['bias_snapshot']
        for call in ffn.call_args_list:
            self.assertIs(call.kwargs['bank'], bank)
            self.assertIs(call.kwargs['bias_snapshot'], shared_snapshot)


if __name__ == '__main__':
    unittest.main()
