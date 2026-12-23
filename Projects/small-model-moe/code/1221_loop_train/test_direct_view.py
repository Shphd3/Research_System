"""CPU checks using the actual V7 FFN and the existing Top3 trace."""

import unittest

import torch
from torch import nn

import direct_view
from evaluate_history import trace_forward
from route import DeltaView
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


class Model(nn.Module):
    def __init__(self, mode, per_loop=True):
        super().__init__()
        self.n_loops = 10
        self.calls = 0
        self.forward_loops = 10
        self.fail = False
        self.ffn = FastGroupedSwiGLUMoE(1, n_routed=4, d_expert=1, top_k=3, max_loops=10,
                                       aux_free=True, route_act='sigmoid', per_loop_bias=per_loop)
        if mode != 'native':
            self.ffn.delta_view = DeltaView(1, 4, mode)
        with torch.no_grad():
            for gate in self.ffn.gates:
                gate.weight.copy_(torch.tensor([[2.], [1.], [.5], [.25]]))
            for weight in (self.ffn.w1, self.ffn.w2, self.ffn.w3):
                weight.zero_()
            if per_loop:
                self.ffn.expert_bias[8, 3] = .2
                self.ffn.expert_bias[9, 2] = .2
            else:
                self.ffn.expert_bias[3] = .2
            if mode != 'native':
                a = self.ffn.delta_view.A
                a[0, 0, 0], a[0, 2, 0], a[1, 1, 0] = .5, 8., 2.
        self.eval()

    def forward(self, ids):
        self.calls += 1
        x = ids.float().unsqueeze(-1)
        for step in range(self.forward_loops):
            if self.fail and step == 9:
                raise RuntimeError('forward failure')
            kwargs = {'delta': x} if hasattr(self.ffn, 'delta_view') and step in (8, 9) else {}
            out, aux = self.ffn(x, step_idx=step, **kwargs)
            x = x + out
        return x, aux


class DirectViewTest(unittest.TestCase):
    def test_modes_match_actual_trace_and_use_biased_reference(self):
        ids = torch.ones((2, 3), dtype=torch.long)
        for per_loop in (False, True):
            for mode in ('native', 'view', 'pick', 'gain', 'coupled'):
                with self.subTest(mode=mode, per_loop=per_loop):
                    model = Model(mode, per_loop)
                    state = {k: v.clone() for k, v in model.state_dict().items()}
                    rng = torch.random.get_rng_state()
                    with torch.inference_mode():
                        expected, original_trace = trace_forward(model, ids, 4, 10)
                        with direct_view.capture(True, mode) as audit:
                            output, captured_trace = direct_view.trace_batch(trace_forward, model, ids, 4, 10)
                    self.assertEqual(model.calls, 2)
                    for actual, want in zip(output, expected, strict=True):
                        self.assertTrue(torch.equal(actual, want))
                    self.assertTrue(torch.equal(captured_trace, original_trace))
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                    for name, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, state[name]))
                    report = audit.report()
                    l8, l9 = report['L8'], report['L9']
                    self.assertEqual((l8['positions'], l8['selected_pairs']), (6, 18))
                    score = mode in ('pick', 'gain', 'coupled')
                    self.assertEqual((l8['top3_set_changed'], l8['top1_changed']), (6, 6) if score else (0, 0))
                    self.assertEqual((l9['top3_set_changed'], l9['top1_changed']), (0, 6) if score else (0, 0))
                    change = {'native': 0., 'pick': 0., 'view': .25, 'gain': 64.25, 'coupled': 64.25}[mode]
                    self.assertEqual(l8['input_delta_sq_sum'], 6 * change)
                    self.assertEqual(l8['input_base_sq_sum'], 18.)
                    self.assertAlmostEqual(l8['input_relative_norm'], (change / 3) ** .5)

    def test_uses_pair_energy_sums_across_batches(self):
        model = Model('view')
        with torch.inference_mode(), direct_view.capture(True, 'view') as audit:
            for ids in (torch.ones((1, 2), dtype=torch.long), torch.full((1, 1), 2, dtype=torch.long)):
                direct_view.trace_batch(trace_forward, model, ids, 4, 10)
        l8 = audit.report()['L8']
        self.assertEqual(l8['positions'], 3)
        self.assertEqual(l8['input_base_sq_sum'], 18.)
        self.assertEqual(l8['input_delta_sq_sum'], 1.5)
        self.assertAlmostEqual(l8['input_relative_norm'], (1.5 / 18) ** .5)

    def test_failing_forward_and_missing_head_remove_hooks(self):
        ids = torch.ones((1, 2), dtype=torch.long)
        original_topk = torch.Tensor.topk
        for loops, fail, error, message in ((10, True, RuntimeError, 'forward failure'),
                                             (9, False, ValueError, 'Top3')):
            model = Model('coupled')
            model.forward_loops, model.fail = loops, fail
            with self.assertRaisesRegex(error, message), torch.inference_mode(), direct_view.capture(True, 'coupled'):
                direct_view.trace_batch(trace_forward, model, ids, 4, 10)
            self.assertFalse(model.ffn._forward_pre_hooks)
            for gate in model.ffn.gates:
                self.assertFalse(gate._forward_hooks)
            self.assertIs(torch.Tensor.topk, original_topk)
            model.forward_loops, model.fail = 10, False
            with torch.inference_mode(), direct_view.capture(False, 'coupled') as audit:
                _, trace = direct_view.trace_batch(trace_forward, model, ids, 4, 10)
            self.assertIsNone(audit)
            self.assertEqual(trace.shape, (1, 2, 10, 3))


if __name__ == '__main__':
    unittest.main()
