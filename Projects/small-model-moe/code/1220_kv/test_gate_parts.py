import unittest
from unittest.mock import patch

import torch

from cond_value import fit_stats, pair_gram, regression
from gate_parts import SOURCE_COUNTS, fit, plan
from model import build_model, model_config
from v6cache import materialized
from value_quant import make_plan


class GatePartsTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        head_dim = 8
        cfg.update(vocab=128, seq=6, d_model=2 * head_dim, n_heads=4, n_kv_heads=2, head_dim=head_dim,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(352)
            self.net = build_model('v6', cfg).eval()
            self.latest = build_model('latest', cfg).eval()
        self.ids = torch.arange(1, 121).reshape(24, 5)
        self.rows = self.ids.numpy()

    def test_ill_conditioned_gram_recombines_in_normal_equations(self):
        # Just eight distinct tokens for eight input dimensions.
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(352)
            net = build_model('v6', cfg).eval()
        rows = torch.tensor([[1, 2, 3, 4, 5], [6, 4, 3, 2, 1], [1, 8, 3, 9, 4]]).numpy()
        stats = fit_stats(net, rows, batch=2, device='cpu')
        for write, item in fit(net, rows, stats, batch=2, device='cpu').items():
            xx = stats[write]['source'][:, :8, :8]
            xy = stats[write]['source'][:, :8, 8:]
            ridge = 1e-5 * xx.diagonal(dim1=-1, dim2=-2).mean(-1)
            regularized = xx + ridge[:, None, None] * torch.eye(8, dtype=xx.dtype)
            combined = item['shallow'].double() + item['others'].double()
            self.assertLess(float((regularized @ combined - xy).norm() / xy.norm()), 2e-6)

    def test_constant_gate_recovers_uniform_coefficient_and_ridge_matrix(self):
        stats = fit_stats(self.net, self.rows, batch=2, device='cpu')
        actual = fit(self.net, self.rows, stats, batch=2, device='cpu')
        for write, slots in SOURCE_COUNTS.items():
            item = actual[write]
            torch.testing.assert_close(item['mean_gate'], torch.full((2, 1, 1), 1 / slots), rtol=0, atol=0)
            torch.testing.assert_close(item['mean_gate'], item['uniform'], rtol=0, atol=0)
            torch.testing.assert_close(item['std_gate'], torch.zeros((2, 1, 1)), rtol=0, atol=0)
            d = self.net.dh
            xx = stats[write]['source'][:, :d, :d]
            ridge = 1e-5 * xx.diagonal(dim1=-2, dim2=-1).mean(-1)
            expected = torch.linalg.solve(xx + ridge[:, None, None] * torch.eye(d, dtype=xx.dtype), xx / slots)
            torch.testing.assert_close(item['shallow'], expected.float(), atol=2e-6, rtol=2e-5)
            self.assertLess(item['check'].item(), 2e-6)

    @torch.inference_mode()
    def test_batched_variable_gate_matches_recomputed_components_and_restores_hooks(self):
        net = self.net
        rng = torch.Generator().manual_seed(73)
        for layer in net.slot_gates:
            layer.weight.copy_(torch.randn(layer.weight.shape, generator=rng) * 0.2)
        stats = fit_stats(net, self.rows, batch=2, device='cpu')
        seen = {write: [] for write in SOURCE_COUNTS}

        def attention(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        def fusion(loop, v0, raw_slots, gates, fused):
            if loop in seen:
                seen[loop].append((v0, gates[..., 0], fused))
            return fused

        net.attention_transform, net.fusion_transform = attention, fusion
        for ids in self.ids.split(2):
            net(ids)
        actual = fit(net, self.rows, stats, batch=2, device='cpu')
        self.assertIs(net.attention_transform, attention)
        self.assertIs(net.fusion_transform, fusion)
        baseline = make_plan(stats, 'matrix', 3)
        for write, batches in seen.items():
            item = actual[write]
            for name, use_other in (('shallow', False), ('others', True)):
                blocks = []
                for v0, gate, fused in batches:
                    component = gate[..., None] * v0
                    blocks.append(pair_gram(v0, fused - component if use_other else component))
                expected = regression(torch.stack(blocks).sum(0), True)[0].float()
                self.assertEqual(item[name].shape, (net.hkv, net.dh, net.dh))
                self.assertEqual(item[name].device.type, 'cpu')
                torch.testing.assert_close(item[name], expected, rtol=0, atol=0)
            gate = torch.cat([block[1] for block in batches]).transpose(0, 1).flatten(1)
            torch.testing.assert_close(item['mean_gate'].flatten(), gate.double().mean(-1).float())
            torch.testing.assert_close(item['std_gate'].flatten(), gate.double().std(-1, correction=0).float())
            self.assertTrue((item['std_gate'] > 0).all())
            torch.testing.assert_close(item['shallow'] + item['others'], baseline[write]['B'],
                                       atol=2e-6, rtol=2e-5)
        original_stats = {write: stats[write]['source'].clone() for write in SOURCE_COUNTS}
        for mode in ('shallow', 'others', 'mean_gate', 'uniform'):
            selected = plan(stats, actual, mode, rotate=False)
            for write in SOURCE_COUNTS:
                self.assertIsNone(selected[write]['H'])
                torch.testing.assert_close(selected[write]['B'], actual[write][mode], rtol=0, atol=0)
                torch.testing.assert_close(stats[write]['source'], original_stats[write], rtol=0, atol=0)
            self.assertTrue(torch.isfinite(materialized(net, self.ids, selected)).all())

    def test_wrong_gram_missing_gates_and_forward_failure_restore_hooks(self):
        net = self.net
        stats = fit_stats(net, self.rows, batch=2, device='cpu')

        def sentinel(*args):
            raise AssertionError('Original hook should not run during native calibration')

        net.attention_transform = net.fusion_transform = sentinel
        wrong = {**stats, 4: {'source': stats[4]['source'] * 2}}
        with self.assertRaisesRegex(AssertionError, 'L4 source Gram'):
            fit(net, self.rows, wrong, batch=2, device='cpu')
        with patch.object(net, 'forward', side_effect=RuntimeError('forced failure')):
            with self.assertRaisesRegex(RuntimeError, 'forced failure'):
                fit(net, self.rows, stats, batch=2, device='cpu')
        self.assertIs(net.attention_transform, sentinel)
        self.assertIs(net.fusion_transform, sentinel)
        self.latest.fusion_transform = sentinel
        with self.assertRaisesRegex(ValueError, 'no V6 fusion gates'):
            fit(self.latest, self.rows, stats, batch=2, device='cpu')
        self.assertIs(self.latest.fusion_transform, sentinel)
        net.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            fit(net, self.rows, stats, batch=2, device='cpu')


if __name__ == '__main__':
    unittest.main()
