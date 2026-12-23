import unittest
from unittest.mock import patch

import torch

import budget
from cond_value import pair_gram
from model import build_model, model_config, native_sdpa
from v6cache import materialized
import value_quant as vq


class BudgetTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(31)
        x, y = torch.randn(2, 3, 2, 12, 8, generator=rng, dtype=torch.float64)
        self.stats = {4: {'source': pair_gram(x, y)}, 6: {'source': pair_gram(x, y + 0.3 * x)}}

    def test_reduced_endpoints_weighted_error_and_compact_factors(self):
        scalar = vq.make_plan(self.stats, 'scalar', 3)
        matrix = vq.make_plan(self.stats, 'matrix', 3)
        by_rank = [budget.reduced(self.stats, k) for k in range(9)]
        eye = torch.eye(8, dtype=torch.float64)
        for write, record in self.stats.items():
            xx = record['source'][:, :8, :8]
            ridge = 1e-5 * xx.diagonal(dim1=-2, dim2=-1).mean(-1)
            chol_t = torch.linalg.cholesky(xx + ridge[:, None, None] * eye).transpose(-2, -1)
            expected = matrix[write]['B'].double()
            errors = []
            for k, fitted in enumerate(by_rank):
                a, u, right = fitted[write]
                self.assertEqual(tuple(t.shape for t in (a, u, right)), ((2, 1, 1), (2, 8, k), (2, k, 8)))
                for tensor in (a, u, right):
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(tensor.is_contiguous())
                    self.assertEqual(tensor.storage_offset(), 0)
                    self.assertEqual(tensor.untyped_storage().nbytes(), 4 * tensor.numel())
                torch.testing.assert_close(a, scalar[write]['B'], rtol=0, atol=0)
                candidate = a.double() * eye + u.double() @ right.double()
                errors.append((chol_t @ (candidate - expected)).square().sum(dim=(-2, -1)))
            torch.testing.assert_close(candidate, expected, atol=1e-7, rtol=1e-6)
            self.assertTrue((torch.stack(errors).diff(dim=0) <= 1e-10).all())

    def test_factored_plan_bytes_and_gqa_prediction(self):
        low = budget.build(self.stats, 'rank1')
        matrix = budget.build(self.stats, 'matrix')
        self.assertLess(budget.nbytes(low), budget.nbytes(matrix))
        moved = budget.move(matrix, 'cpu')
        self.assertIs(moved[4]['U'], moved[4]['D'])
        self.assertIs(moved[4]['levels'], moved[6]['levels'])
        shared = torch.empty(8)
        self.assertEqual(budget.nbytes({4: {'tensor': shared[:4]}, 6: {'tensor': shared[4:]}}), 32)
        item = low[4]
        a, u, right = item['factors']
        self.assertIsNone(item['U'])
        self.assertIsNone(item['D'])
        x = torch.randn(2, 4, 3, 8, generator=torch.Generator().manual_seed(32))
        expected = torch.stack([x[:, head] * a[head // 2] + (x[:, head] @ u[head // 2]) @ right[head // 2]
                                for head in range(4)], dim=1)
        actual = budget.restore(x, torch.zeros_like(x), item)
        torch.testing.assert_close(actual, expected)
        v0 = x[:, ::2]
        fused = torch.randn(v0.shape, generator=torch.Generator().manual_seed(33))
        expected_codes, expected_scale = vq.encode(v0, fused - (v0 * a + (v0 @ u) @ right),
                                                   {**item, 'B': None})
        codes, scale = budget.encode(v0, fused, item)
        torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
        torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)

    def make_net(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(52)
            return build_model('v6', cfg).eval()

    def test_materialized_bit_alignment_and_single_write(self):
        net = self.make_net()
        ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])

        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        net.attention_transform = passthrough
        torch.testing.assert_close(budget.forward(net, ids, None), materialized(net, ids), rtol=0, atol=0)
        for mode in ('direct', 'scalar', 'matrix'):
            for stats in (self.stats, {6: self.stats[6]}):
                with self.subTest(mode=mode, writes=tuple(stats)):
                    expected = materialized(net, ids, vq.make_plan(stats, mode, 3))
                    actual = budget.forward(net, ids, budget.build(stats, mode))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertIs(net.attention_transform, passthrough)
        expected = budget.forward(net, ids, budget.build(self.stats, 'scalar'))
        torch.testing.assert_close(budget.forward(net, ids, budget.build(self.stats, 'rank0')),
                                   expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_k_only_quantizes_post_rope_keys_once_and_preserves_values(self):
        net = self.make_net()
        ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        attend = net.attend
        readers = {4, 5, 6, 7, 8, 9}
        for rotate in (False, True):
            measured = []
            item = vq.make_plan(self.stats, 'direct', 3, rotate=rotate)[4]

            def passthrough(loop, q, k, values, mask, window, native):
                return native(q, k, values, mask)

            def observe(loop, q, k, values, mask, window, native=native_sdpa):
                def check(query, key, value, used_mask):
                    if loop in readers:
                        expected = vq.decode(*vq.encode(k, k, item), item)
                        if rotate:
                            expected = expected @ item['H'].T
                    else:
                        expected = k.half().float()
                    torch.testing.assert_close(key, expected, rtol=0, atol=0)
                    torch.testing.assert_close(value, values.half().float(), rtol=0, atol=0)
                    self.assertIs(used_mask, mask)
                    measured.append(loop)
                    return native(query, key, value, used_mask)

                return attend(loop, q, k, values, mask, window, check)

            net.attention_transform = passthrough
            with patch.object(net, 'attend', new=observe):
                self.assertTrue(torch.isfinite(budget.K_only(net, ids, rotate=rotate)).all())
            self.assertEqual(measured, list(range(10)))
            self.assertIs(net.attention_transform, passthrough)

        net.attention_transform = None
        with patch.object(vq, 'encode', wraps=vq.encode) as calls:
            budget.K_only(net, ids)
        self.assertEqual(calls.call_count, 2)
        self.assertIsNone(net.attention_transform)


if __name__ == '__main__':
    unittest.main()
