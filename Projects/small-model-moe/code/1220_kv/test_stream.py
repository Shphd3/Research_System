import os
import unittest
from unittest.mock import patch

import torch

import budget
import neighbor
from packed_read import reference_read
import stream
import value_quant as vq
import v6cache
from model import build_model, model_config


def unpack_reference(codes, scale, levels):
    return vq.decode(codes, scale, {'bits': 3, 'levels': levels})


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = os.environ.get('STREAM_TEST_THREADS')
        if threads is not None:
            previous = torch.get_num_threads()
            torch.set_num_threads(int(threads))
            cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=23, seq=10, d_model=16, n_heads=8, n_kv_heads=4, head_dim=32,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(711)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
        gram = torch.eye(64, dtype=torch.float64).repeat(4, 1, 1)
        transform = 0.2 * torch.eye(32) + 0.1 * torch.eye(32).roll(1, dims=1)
        gram[:, :32, 32:] = transform
        gram[:, 32:, :32] = transform.T
        self.stats = {write: {'source': gram} for write in (4, 6)}

    def test_torch_matches_original_stream_cache_through_ring_wrap(self):
        for mode in ('native', 'matrix'):
            with self.subTest(mode=mode):
                old_plan = None if mode == 'native' else vq.make_plan(self.stats, mode, 3)
                plan = None if mode == 'native' else budget.build(self.stats, mode)
                reference = v6cache.create(self.net, 2, 8, 'cpu', old_plan)
                candidate = stream.create(self.net, 2, 8, 'cpu', plan)
                for chunk in self.ids.split((3, 1, 3, 1), dim=1):
                    expected = v6cache.step(self.net, chunk, reference)
                    actual = stream.append(self.net, chunk, candidate)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(candidate.t, 8)
                self.assertEqual(candidate.logical_bytes(), candidate.nbytes())
                self.assertEqual(candidate.nbytes(), reference.nbytes())
                self.assertEqual(candidate.plan_bytes(), budget.nbytes(plan))
                for name, tensor in reference.buffers.items():
                    torch.testing.assert_close(candidate.buffers[name], tensor, rtol=0, atol=0)

    def test_full_prefill_matches_budget_for_scalar_rank_affine_and_bit_widths(self):
        affine = neighbor.affine(self.net, self.ids.numpy(), batch=1, device='cpu')
        plain_cases = [budget.build(self.stats, mode, bits)
                       for mode, bits in (('scalar', 3), ('rank4', 3), ('bare', 2),
                                          ('direct', 4), ('matrix', 8))]
        for index, plan in enumerate((*plain_cases, affine)):
            with self.subTest(plan=index):
                cache = stream.create(self.net, 2, 8, 'cpu', budget.move(plan, 'cpu'))
                actual = stream.append(self.net, self.ids, cache)
                expected = budget.forward(self.net, self.ids, plan)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(cache.plan_bytes(), budget.nbytes(plan))
                self.assertEqual(cache.logical_bytes(), cache.nbytes())

    def test_same_chunk_unpack_is_exact_with_reference_decoder(self):
        plan = budget.build(self.stats, 'rank4')
        with patch('stream.unpack3', side_effect=unpack_reference) as decode_calls:
            report = stream.compare(self.net, self.ids, plan, decode=2, mode='unpack')
        self.assertEqual(decode_calls.call_count, 8)
        self.assertEqual(report['total']['position_count'], 16)
        self.assertEqual(report['total']['max_abs'], 0)
        self.assertEqual(report['total']['kl_mean'], 0)
        self.assertEqual([row['end'] for row in report['steps']], [6, 7, 8])
        self.assertTrue(all(value == 0 for value in report['buffer_different'].values()))
        self.assertEqual(report['candidate_cache']['plan_bytes'], budget.nbytes(plan))

    def test_fused_token_passes_real_views_and_only_visible_keys(self):
        calls = []

        def inspect(q, k, v0, f, scale=None, levels=None):
            self.assertEqual(q.shape, (2, 8, 1, 32))
            self.assertEqual(k.dtype, torch.float16)
            self.assertEqual(v0.dtype, torch.float16)
            self.assertEqual(k.shape, v0.shape)
            self.assertEqual(k.stride(1), 8 * 32)
            self.assertEqual(k.storage_offset(), v0.storage_offset())
            if scale is None:
                self.assertEqual(f.dtype, torch.float16)
                self.assertEqual(f.shape, k.shape)
            else:
                self.assertEqual(f.dtype, torch.uint8)
                self.assertEqual(f.shape, (*k.shape[:-1], 12))
                self.assertEqual(f.stride(1), 8 * 12)
                self.assertEqual(scale.dtype, torch.float16)
                self.assertEqual(scale.shape, (*k.shape[:-1], 1))
            calls.append((k.shape[-2], k.storage_offset(), scale is not None))
            return reference_read(q, k, v0, f, scale, levels)

        for plan in (None, budget.build({6: self.stats[6]}, 'matrix')):
            with self.subTest(quantized=plan is not None):
                calls.clear()
                with patch('stream.read_one', new=inspect), patch('stream.unpack3', new=unpack_reference):
                    report = stream.compare(self.net, self.ids, plan, decode=2, mode='fused')
                self.assertEqual([(length, offset) for length, offset, _ in calls],
                                 [(7, 0), (3, 128), (3, 128), (7, 0), (3, 128), (7, 0),
                                  (8, 0), (3, 160), (3, 160), (8, 0), (3, 160), (8, 0)])
                self.assertEqual([packed for _, _, packed in calls],
                                 ([False, False] + [plan is not None] * 4) * 2)
                self.assertLess(report['total']['max_abs'], 1e-5)
                self.assertEqual(report['full_prefill']['mode_vs_torch']['max_abs'], 0)

    def test_failed_forward_restores_hook_rope_and_live_rings(self):
        plan = budget.build(self.stats, 'matrix')
        cache = stream.create(self.net, 2, 8, 'cpu', plan)
        cos, sin = self.net.cos, self.net.sin

        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        self.net.attention_transform = passthrough
        stream.append(self.net, self.ids[:, :3], cache)
        rings = {name: cache.buffers[name].clone() for name in ('K0', 'K1', 'K2', 'F1', 'F2')}
        with patch.object(self.net.head, 'forward', side_effect=RuntimeError('forced')):
            with self.assertRaisesRegex(RuntimeError, 'forced'):
                stream.append(self.net, self.ids[:, 3:5], cache)
        self.assertEqual(cache.t, 3)
        for name, expected in rings.items():
            torch.testing.assert_close(cache.buffers[name], expected, rtol=0, atol=0)
        self.assertIs(self.net.attention_transform, passthrough)
        self.assertIs(self.net.cos, cos)
        self.assertIs(self.net.sin, sin)
        stream.append(self.net, self.ids[:, 3:], cache)
        self.assertEqual(cache.t, 8)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            stream.append(self.net, self.ids[:, :1], cache)
        self.assertEqual(cache.t, 8)


if __name__ == '__main__':
    unittest.main()
