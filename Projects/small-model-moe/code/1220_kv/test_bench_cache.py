import unittest

import torch

from bench_cache import combine_differences, differences, rotated_arms, summarize, verify
from model import build_model, model_config
from value_quant import make_plan


class BenchCacheTests(unittest.TestCase):
    def test_rotation_visits_each_order_and_wraps(self):
        arms = ('native', 'direct', 'matrix')
        rounds = [rotated_arms(arms, i) for i in range(4)]
        self.assertEqual(rounds, [arms, ('direct', 'matrix', 'native'),
                                 ('matrix', 'native', 'direct'), arms])
        for order in range(3):
            self.assertEqual({rounds[i][order] for i in range(3)}, set(arms))

    def test_differences_weight_logits_and_positions_over_uneven_chunks(self):
        prefill = torch.tensor([[[2., 0.], [1., 0.], [1., 0.]]])
        tail = torch.tensor([[[0., 2.]]])
        first = differences(prefill, prefill + 1)
        second = differences(tail, tail.flip(-1), kl=True)
        result = combine_differences([first, second])
        self.assertEqual(result['logit_count'], 8)
        self.assertEqual(result['mean_abs'], 10 / 8)
        self.assertEqual(result['max_abs'], 2)
        self.assertEqual(result['position_count'], 4)
        self.assertEqual(result['argmax_different'], 1)
        self.assertEqual(result['argmax_flip_rate'], 0.25)
        self.assertGreater(second['kl_mean'], 0)
        with self.assertRaises(AssertionError):
            differences(tail, tail.flip(-1), check=True)

    def test_timing_summary_retains_step_positions_and_round_statistics(self):
        runs = []
        for prefill, events, wall in ((3., [1., 8.], 12.), (7., [3., 4.], 8.)):
            runs.append({'prefill_event_ms': prefill, 'decode_event_ms': events,
                         'decode_event_total_ms': sum(events), 'decode_event_mean_ms': sum(events) / 2,
                         'decode_wall_group_ms': wall, 'decode_wall_mean_ms': wall / 2,
                         'decode_wall_ms_per_token': wall / 4, 'model_bytes': 10,
                         'prefill_peak_allocated_bytes': 12, 'decode_peak_allocated_bytes': 11})
        result = summarize(runs)
        self.assertEqual(result['prefill_event_ms']['median'], 5.)
        self.assertAlmostEqual(result['prefill_event_ms']['p95'], 6.8)
        self.assertEqual(result['decode_event_ms_pooled']['median'], 3.5)
        self.assertEqual([step['median'] for step in result['decode_event_ms_by_step']], [2., 6.])
        self.assertEqual(result['decode_event_mean_ms']['median'], 4.)
        self.assertEqual(result['decode_wall_mean_ms']['median'], 5.)

    def test_micro_model_verifies_native_and_quantized_cache(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=8, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            net = build_model('v6', cfg).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
        source = torch.eye(16, dtype=torch.float64).repeat(2, 1, 1)
        source[:, :8, 8:] = 0.25 * torch.eye(8)
        source[:, 8:, :8] = source[:, :8, 8:].transpose(-1, -2)
        stats = {write: {'source': source} for write in (4, 6)}
        for plan in (None, make_plan(stats, 'matrix', 3)):
            with self.subTest(quantized=plan is not None):
                result = verify(net, ids, plan, decode_count=2)
                self.assertEqual(result['cache']['t'], 8)
                self.assertEqual(result['cache']['nbytes'], result['cache']['logical_bytes'])
                self.assertEqual(result['cache']['nbytes'], sum(b['bytes'] for b in result['cache']['buffers'].values()))
                self.assertLess(result['prefill_logical_bytes'], result['cache']['nbytes'])
                self.assertEqual(result['full_prefill']['position_count'], 16)
                self.assertEqual(result['chunked_same_shape']['position_count'], 16)
                self.assertEqual(result['decode_vs_full']['position_count'], 4)
                self.assertEqual([entry['position_count'] for entry in result['chunked_by_position_block']], [12, 2, 2])
                self.assertEqual('F4_packed' in result['cache']['buffers'], plan is not None)
                self.assertEqual(result['cache']['plan_bytes'] > 0, plan is not None)
                self.assertIsNone(net.attention_transform)


if __name__ == '__main__':
    unittest.main()
