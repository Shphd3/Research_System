import unittest

import numpy as np
import torch

from paired_read import at_position, measure_batch, pairs, query_weights, swap_delta
from model import build_model, model_config, native_sdpa


class PairedReadTests(unittest.TestCase):
    def test_first_question_latest_sources_and_missing_positive_control(self):
        rows = np.ones((3, 72), dtype=np.int64)
        for position in (12, 20, 51, 64, 68):
            rows[:2, position - 2:position + 1] = (3, 4, 7)
        for position in (10, 30):
            rows[:2, position - 2:position + 1] = (5, 6, 7)
        rows[:2, 38:41] = (5, 52, 7)
        rows[1, 40] = 8
        rows[1, 46:49] = (8, 52, 8)
        rows[2, 62:65] = (3, 4, 7)
        buckets = np.zeros(53, dtype=np.int64)
        buckets[[7, 8, 52]] = 1
        result = pairs(rows, buckets, (0, 52))
        expected = dict(row=[0, 1], i=[20, 20], j=[30, 30], t=[64, 64], x=[7, 7], m=[-1, 48])
        for key, values in expected.items():
            np.testing.assert_array_equal(result[key], values)
        self.assertEqual(pairs(rows[2:], buckets, (0, 52))['row'].size, 0)

    def test_swap_formula_matches_native_with_explicit_swap_and_causal_mask(self):
        generator = torch.Generator().manual_seed(41)
        q = torch.randn(2, 4, 6, 2, generator=generator)
        k = torch.randn(2, 2, 6, 2, generator=generator)
        v = torch.randn(2, 2, 6, 2, generator=generator)
        query, i, j = torch.tensor([3, 4]), torch.tensor([0, 2]), torch.tensor([2, 1])
        batch = torch.arange(2)
        weights = query_weights(q, k, query)
        future = torch.arange(6) > query[:, None]
        self.assertEqual(torch.count_nonzero(weights.masked_select(future[:, None])).item(), 0)
        expected = v.clone()
        expected[batch, :, i] = v[batch, :, j]
        expected[batch, :, j] = v[batch, :, i]
        base_read = at_position(native_sdpa(q, k, v, None), query)
        swap_read = at_position(native_sdpa(q, k, expected, None), query)
        delta = swap_delta(weights, v.repeat_interleave(2, dim=1), i, j)
        torch.testing.assert_close(base_read + delta, swap_read)
        self.assertFalse(torch.equal(weights[:, 0], weights[:, 1]))

    def test_replays_ignore_future_and_restore_hook(self):
        cfg = model_config('v6')
        cfg.update(vocab=17, seq=10, d_model=8, n_heads=4, n_kv_heads=2, head_dim=2,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            net = build_model('v6', cfg).eval()

        def original_hook(loop, q, k, v, mask, window, native):
            return native(q, k, v, mask)

        net.attention_transform = original_hook
        ids = torch.tensor([[1, 2, 7, 3, 4, 7, 5, 7, 8, 9], [6, 2, 7, 3, 4, 7, 6, 7, 8, 9]])
        i, j, t, x, m = (torch.tensor(values) for values in ([5, 5], [2, 2], [7, 7], [7, 7], [-1, 4]))
        result = measure_batch(net, ids, i, j, t, x, m)
        self.assertIs(net.attention_transform, original_hook)
        torch.testing.assert_close(result['V0_pair_max_abs'], torch.zeros(2), rtol=0, atol=0)
        torch.testing.assert_close(result['V0_swap_max_abs'], torch.zeros(2), rtol=0, atol=0)
        torch.testing.assert_close(result['nll'][:, 2], result['nll'][:, 0], rtol=0, atol=0)
        self.assertTrue(torch.isnan(result['nll'][0, 3]))
        self.assertTrue(torch.isnan(result['correct_prob'][0, 3]))
        self.assertTrue(torch.isfinite(result['nll'][1]).all())

        changed = ids.clone()
        changed[:, 7:] = torch.tensor([10, 11, 12])
        changed_result = measure_batch(net, changed, i, j, t, x, m)
        for key, value in result.items():
            torch.testing.assert_close(changed_result[key], value, equal_nan=True)
        self.assertIs(net.attention_transform, original_hook)


if __name__ == '__main__':
    unittest.main()
