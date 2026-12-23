import unittest
from unittest.mock import patch

import torch

import distance
from v6score import build_model
from model import model_config, native_sdpa
from v6cache import materialized


class DistanceTests(unittest.TestCase):
    def test_explicit_per_query_replacement_and_address_truncation(self):
        rng = torch.Generator().manual_seed(62)
        length, d = 7, 2
        q = torch.randn(1, 4, length, d, generator=rng)
        k = torch.randn(1, 2, length, d, generator=rng).half().float()
        values = torch.randn(1, 2, length, 2 * d, generator=rng).half().float()
        b = torch.tensor([[[1., 2.], [0., -1.]], [[-1., 0.], [2., 1.]]])
        causal, keep = distance.history_masks(length, history=3, sinks=1, device='cpu')
        positions = torch.arange(length)
        for window in (None, 3, 5):
            mask = None if window is None else causal & (positions[:, None] - positions < window)
            original = native_sdpa(q, k, values, mask)
            for mode in ('zero', 'identity', 'matrix', 'truncate'):
                with self.subTest(mode=mode, window=window):
                    expected = torch.empty_like(original)
                    for head in range(4):
                        bank = head // 2
                        for t in range(length):
                            visible = [j for j in range(t + 1) if window is None or t - j < window]
                            near = [j for j in visible if j == 0 or t - j <= 2]
                            addresses = near if mode == 'truncate' else visible
                            scores = (k[0, bank, addresses] @ q[0, head, t]) / d ** 0.5
                            entries = values[0, bank, addresses].clone()
                            for i, j in enumerate(addresses):
                                if j in near:
                                    continue
                                if mode == 'zero':
                                    entries[i, d:] = 0
                                elif mode == 'identity':
                                    entries[i, d:] = entries[i, :d]
                                elif mode == 'matrix':
                                    entries[i, d:] = entries[i, :d] @ b[bank]
                            expected[0, head, t] = scores.softmax(0) @ entries
                    actual = distance.read_limited(q, k, values, mask, native_sdpa, causal, keep, mode, b)
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(actual[..., :4, :], original[..., :4, :], atol=0, rtol=0)
                    if mode != 'truncate':
                        torch.testing.assert_close(actual[..., :d], original[..., :d], atol=0, rtol=0)

    def test_identity_when_fused_is_v0_and_future_is_excluded(self):
        q = torch.zeros(1, 4, 5, 2)
        k = torch.zeros(1, 2, 5, 2)
        values = torch.arange(20, dtype=torch.float32).reshape(1, 2, 5, 2)
        causal, keep = distance.history_masks(5, history=1, sinks=1, device='cpu')
        dual = torch.cat((values, values), dim=-1)
        first = distance.read_limited(q, k, dual, None, native_sdpa, causal, keep, 'identity')
        torch.testing.assert_close(first, native_sdpa(q, k, dual, None), atol=0, rtol=0)
        changed = dual.clone()
        changed[..., 4, :] = 900
        second = distance.read_limited(q, k, changed, None, native_sdpa, causal, keep, 'zero')
        expected = distance.read_limited(q, k, dual, None, native_sdpa, causal, keep, 'zero')
        torch.testing.assert_close(second[..., :4, :], expected[..., :4, :], atol=0, rtol=0)

    def test_capacity_formula_and_persistent_bound_at_every_position(self):
        for d in (32, 128):
            capacity = 137
            packed_bytes = 3 * d // 8 + 2
            history = distance.matched_history(capacity, d)
            self.assertLessEqual(history * 2 * d, capacity * packed_bytes)
            self.assertGreater((history + 1) * 2 * d, capacity * packed_bytes)
            positions = torch.arange(capacity + 1)
            past = positions[None, :] < positions[:, None]
            for sinks in (0, 1, 4):
                _, keep = distance.history_masks(capacity + 1, history, sinks, 'cpu')
                live = (keep & past).sum(dim=-1)
                torch.testing.assert_close(live, positions.clamp(max=history), atol=0, rtol=0)
                self.assertTrue((live * 2 * d <= capacity * packed_bytes).all())
                self.assertTrue(keep.diagonal().all())

    def test_model_replay_scope_and_hook_restoration(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=8, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            net = build_model('v6', cfg).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        net.attention_transform = passthrough
        native = materialized(net, ids)
        torch.testing.assert_close(distance.forward(net, ids, 'native'), native, atol=0, rtol=0)
        for mode in ('truncate', 'zero', 'identity'):
            result = distance.forward(net, ids, mode, history=7, sinks=0)
            torch.testing.assert_close(result, native, atol=0, rtol=0)

        with patch.object(distance, 'read_limited', wraps=distance.read_limited) as reads:
            distance.forward(net, ids, 'zero', history=1, writes=(6,))
            self.assertEqual(reads.call_count, 4)
            self.assertEqual([call.args[3] is None for call in reads.call_args_list], [False, True, False, True])
        with patch.object(distance, 'read_limited', wraps=distance.read_limited) as reads:
            distance.forward(net, ids, 'truncate', history=1, writes=(4,))
            self.assertEqual(reads.call_count, 1)
            self.assertIsNone(reads.call_args.args[3])
        self.assertIs(net.attention_transform, passthrough)

        with patch.object(distance, 'read_limited', side_effect=RuntimeError('read failed')):
            with self.assertRaisesRegex(RuntimeError, 'read failed'):
                distance.forward(net, ids, 'zero', history=1)
        self.assertIs(net.attention_transform, passthrough)


if __name__ == '__main__':
    unittest.main()
