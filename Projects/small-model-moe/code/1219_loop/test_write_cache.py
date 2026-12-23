import unittest
from unittest.mock import patch

import torch

from model import build_model, model_config, native_sdpa
from write_cache import append, prefill
from write_policy import FULL, ROUNDS, forward_policy, write_transform


class WriteCacheTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('full')
        cfg.update(vocab=17, seq=9, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        self.net = build_model('full', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9],
                                 [9, 8, 7, 6, 5, 4, 3, 2, 1]])

    def test_three_chunks_match_full_sequence_and_use_compact_storage(self):
        for policy in (('024', '01359'), ('0', '0'), FULL):
            with self.subTest(policy=policy):
                prefix, initial = prefill(self.net, self.ids[:, :4], policy)
                first, middle = append(self.net, self.ids[:, 4:5], initial)
                rest, final = append(self.net, self.ids[:, 5:], middle)
                with torch.inference_mode():
                    reference = forward_policy(self.net, self.ids, policy)
                torch.testing.assert_close(torch.cat((prefix, first, rest), dim=1), reference,
                                           atol=2e-6, rtol=1e-5)
                self.assertFalse(rest.requires_grad)
                self.assertFalse(final.slots.requires_grad)
                slot_count = sum(map(len, policy))
                expected_mask = torch.tensor([[loop in table for loop in ROUNDS] for table in policy],
                                             dtype=torch.uint8)
                for length, cache in ((4, initial), (5, middle), (9, final)):
                    self.assertEqual(tuple(cache.slots.shape), (slot_count, 2, 1, length, 4))
                    self.assertEqual(cache.slots.dtype, torch.float32)
                    self.assertEqual(cache.slots.storage_offset(), 0)
                    self.assertTrue(cache.slots.is_contiguous())
                    torch.testing.assert_close(cache.write_mask, expected_mask)
                    self.assertEqual(cache.storage_bytes(), slot_count * 2 * length * 4 * 4 + 20)
                torch.testing.assert_close(final.slots[..., :4, :], initial.slots, rtol=0, atol=0)
                torch.testing.assert_close(final.slots[..., :5, :], middle.slots, rtol=0, atol=0)

    def test_slots_match_native_writes_on_intervened_branch(self):
        policy = ('024', '01359')
        reads = write_transform(*policy)
        expected_k, expected_v = [], []

        def capture(loop, q, k, values, mask, window, native):
            if str(loop) in policy[0]:
                expected_k.append(k)
            if str(loop) in policy[1]:
                expected_v.append(values if loop == 0 else values[..., self.net.dh:])
            return reads(loop, q, k, values, mask, window, native)

        cos, sin = self.net.cos, self.net.sin
        self.net.attention_transform = capture
        with torch.inference_mode():
            self.net(self.ids)
        expected = torch.stack(expected_k + expected_v)
        _, initial = prefill(self.net, self.ids[:, :4], policy)
        _, final = append(self.net, self.ids[:, 4:], initial)
        self.assertIs(self.net.attention_transform, capture)
        self.assertIs(self.net.cos, cos)
        self.assertIs(self.net.sin, sin)
        torch.testing.assert_close(final.slots, expected, atol=2e-6, rtol=1e-5)

    def test_append_uses_absolute_windows_and_v0_bypass(self):
        policy = ('02', '01')
        _, initial = prefill(self.net, self.ids[:, :4], policy)
        native_attend = self.net.attend
        seen = []

        def inspect(loop, q, k, values, mask, window, native=native_sdpa):
            def inspect_native(actual_q, actual_k, actual_values, actual_mask):
                distances = torch.arange(4, 9)[:, None] - torch.arange(9)[None, :]
                expected_mask = distances >= 0
                if window is not None:
                    expected_mask &= distances < window
                torch.testing.assert_close(actual_mask, expected_mask)
                torch.testing.assert_close(actual_values[..., :4, :4], initial.slots[2])
                if loop == 1:
                    torch.testing.assert_close(actual_k[..., :4, :], initial.slots[0])
                if loop == 2:
                    torch.testing.assert_close(actual_k[..., :4, :], initial.slots[1])
                    torch.testing.assert_close(actual_values[..., :4, 4:], initial.slots[3])
                seen.append(loop)
                return native(actual_q, actual_k, actual_values, actual_mask)

            return native_attend(loop, q, k, values, mask, window, inspect_native)

        with patch.object(self.net, 'attend', side_effect=inspect):
            append(self.net, self.ids[:, 4:], initial)
        self.assertEqual(seen, list(range(10)))


if __name__ == '__main__':
    unittest.main()
