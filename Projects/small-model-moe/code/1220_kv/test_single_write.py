import unittest
from unittest.mock import patch

import torch

import budget
import single_write
import value_quant as vq
from model import build_model, model_config, native_sdpa
from v6cache import materialized


class SingleWriteTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(137)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [5, 3, 2, 4, 1]])

    def test_empty_and_full_match_existing_replays_exactly(self):
        torch.testing.assert_close(single_write.keys(self.net, self.ids, ()),
                                   materialized(self.net, self.ids), rtol=0, atol=0)
        for rotate in (False, True):
            with self.subTest(rotate=rotate):
                expected = budget.K_only(self.net, self.ids, bits=3, rotate=rotate)
                actual = single_write.keys(self.net, self.ids, (4, 6), bits=3, rotate=rotate)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIsNone(self.net.attention_transform)

    def test_single_write_uses_one_quantized_key_at_all_its_readers(self):
        net = self.net
        original_attend = net.attend
        item = {'B': None, 'H': vq.signed_hadamard(8),
                'levels': torch.tensor(vq.normal_levels(3), dtype=torch.float32), 'bits': 3}
        expected_window = [3, 3, 3, 3, None, 3, 3, None, 3, None]
        position = torch.arange(self.ids.shape[1])
        distance = position[:, None] - position[None, :]
        expected_local = (distance >= 0) & (distance < 3)
        for write, readers in ((4, (4, 5)), (6, (6, 7, 8, 9))):
            with self.subTest(write=write):
                quantized_reads = []
                source = []
                visited = []

                def observe(loop, q, k, values, mask, window, native=native_sdpa):
                    self.assertEqual(window, expected_window[loop])
                    if window is None:
                        self.assertIsNone(mask)
                    else:
                        torch.testing.assert_close(mask, expected_local, rtol=0, atol=0)
                    if loop == write:
                        source.append(k)

                    def check(query, used_key, used_values, used_mask):
                        self.assertIs(query, q)
                        self.assertIs(used_mask, mask)
                        torch.testing.assert_close(used_values, values.half().float(), rtol=0, atol=0)
                        if loop in readers:
                            quantized_reads.append((loop, used_key))
                        else:
                            torch.testing.assert_close(used_key, k.half().float(), rtol=0, atol=0)
                        visited.append(loop)
                        return native(query, used_key, used_values, used_mask)

                    return original_attend(loop, q, k, values, mask, window, check)

                with patch.object(net, 'attend', new=observe), patch.object(single_write, 'encode', wraps=vq.encode) as calls:
                    single_write.keys(net, self.ids, (write,))
                self.assertEqual(calls.call_count, 1)
                self.assertIs(calls.call_args.args[1], source[0])
                self.assertEqual(visited, list(range(10)))
                self.assertEqual([loop for loop, _ in quantized_reads], list(readers))
                packed, scale = vq.encode(source[0], source[0], item)
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertEqual(packed.shape[-1], 3)
                self.assertEqual(scale.dtype, torch.float16)
                expected = vq.decode(packed, scale, item) @ item['H'].T
                first_key = quantized_reads[0][1]
                torch.testing.assert_close(first_key, expected, rtol=0, atol=0)
                self.assertFalse(torch.equal(first_key, source[0].half().float()))
                for _, used_key in quantized_reads:
                    self.assertIs(used_key, first_key)

    def test_hook_restoration_and_eval_requirement(self):
        def attention(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        def fusion(loop, v0, slots, gates, fused):
            return fused

        self.net.attention_transform = attention
        self.net.fusion_transform = fusion
        single_write.keys(self.net, self.ids, (6,))
        self.assertIs(self.net.attention_transform, attention)
        with patch.object(single_write, 'encode', side_effect=RuntimeError('encode failed')):
            with self.assertRaisesRegex(RuntimeError, 'encode failed'):
                single_write.keys(self.net, self.ids, (4,))
        self.assertIs(self.net.attention_transform, attention)
        self.assertIs(self.net.fusion_transform, fusion)
        self.net.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            single_write.keys(self.net, self.ids, ())


if __name__ == '__main__':
    unittest.main()
