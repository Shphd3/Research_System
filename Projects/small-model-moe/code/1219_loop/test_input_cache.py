import unittest
from unittest.mock import patch

import torch

from input_cache import append, check_old, prefill
from model import build_model, model_config, native_sdpa


class InputCacheTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('full')
        cfg.update(vocab=17, seq=9, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.net = build_model('full', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9],
                                 [9, 8, 7, 6, 5, 4, 3, 2, 1]])

    @torch.inference_mode()
    def test_old_matches_eight_pair_kv_replay(self):
        check_old(self.net, self.ids)

    @torch.inference_mode()
    def test_current_rebuilds_l7_from_x6_with_p7(self):
        net = self.net
        project = net._proj_kv
        inputs, reads = {}, {}

        def capture_inputs(xn, cos, sin, wk, wv, loop_t, b_idx):
            if loop_t in (0, 6):
                inputs[loop_t] = xn
            return project(xn, cos, sin, wk, wv, loop_t, b_idx)

        attend = net.attend

        def capture_reads(loop, q, k, values, mask, window, native=native_sdpa):
            if loop in (6, 7):
                reads[loop] = k, values
            return attend(loop, q, k, values, mask, window, native)

        with patch.object(net, '_proj_kv', new=capture_inputs):
            net(self.ids)
        with patch.object(net, 'attend', new=capture_reads):
            _, cache = prefill(net, self.ids, 'current')

        x6 = inputs[6]
        block7 = net.body_layer_map[6]
        shape = (*self.ids.shape, net.hkv, net.dh)
        key = (x6 @ net.body_wk[block7].weight.T).reshape(shape).transpose(1, 2)
        norm = net.kn_b[block7]
        key = norm.w * key * torch.rsqrt(key.square().mean(-1, keepdim=True) + norm.eps)
        left, right = key.chunk(2, dim=-1)
        expected_k = key * net.cos + torch.cat((-right, left), dim=-1) * net.sin
        expected_v = (x6 @ net.body_wv[block7].weight.T).reshape(shape).transpose(1, 2)
        expected_v0 = (inputs[0] @ net.attn0_wv.weight.T).reshape(shape).transpose(1, 2)
        actual_k, actual_v = reads[7]
        torch.testing.assert_close(cache.slots[6], x6)
        torch.testing.assert_close(actual_k, expected_k)
        torch.testing.assert_close(actual_v[..., net.dh:], expected_v)
        torch.testing.assert_close(actual_v[..., :net.dh], expected_v0)
        self.assertFalse(torch.allclose(actual_k, reads[6][0]))
        self.assertFalse(torch.allclose(actual_v[..., net.dh:], reads[6][1][..., net.dh:]))

    def test_append_across_short_windows_and_restore_hooks(self):
        net = self.net
        cos, sin = net.cos, net.sin

        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        project = net._proj_kv

        def original_project(*args):
            return project(*args)

        net.attention_transform = passthrough
        with patch.object(net, '_proj_kv', new=original_project):
            for mode in ('current', 'old'):
                with self.subTest(mode=mode):
                    reference, _ = prefill(net, self.ids, mode)
                    first, prefix = prefill(net, self.ids[:, :4], mode)
                    second, middle = append(net, self.ids[:, 4:5], prefix)
                    third, final = append(net, self.ids[:, 5:], middle)
                    torch.testing.assert_close(torch.cat((first, second, third), dim=1),
                                               reference, atol=2e-6, rtol=1e-5)
                    self.assertFalse(third.requires_grad)
                    self.assertIs(net.attention_transform, passthrough)
                    self.assertIs(net._proj_kv, original_project)
                    self.assertIs(net.cos, cos)
                    self.assertIs(net.sin, sin)

                    sources = [0, 1, 2, 3, 4, 5, 6, 6, 8, 8]
                    projections = list(range(10)) if mode == 'current' else sources
                    expected = torch.tensor([sources, projections], dtype=torch.uint8)
                    for length, cache in ((4, prefix), (5, middle), (9, final)):
                        self.assertEqual(tuple(cache.slots.shape), (8, 2, length, 8))
                        self.assertEqual(cache.slots.dtype, torch.float32)
                        self.assertTrue(cache.slots.is_contiguous())
                        self.assertEqual(cache.slots.storage_offset(), 0)
                        torch.testing.assert_close(cache.schedule, expected)
                        self.assertEqual(cache.storage_bytes(), 8 * 2 * length * 8 * 4 + 20)
                    torch.testing.assert_close(final.slots[:, :, :4], prefix.slots, rtol=0, atol=0)
                    torch.testing.assert_close(final.slots[:, :, :5], middle.slots, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
