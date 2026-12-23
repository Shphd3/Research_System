import unittest
from unittest.mock import patch

import torch

from model import build_model, model_config
from projection_swap import check_controls, projection_swap


class ProjectionSwapTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('full')
        cfg.update(vocab=17, seq=6, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.net = build_model('full', cfg).eval()
        self.tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])

    @torch.inference_mode()
    def test_77_and_66_controls(self):
        check_controls(self.net, self.tokens, seed=17)

    @torch.inference_mode()
    def test_k67_and_v76_use_independent_input_and_matrix_sources(self):
        net = self.net
        ids = self.tokens[:, :-1]
        project = net._proj_kv
        inputs = {}
        attention = {}

        def capture_input(xn, cos, sin, wk, wv, loop_t, b_idx):
            if loop_t in (6, 7):
                inputs[loop_t] = xn
            return project(xn, cos, sin, wk, wv, loop_t, b_idx)

        def capture_attention(loop, q, k, v, mask, window, native):
            if loop == 7:
                attention['L7'] = q, k, v
            return native(q, k, v, mask)

        net.attention_transform = capture_attention
        with patch.object(net, '_proj_kv', new=capture_input):
            net(ids)
        native_q, native_k, native_v = attention['L7']

        # Compute K from X6 and the L7 group's matrix and key norm, then apply RoPE.
        block7 = net.body_layer_map[6]
        raw_key = inputs[6] @ net.body_wk[block7].weight.T
        key = raw_key.reshape(*ids.shape, net.hkv, net.dh).transpose(1, 2)
        norm = net.kn_b[block7]
        key = norm.w * key * torch.rsqrt(key.square().mean(dim=-1, keepdim=True) + norm.eps)
        left, right = key.chunk(2, dim=-1)
        length = ids.shape[1]
        expected_k67 = (key * net.cos[..., :length, :]
                        + torch.cat((-right, left), dim=-1) * net.sin[..., :length, :])

        # Compute Vt from X7 and the L6 group's matrix. V has no key norm or RoPE.
        block6 = net.body_layer_map[5]
        raw_value = inputs[7] @ net.body_wv[block6].weight.T
        expected_v76 = raw_value.reshape(*ids.shape, net.hkv, net.dh).transpose(1, 2)

        with projection_swap(net, 'K', 6, 7):
            net(ids)
        q, k, v = attention['L7']
        self.assertFalse(torch.allclose(expected_k67, native_k))
        torch.testing.assert_close(k, expected_k67)
        torch.testing.assert_close(v, native_v, rtol=0, atol=0)
        torch.testing.assert_close(q, native_q, rtol=0, atol=0)

        with projection_swap(net, 'V', 7, 6):
            net(ids)
        q, k, v = attention['L7']
        self.assertFalse(torch.allclose(expected_v76, native_v[..., net.dh:]))
        torch.testing.assert_close(v[..., net.dh:], expected_v76)
        torch.testing.assert_close(v[..., :net.dh], native_v[..., :net.dh], rtol=0, atol=0)
        torch.testing.assert_close(k, native_k, rtol=0, atol=0)
        torch.testing.assert_close(q, native_q, rtol=0, atol=0)
        self.assertEqual(net._proj_kv, project)


if __name__ == '__main__':
    unittest.main()
