import unittest
from unittest.mock import patch

import torch

from cond_value import pair_gram
from model import build_model, model_config, native_sdpa
from value_quant import decode, encode, make_plan, move_plan, pack, quant_forward, restore, unpack


class ValueQuantTests(unittest.TestCase):
    def test_pack_random_roundtrip_storage_and_byte_layout(self):
        rng = torch.Generator().manual_seed(19)
        for bits in (2, 3, 4, 8):
            with self.subTest(bits=bits):
                indices = torch.randint(1 << bits, (2, 4, 3, 32), generator=rng, dtype=torch.uint8)
                original = indices.clone()
                packed = pack(indices, bits)
                self.assertEqual(packed.shape, (2, 4, 3, 4 * bits))
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertTrue(packed.is_contiguous())
                self.assertEqual(packed.storage_offset(), 0)
                self.assertEqual(packed.untyped_storage().nbytes(), packed.numel())
                indices.zero_()
                torch.testing.assert_close(unpack(packed, bits), original, rtol=0, atol=0)
        self.assertEqual(pack(torch.tensor([0, 1, 2, 3] * 2), 2).tolist(), [228, 228])
        self.assertEqual(pack(torch.arange(8), 3).tolist(), [170, 204, 240])
        self.assertEqual(pack(torch.arange(8), 4).tolist(), [16, 50, 84, 118])
        self.assertEqual(pack(torch.arange(8), 8).tolist(), list(range(8)))

    def test_codebook_zero_rows_and_real_scale_storage(self):
        stats = {4: {'source': torch.eye(16).repeat(2, 1, 1)}}
        rng = torch.Generator().manual_seed(37)
        x = torch.randn(2, 2, 3, 8, generator=rng)
        y = torch.randn(2, 2, 3, 8, generator=rng)
        y[:, 1, 0] = 0
        for bits in (2, 3, 4, 8):
            item = make_plan(stats, 'direct', bits)[4]
            levels = item['levels']
            torch.testing.assert_close(levels, -levels.flip(0), rtol=0, atol=0)
            self.assertTrue((levels.diff() > 0).all())
            self.assertEqual(torch.count_nonzero(levels == 0).item(), 0)
            h = item['H']
            torch.testing.assert_close(h @ h.T, torch.eye(8))
            packed, scale = encode(x, y, item)
            self.assertEqual(scale.dtype, torch.float16)
            self.assertEqual(scale.shape, (2, 2, 3, 1))
            self.assertEqual(scale.storage_offset(), 0)
            self.assertEqual(scale.untyped_storage().nbytes(), 2 * scale.numel())
            self.assertEqual(packed.untyped_storage().nbytes() + scale.untyped_storage().nbytes(),
                             2 * 2 * 3 * (bits + 2))
            decoded = decode(packed, scale, item)
            self.assertEqual(decoded.dtype, torch.float32)
            torch.testing.assert_close(decoded[:, 1, 0], torch.zeros_like(decoded[:, 1, 0]), rtol=0, atol=0)
            rotated = y @ h
            scaled = rotated / scale.float().masked_fill(scale == 0, 1)
            nearest = (scaled.unsqueeze(-1) - levels).abs().argmin(dim=-1)
            torch.testing.assert_close(decoded, levels[nearest] * scale.float(), rtol=0, atol=0)

    def test_scalar_and_matrix_restore_match_explicit_reconstruction_before_read(self):
        rng = torch.Generator().manual_seed(53)
        x, y = torch.randn(2, 2, 2, 5, 8, generator=rng)
        q = torch.randn(2, 4, 5, 8, generator=rng)
        k = torch.randn(2, 2, 5, 8, generator=rng)
        stats = {4: {'source': pair_gram(x.double(), y.double())}}
        for mode in ('scalar', 'matrix'):
            with self.subTest(mode=mode):
                item = move_plan(make_plan(stats, mode, 3), 'cpu')[4]
                predictors = []
                for head in range(2):
                    samples_x = x[:, head].reshape(-1, 8).double()
                    samples_y = y[:, head].reshape(-1, 8).double()
                    if mode == 'scalar':
                        b = ((samples_x * samples_y).sum() / samples_x.square().sum()).reshape(1, 1)
                    else:
                        xx = samples_x.T @ samples_x
                        b = torch.linalg.solve(xx + (1e-5 * xx.trace() / 8) * torch.eye(8, dtype=xx.dtype),
                                               samples_x.T @ samples_y)
                    predictors.append(b.float())
                b = torch.stack(predictors)
                torch.testing.assert_close(item['B'], b)
                z = decode(*encode(x, y, item), item)
                before = z @ item['H'].T + (x * b if mode == 'scalar' else x @ b)
                expected = native_sdpa(q, k, torch.cat((x, before), dim=-1), None)
                ax, az = native_sdpa(q, k, torch.cat((x, z), dim=-1), None).split(8, dim=-1)
                actual = torch.cat((ax, restore(ax, az, item)), dim=-1)
                torch.testing.assert_close(actual, expected)

    @torch.inference_mode()
    def test_micro_model_quantizes_one_write_once_and_restores_hook(self):
        cfg = model_config('v6')
        cfg.update(vocab=17, seq=5, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(61)
            net = build_model('v6', cfg).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        item = make_plan({4: {'source': torch.eye(16).repeat(2, 1, 1)}}, 'direct', 4, rotate=False)[4]

        def explicit(loop, q, k, values, mask, window, native):
            if loop in (4, 5):
                x, y = values.split(8, dim=-1)
                values = torch.cat((x, decode(*encode(x, y, item), item)), dim=-1)
            return native(q, k, values, mask)

        net.attention_transform = explicit
        reference = net(ids)
        with patch('value_quant.encode', wraps=encode) as encode_calls, patch('value_quant.decode', wraps=decode) as decode_calls:
            actual = quant_forward(net, ids, {4: item})
        self.assertEqual(encode_calls.call_count, 1)
        self.assertEqual(decode_calls.call_count, 1)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertIs(net.attention_transform, explicit)


if __name__ == '__main__':
    unittest.main()
