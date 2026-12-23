import unittest

import torch

import budget
from model import build_model, model_config, native_sdpa
from neighbor import affine, encode_ls, fp8_decode, fp8_encode, metadata_value, per_token
from value_quant import decode, encode
from v6cache import SOURCE


class NeighborTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [6, 2, 7, 8, 9]])
        self.stats = {write: {'source': torch.eye(16).repeat(2, 1, 1)} for write in (4, 6)}

    @torch.inference_mode()
    def test_affine_matches_centered_least_squares_and_restores_hook(self):
        captured = {4: [], 6: []}

        def capture(loop, q, k, values, mask, window, native):
            if loop in captured:
                captured[loop].append(values)
            return native(q, k, values, mask)

        self.net.attention_transform = capture
        for chunk in self.ids.split(2):
            self.net(chunk)
        plan = affine(self.net, self.ids.numpy(), batch=2, device='cpu')
        for write, blocks in captured.items():
            x, y = torch.cat(blocks).split(8, dim=-1)
            x, y = x.half().double(), y.double()
            mx, my = x.mean(dim=(0, 2), keepdim=True), y.mean(dim=(0, 2), keepdim=True)
            xc, yc = x - mx, y - my
            a = ((xc * yc).sum(dim=(0, 2, 3)) / xc.square().sum(dim=(0, 2, 3)))[:, None, None]
            c = my.squeeze(0) - a * mx.squeeze(0)
            torch.testing.assert_close(plan[write]['U'], a.float())
            self.assertIs(plan[write]['U'], plan[write]['D'])
            torch.testing.assert_close(plan[write]['mean'], c.float())
        self.assertTrue(torch.isfinite(budget.forward(self.net, self.ids, plan)).all())
        self.assertIs(self.net.attention_transform, capture)

    def test_fp8_bytes_rounding_and_saturation(self):
        values = torch.tensor([-1000., 448., 500., -0., 0., 2**-9, 1., 1.0625, 1.1875])
        codes = fp8_encode(values)
        self.assertEqual(codes.tolist(), [254, 126, 126, 128, 0, 1, 56, 56, 58])
        expected = torch.tensor([-448., 448., 448., -0., 0., 2**-9, 1., 1., 1.25])
        result = fp8_decode(codes)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertTrue(result[3].signbit())
        self.assertEqual(codes.untyped_storage().nbytes(), values.numel())

    def test_ls_codes_scales_and_zero_norm(self):
        item = budget.build(self.stats, 'direct')[4]
        rng = torch.Generator().manual_seed(22)
        x, y = torch.randn(2, 1, 2, 3, 8, generator=rng)
        x = x.half().float()
        x[..., 0, :] = 0
        y[..., 1, :] = 0
        rows = x.shape[0] * x.shape[1] * x.shape[2]
        reference = torch.stack([(row @ target) / (row @ row) if row.any() else row.new_tensor(0.)
                                 for row, target in zip(x.reshape(-1, 8), y.reshape(-1, 8), strict=True)]).reshape(*x.shape[:-1], 1)
        for meta, expected_bytes in (('half', 4), ('byte', 2)):
            packed, scale, alpha = encode_ls(x, y, item, meta)
            a = metadata_value(alpha, meta)
            ref_a = reference.half().float() if meta == 'half' else fp8_decode(fp8_encode(reference))
            torch.testing.assert_close(a, ref_a, rtol=0, atol=0)
            base = {**item, 'B': None}
            expected_codes, rms = encode(x, y - x * a, base)
            torch.testing.assert_close(packed, expected_codes, rtol=0, atol=0)
            torch.testing.assert_close(scale, rms if meta == 'half' else fp8_encode(rms), rtol=0, atol=0)
            direct = encode(x, y, base)[0]
            torch.testing.assert_close(packed[..., 0, :], direct[..., 0, :], rtol=0, atol=0)
            self.assertEqual(torch.count_nonzero(a[..., :2, :]).item(), 0)
            self.assertEqual(torch.count_nonzero(metadata_value(scale, meta)[..., 1, :]).item(), 0)
            self.assertEqual(packed.untyped_storage().nbytes(), 3 * rows)
            self.assertEqual(scale.untyped_storage().nbytes() + alpha.untyped_storage().nbytes(), expected_bytes * rows)

    @torch.inference_mode()
    def test_per_token_read_matches_explicit_reconstruction_and_is_causal(self):
        plan = budget.build(self.stats, 'direct')
        for meta in ('half', 'byte'):
            reconstructed = {}

            def explicit(loop, q, k, values, mask, window, native):
                write = SOURCE[loop]
                if write not in plan:
                    return native(q, k.half().float(), values.half().float(), mask)
                x, y = values.split(8, dim=-1)
                x = x.half().float()
                if loop == write:
                    item = plan[write]
                    packed, scale, alpha = encode_ls(x, y, item, meta)
                    z = decode(packed, metadata_value(scale, meta), item)
                    reconstructed[write] = x * metadata_value(alpha, meta) + z @ item['H'].T
                return native(q, k.half().float(), torch.cat((x, reconstructed[write]), dim=-1), mask)

            self.net.attention_transform = explicit
            reference = self.net(self.ids)
            actual = per_token(self.net, self.ids, plan, meta)
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
            changed = self.ids.clone()
            changed[:, -2:] = torch.tensor([14, 15])
            torch.testing.assert_close(per_token(self.net, changed, plan, meta)[:, :3], actual[:, :3],
                                       atol=2e-6, rtol=1e-5)
            self.assertIs(self.net.attention_transform, explicit)

    def test_read_formula_keeps_alpha_inside_attention(self):
        q = torch.zeros(1, 2, 2, 1)
        k = torch.zeros(1, 1, 2, 1)
        x = torch.tensor([[[[1.], [3.]]]])
        alpha = torch.tensor([[[[2.], [4.]]]])
        z = torch.tensor([[[[1.], [-1.]]]])
        ax, prediction, az = native_sdpa(q, k, torch.cat((x, x * alpha, z), -1), None).split(1, -1)
        expected = native_sdpa(q, k, x * alpha + z, None)
        torch.testing.assert_close(prediction + az, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(prediction + az, ax * alpha + az))


if __name__ == '__main__':
    unittest.main()
