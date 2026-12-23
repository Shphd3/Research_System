import io
import unittest

import torch

from cond_value import READERS, fit_stats, pair_gram, regression
from fit_controls import calibrate, column_energy, control_forward, encode_control, polish
from model import build_model, model_config
from value_quant import encode, make_plan, quant_forward, unpack


class FitControlsTests(unittest.TestCase):
    @classmethod
    @torch.inference_mode()
    def setUpClass(cls):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            cls.net = build_model('v6', cfg).eval()
        cls.ids = torch.tensor([[1, 2, 3, 4, 5], [6, 2, 7, 8, 9], [9, 3, 2, 1, 8]])
        cls.stats = fit_stats(cls.net, cls.ids.numpy(), batch=2, device='cpu')
        cls.baseline = cls.net(cls.ids)
        cls.plans = calibrate(cls.net, cls.ids.numpy(), cls.stats, bits=3, batch=2, device='cpu')

    def test_direct_and_matrix_are_exact_quant_forward_controls(self):
        for mode in ('direct', 'matrix'):
            with self.subTest(mode=mode):
                expected = quant_forward(self.net, self.ids, make_plan(self.stats, mode, 3))
                actual = control_forward(self.net, self.ids, self.plans[mode])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_source_shuffle_uses_mismatched_documents_and_restores_hook(self):
        grams = {write: torch.zeros_like(self.stats[write]['source']) for write in READERS}
        sums = {write: torch.zeros((2, 8), dtype=torch.float64) for write in READERS}

        def observe(loop, q, k, values, mask, window, native):
            if loop in grams:
                x, y = values.split(8, dim=-1)
                grams[loop].add_(pair_gram(x.roll(1, dims=0), y))
                sums[loop].add_(y.sum(dim=(0, 2), dtype=torch.float64))
            return native(q, k, values, mask)

        self.net.attention_transform = observe
        try:
            for batch in self.ids.split(2):
                self.net(batch)
            for write in READERS:
                self.assertFalse(torch.equal(grams[write], self.stats[write]['source']))
                expected = regression(grams[write], True)[0].float()
                actual = self.plans['source_shuffle'][write]
                torch.testing.assert_close(actual['U'], expected, rtol=0, atol=0)
                torch.testing.assert_close(actual['D'], expected, rtol=0, atol=0)
                self.assertFalse(torch.allclose(actual['U'], self.plans['matrix'][write]['U']))
                mean = (sums[write] / self.ids.numel()).float().unsqueeze(1)
                torch.testing.assert_close(self.plans['mean'][write]['mean'], mean, rtol=0, atol=0)
            control_forward(self.net, self.ids, self.plans['split'])
            self.assertIs(self.net.attention_transform, observe)
        finally:
            self.net.attention_transform = None
        torch.testing.assert_close(self.net(self.ids), self.baseline, rtol=0, atol=0)

    def test_read_corrections_have_one_matrix_per_kv_head_and_serialize(self):
        self.assertIsNone(self.net.attention_transform)
        stream = io.BytesIO()
        torch.save(self.plans, stream)
        stream.seek(0)
        plans = torch.load(stream, weights_only=True)
        for write in READERS:
            self.assertIsNone(plans['post'][write]['U'])
            for mode in ('post', 'split'):
                d = plans[mode][write]['D']
                self.assertEqual(d.shape, (2, 8, 8))
                self.assertEqual(d.dtype, torch.float32)
                self.assertEqual(d.device.type, 'cpu')
                self.assertTrue(torch.isfinite(d).all())
            self.assertFalse(torch.allclose(plans['split'][write]['D'], plans['matrix'][write]['D']))

    def test_polish_keeps_codes_and_minimizes_scale_parabola(self):
        rng = torch.Generator().manual_seed(82)
        x, fused = torch.randn(2, 2, 2, 3, 8, generator=rng)
        plan = self.plans['matrix']
        item = plan[4]
        polished = polish(plan)[4]
        self.assertFalse(item['polish'])
        self.assertTrue(polished['polish'])
        original, rms = encode(x, fused, {**item, 'B': item['U']})
        packed, gamma = encode_control(x, fused, polished)
        torch.testing.assert_close(packed, original, rtol=0, atol=0)
        self.assertEqual(gamma.dtype, torch.float16)
        self.assertEqual(gamma.shape, rms.shape)
        residual = (fused - x @ item['U']) @ item['H']
        codes = item['levels'][unpack(packed, item['bits']).long()]
        norm = codes.square().sum(dim=-1, keepdim=True)
        optimum = (residual * codes).sum(dim=-1, keepdim=True) / norm
        torch.testing.assert_close(gamma, optimum.half(), rtol=0, atol=0)
        self.assertTrue((((gamma.float() - optimum).square() - (rms.float() - optimum).square()) * norm <= 0).all())

    def test_weighted_source_columns_use_causal_and_local_probabilities(self):
        q = torch.zeros(1, 2, 3, 2)
        k = torch.zeros(1, 1, 3, 2)
        local = torch.tensor([[True, False, False], [True, True, False], [False, True, True]])
        torch.testing.assert_close(column_energy(q, k, local), torch.tensor([[[2.5, 1., 0.5]]]))
        torch.testing.assert_close(column_energy(q, k, None),
                                   torch.tensor([[[2 * (1 + 1 / 4 + 1 / 9), 2 * (1 / 4 + 1 / 9), 2 / 9]]]))


if __name__ == '__main__':
    unittest.main()
