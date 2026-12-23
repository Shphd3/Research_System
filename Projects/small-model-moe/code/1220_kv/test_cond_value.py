import io
import unittest

import numpy as np
import torch

from cond_value import READERS, cond_forward, fit_stats, move_plan, pair_gram, solve
from model import build_model, model_config, native_sdpa


class CondValueTests(unittest.TestCase):
    def test_gram_and_conditioned_solutions_against_explicit_residual_samples(self):
        generator = torch.Generator().manual_seed(27)
        samples = {reader: torch.randn(2, 5, 4, 3, 2, generator=generator, dtype=torch.float64)
                   for reader in READERS[4]}
        grams, flattened = {}, {}
        for reader, (x, y) in samples.items():
            flattened[reader] = [torch.cat((x[:, h], y[:, h]), dim=-1).reshape(-1, 4)
                                 for h in range(4)]
            grams[reader] = pair_gram(x, y)
            expected = torch.stack([sample.T @ sample for sample in flattened[reader]])
            torch.testing.assert_close(grams[reader], expected)
        source = grams[4][::2]
        stats = {4: {'source': source, 'read': grams}}

        def fit(sample):
            x, y = sample.split(2, dim=-1)
            xx = x.T @ x
            b = torch.linalg.solve(xx + 1e-5 * xx.trace() / 2 * torch.eye(2, dtype=xx.dtype), x.T @ y)
            return b, y - x @ b

        for mode in ('read_cond', 'pooled_cond'):
            plan = solve(stats, mode, 1)[4]
            zero = solve(stats, mode, 0)[4]
            self.assertEqual(zero['E'].shape, (2, 2, 0))
            for group in range(2):
                coordinate = [(r, h) for r in READERS[4] for h in (2 * group, 2 * group + 1)]
                group_samples = [flattened[r][h] for r, h in coordinate]
                fitted = ([fit(sample) for sample in group_samples] if mode == 'read_cond'
                          else [fit(torch.cat(group_samples))] * 4)
                residuals = [rs for _, rs in fitted] if mode == 'read_cond' else [fitted[0][1]]
                _, _, vh = torch.linalg.svd(torch.cat(residuals), full_matrices=False)
                expected_projection = vh[:1].T @ vh[:1]
                e = plan['E'][group].double()
                torch.testing.assert_close(e @ e.T, expected_projection, atol=1e-7, rtol=1e-6)
                for (reader, head), (b, _) in zip(coordinate, fitted, strict=True):
                    torch.testing.assert_close(zero['C'][reader][head].double(), b, atol=1e-7, rtol=1e-6)
                    expected_c = b @ (torch.eye(2, dtype=b.dtype) - expected_projection)
                    torch.testing.assert_close(plan['C'][reader][head].double(), expected_c,
                                               atol=1e-7, rtol=1e-6)
        self.assertIsNone(solve(stats, 'source', 1)[4]['C'][4])

    def test_read_after_groupwise_reconstruction_matches_reconstruct_after_read(self):
        rng = torch.Generator().manual_seed(29)
        q = torch.randn(2, 4, 3, 2, generator=rng)
        k = torch.randn(2, 2, 3, 2, generator=rng)
        v0, f4, f6 = torch.randn(3, 2, 2, 3, 2, generator=rng)
        mask = torch.tensor([[True, False, False], [True, True, False], [False, True, True]])
        e = torch.tensor([[[1.], [0.]], [[0.], [1.]]])
        c = {reader: torch.randn(4, 2, 2, generator=rng) for reader in READERS[4]}

        def sentinel(*args):
            raise AssertionError('Original hook should be restored after replay')

        class TinyReads:
            dh, h, hkv = 2, 4, 2

            def __init__(self):
                self.attention_transform = sentinel

            def __call__(self, ids):
                return [self.attention_transform(reader, q, k, torch.cat((v0, value), dim=-1),
                                                 mask, 2, native_sdpa)
                        for reader, value in ((4, f4), (5, f4), (6, f6))]

        net = TinyReads()
        plan = move_plan({4: {'E': e, 'C': c}}, 'cpu')
        actual = cond_forward(net, None, plan)
        for index, reader in enumerate(READERS[4]):
            expected_heads = []
            for head in range(4):
                group = head // 2
                x, y, key, query = v0[:, group:group + 1], f4[:, group:group + 1], k[:, group:group + 1], q[:, head:head + 1]
                code = e[group]
                restored = x @ c[reader][head] + (y @ code) @ code.T
                expected_heads.append(native_sdpa(query, key, torch.cat((x, restored), dim=-1), mask))
            torch.testing.assert_close(actual[index], torch.cat(expected_heads, dim=1))
        torch.testing.assert_close(actual[2], native_sdpa(q, k, torch.cat((v0, f6), dim=-1), mask))
        self.assertIs(net.attention_transform, sentinel)

    @torch.inference_mode()
    def test_fit_native_batches_roundtrip_and_full_rank(self):
        cfg = model_config('v6')
        cfg.update(vocab=17, seq=5, d_model=8, n_heads=4, n_kv_heads=2, head_dim=2,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(45)
            net = build_model('v6', cfg).eval()
        rows = np.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [8, 4, 2, 3, 6]])
        ids = torch.from_numpy(rows)
        reference = net(ids)
        stats = fit_stats(net, rows, batch=2, device='cpu')
        self.assertIsNone(net.attention_transform)
        self.assertEqual(stats[4]['source'].shape, (2, 4, 4))
        self.assertEqual(stats[6]['read_norm'][9].shape, (4, 4, 4))
        self.assertFalse(torch.equal(stats[4]['read'][4], stats[4]['shuffled'][4]))
        stream = io.BytesIO()
        torch.save(stats, stream)
        stream.seek(0)
        stats = torch.load(stream, weights_only=True)
        for mode in ('source', 'read', 'source_cond', 'read_cond', 'shuffled', 'pooled_cond',
                     'read_norm', 'read_norm_cond'):
            with self.subTest(mode=mode):
                plan = solve(stats, mode, rank=2)
                actual = cond_forward(net, ids, plan)
                torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
        self.assertIsNone(net.attention_transform)
        rank_zero = solve(stats, 'read_cond', rank=0)
        self.assertTrue(torch.isfinite(cond_forward(net, ids, rank_zero)).all())


if __name__ == '__main__':
    unittest.main()
