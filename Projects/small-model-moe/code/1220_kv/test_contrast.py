from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import context_swap as ctx
from contrast import error_terms, run_panel, write_checked
from model import build_model, model_config
from split_context import separated


class ContrastTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=9, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(182)
            self.net = build_model('v6', cfg).eval()
        self.rows = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 3, 5, 7, 9, 8, 6, 4, 2],
                              [1, 11, 2, 13, 5, 6, 7, 8, 9]])
        self.donors = np.array([[1, 9, 8, 7, 6, 5, 4, 3, 2], [1, 2, 4, 6, 8, 9, 7, 5, 3],
                                [1, 13, 4, 12, 16, 5, 9, 7, 8]])
        source = torch.eye(16, dtype=torch.float64).repeat(2, 1, 1)
        source[:, :8, 8:] = 0.25 * torch.eye(8)
        source[:, 8:, :8] = source[:, :8, 8:].transpose(-2, -1)
        self.stats = {6: {'source': source}}
        self.buckets = np.arange(19) % 3

    def panel(self, donors):
        return run_panel(self.net, self.rows, donors, self.buckets, self.stats,
                         start=4, width=2, batch=2, device='cpu')

    def test_self_donor_identity_and_hooks(self):
        def attend(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        def fuse(loop, v0, slots, gates, fused):
            return fused

        original_ffn = self.net.ffn.forward
        self.net.attention_transform = attend
        self.net.fusion_transform = fuse
        with patch.object(ctx, 'capture_path', wraps=ctx.capture_path) as capture:
            result = self.panel(self.rows)
        self.assertEqual(capture.call_count, 4)
        np.testing.assert_array_equal(result['nll'][0], result['nll'][1])
        np.testing.assert_array_equal(result['delta_sq'], 0)
        np.testing.assert_array_equal(result['error_delta_sq'], 0)
        np.testing.assert_array_equal(result['e_host_sq'], result['e_donor_sq'])
        for arm in range(2, len(result['names']), 2):
            np.testing.assert_array_equal(result['nll'][arm], result['nll'][arm + 1])
        self.assertFalse(result['identity_failed'].any())
        self.assertFalse(result['prefix_drift'].any())
        self.assertIs(self.net.attention_transform, attend)
        self.assertIs(self.net.fusion_transform, fuse)
        self.assertEqual(self.net.ffn.forward, original_ffn)

    def test_native_and_shifted_match_context_swap_per_target(self):
        actual = self.panel(self.donors)
        with separated(self.net, 4):
            expected = ctx.score_panel(self.net, self.rows, self.donors, self.buckets,
                                       gaps=(0,), start=4, width=2, batch=2, device='cpu')
        shifted = expected['names'].tolist().index('g0_F6')
        for key in ('nll', 'kl', 'hit', 'flip'):
            np.testing.assert_array_equal(actual[key][:2], expected[key][[0, shifted]])
        for key in ('targets', 'bucket'):
            np.testing.assert_array_equal(actual[key], expected[key])
        self.assertEqual(actual['names'].tolist(), ['native', 'shifted', 'direct3_host', 'direct3_donor',
                         'scalar3_host', 'scalar3_donor', 'matrix3_host', 'matrix3_donor',
                         'direct4_host', 'direct4_donor'])
        self.assertEqual(actual['e_host_sq'].shape, (3, 4, 2))
        self.assertTrue((actual['delta_sq'] > 0).any())
        np.testing.assert_array_equal(actual['prefix_max_abs'], 0)
        np.testing.assert_array_equal(actual['prefix_sum_abs'], 0)
        np.testing.assert_array_equal(actual['v0_max_abs'], 0)
        self.assertFalse(actual['identity_failed'].any())

    def test_error_decomposition_against_explicit_inner_products(self):
        host = torch.tensor([1., 2.]).reshape(1, 1, 1, 2)
        donor = torch.tensor([3., 1.]).reshape_as(host)
        host_hat = torch.tensor([2., 1.]).reshape_as(host)
        donor_hat = torch.tensor([2., 3.]).reshape_as(host)
        terms = error_terms(host, donor, host_hat, donor_hat)
        expected = {'e_host_sq': 2., 'e_donor_sq': 5., 'e_host_dot_donor': -3.,
                    'error_delta_sq': 13., 'delta_dot_reconstructed': -2.,
                    'difference_identity_max_abs': 0., 'energy_identity_abs': 0.}
        for name, value in expected.items():
            self.assertEqual(terms[name].item(), value)
            self.assertEqual(terms[name].dtype, torch.float64)
        self.assertFalse(terms['identity_failed'].item())

    def test_failed_prefix_check_preserves_original_arrays(self):
        result = {'names': np.array(['native', 'shifted']), 'prefix_drift': np.array([[False], [True]]),
                  'prefix_max_abs': np.array([[0.], [1e-6]]), 'v0_max_abs': np.zeros(1),
                  'identity_failed': np.zeros((1, 4, 2), dtype=bool)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'contrast.npz'
            with self.assertRaisesRegex(AssertionError, 'shifted.*Diagnostics saved'):
                write_checked(path, result, ['contrast.py'])
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['prefix_max_abs'], result['prefix_max_abs'])
                np.testing.assert_array_equal(saved['command'], ['contrast.py'])
            with self.assertRaises(FileExistsError):
                write_checked(path, result, ['different command'])


if __name__ == '__main__':
    unittest.main()
