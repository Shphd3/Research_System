from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from split_context import run_panel, separated, write_checked
from model import build_model, model_config


class SplitContextTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=9, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(182)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
        self.donor = torch.tensor([[1, 9, 8, 7, 6, 5, 4, 3, 2]])

    @torch.inference_mode()
    def test_rejects_training_and_empty_sides(self):
        self.net.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'), separated(self.net, 4):
            self.fail('Entered a training context')
        self.net.eval()
        with self.assertRaisesRegex(ValueError, 'nonempty'), separated(self.net, 0):
            self.fail('Entered a context with an empty prefix')
        original = self.net.ffn.forward
        with self.assertRaisesRegex(ValueError, 'nonempty'), separated(self.net, self.ids.shape[1]):
            self.net(self.ids)
        self.assertEqual(self.net.ffn.forward, original)

    @torch.inference_mode()
    def test_native_ffn_calls_and_exception_restore(self):
        net = self.net

        def original_attention(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        def original_fusion(loop, v0, raw, gates, fused):
            return fused

        net.attention_transform = original_attention
        net.fusion_transform = original_fusion
        original = net.ffn.forward
        lengths = []

        def observe(x, step_idx, shared_stage_idx):
            lengths.append((x.shape[1], step_idx))
            return original(x, step_idx, shared_stage_idx)

        with patch.object(net.ffn, 'forward', new=observe):
            with separated(net, 4):
                net(self.ids)
            self.assertIs(net.ffn.forward, observe)
        self.assertEqual(lengths, [(length, step) for step in range(10) for length in (4, 5)])
        with self.assertRaisesRegex(RuntimeError, 'forced'), separated(net, 4):
            net.attention_transform = None
            net.fusion_transform = None
            raise RuntimeError('forced failure')
        self.assertEqual(net.ffn.forward, original)
        self.assertIs(net.attention_transform, original_attention)
        self.assertIs(net.fusion_transform, original_fusion)

    def test_panel_prefix_and_two_native_paths_keep_all_targets(self):
        rows = self.ids.numpy()
        result = run_panel(self.net, rows, self.donor.numpy(), np.arange(19) % 3,
                           start=4, width=2, batch=1, device='cpu')
        names = result['names'].tolist()
        for arm in ('native', 'g0_K4', 'g0_F6', 'g0_G6', 'other_F4'):
            np.testing.assert_array_equal(result['prefix_max_abs'][names.index(arm)], [0.])
        np.testing.assert_array_equal(result['prefix_max_abs'], 0)
        np.testing.assert_array_equal(result['v0_max_abs'], 0)
        self.assertTrue((result['source_delta_sq'][:, 0] > 0).any())
        np.testing.assert_array_equal(result['unsplit_vs_split_names'], ['native', 'split'])
        np.testing.assert_array_equal(result['unsplit_vs_split_targets'], rows[:, 1:])
        np.testing.assert_array_equal(result['unsplit_vs_split_nll'][1], result['nll'][0])
        for name in ('nll', 'kl', 'hit', 'flip'):
            self.assertEqual(result[f'unsplit_vs_split_{name}'].shape, (2, 1, 8))
        self.assertIsNone(self.net.attention_transform)
        self.assertIsNone(self.net.fusion_transform)

    def test_failed_check_preserves_error_file_without_overwrite(self):
        result = {'prefix_max_abs': np.array([[0.0], [1e-6]]), 'v0_max_abs': np.zeros(1),
                  'unsplit_vs_split_panel_baseline_nll_delta': np.zeros(1)}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'error.npz'
            with self.assertRaisesRegex(AssertionError, 'Diagnostics saved'):
                write_checked(out, result, ['split_context.py'])
            with np.load(out) as saved:
                np.testing.assert_array_equal(saved['prefix_max_abs'], result['prefix_max_abs'])
                np.testing.assert_array_equal(saved['command'], ['split_context.py'])
            with self.assertRaises(FileExistsError):
                write_checked(out, result, ['another run'])


if __name__ == '__main__':
    unittest.main()
