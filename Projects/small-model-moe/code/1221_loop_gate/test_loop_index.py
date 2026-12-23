"""Run the small E168L checks on CPU with python test_loop_index.py."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

import loop_index as loop
from model import FastGroupedSwiGLUMoE


class LoopIndexTest(unittest.TestCase):
    def test_pca_removes_positive_gate_scale_and_whitens(self):
        vectors = np.random.default_rng(168).normal(size=(4, 3, 5))
        fitted = loop.fit_pca(vectors, 3)
        z = loop.project(vectors, fitted)
        scale = np.arange(1, 13).reshape(4, 3, 1)
        np.testing.assert_allclose(loop.project(vectors * scale, fitted), z, atol=1.e-14)
        flat = z.reshape(-1, 3)
        np.testing.assert_allclose(flat.mean(0), 0., atol=1.e-14)
        np.testing.assert_allclose(flat.T @ flat / len(flat), np.eye(3), atol=1.e-14)

    def test_swap_changes_only_gate_input_in_adjacent_rows_at_same_column(self):
        z = np.arange(24).reshape(4, 3, 2)
        table = np.arange(8.).reshape(4, 2, 1)
        ranks = np.broadcast_to(np.arange(4), (4, 3, 4))
        ids = loop.group_ids(ranks, 'identity')
        swapped = loop.swap_pairs(z)
        np.testing.assert_array_equal(swapped, z[[1, 0, 3, 2]])
        np.testing.assert_array_equal(loop.swap_pairs(swapped), z)
        base = np.arange(36.).reshape(4, 3, 3, 1)
        expected = base + np.sum(z[[1, 0, 3, 2], :, None, :, None] * table[ids], axis=-2)
        np.testing.assert_array_equal(base + loop.correction(swapped, ids, table), expected)
        np.testing.assert_array_equal(base, np.arange(36.).reshape(base.shape))

    def test_shrinkage_merges_expert_identity_across_ranks(self):
        z = np.array([[[2.]], [[3.]]])
        ranks = np.array([[[3, 0, 1, 2]], [[3, 2, 0, 1]]])
        residual = np.array([[[[1., 2.], [10., 20.], [100., 200.]]],
                             [[[3., 6.], [4., 8.], [5., 10.]]]])
        expert = loop.group_ids(ranks, 'identity')
        ordinal = loop.group_ids(ranks, 'rank')
        table, counts = loop.fit_groups(z, expert, residual, 4)
        rank_table, rank_counts = loop.fit_groups(z, ordinal, residual, 3)
        divisor = 4. + 9. + 128.
        np.testing.assert_allclose(table[:, 0, 0], np.array([14., 35., 209., 0.]) / divisor)
        np.testing.assert_allclose(table[:, 0, 1], 2. * table[:, 0, 0])
        np.testing.assert_allclose(rank_table[:, 0, 0], np.array([11., 32., 215.]) / divisor)
        np.testing.assert_array_equal(counts, [2, 2, 2, 0])
        np.testing.assert_array_equal(rank_counts, [2, 2, 2])

    def test_centered_targets_and_actions_use_only_12_13_14(self):
        nll = np.array([[[100., 4., -100., 1., 7., 200., 500.]]])
        kl = np.array([[[0., 5., 0., 7., 3., 0., 0.]]])
        costs = loop.teacher_costs(dict(nll=nll, kl=kl))
        np.testing.assert_array_equal(costs[..., 0], [[[0., -3., 3.]]])
        np.testing.assert_array_equal(costs[..., 1], [[[0., 2., -2.]]])
        np.testing.assert_array_equal(loop.action_indices(costs[..., 0]), [[3]])
        np.testing.assert_array_equal(loop.action_indices(costs[..., 1]), [[4]])
        np.testing.assert_array_equal(loop.action_indices(np.zeros((1, 1, 3))), [[1]])

    def test_strong_excludes_true_gate_oracle_random_and_evaluation_swap(self):
        values = {'c7_ce': .08, 'c7_kl': .09, 'oracle_nll': .01, 'random_expected': .02,
                  loop.EVAL_SWAP: .03, 'G_ce': .11, 'c7_train_eval_swap_ce': .10,
                  'E168_native': .12, 'native': .13}
        rows = [dict(method=name, ce=value) for name, value in values.items()]
        self.assertEqual(loop.choose(rows, values), dict(candidate='c7_ce', strong='c7_train_eval_swap_ce'))

    @torch.inference_mode()
    def test_hooks_distinguish_rounds_with_shared_projection_and_slice_suffix(self):
        cfg = dict(d_model=3, n_routed=4, d_expert=2, top_k=3, d_shared=2, n_loops=10, n_shared_stages=1)
        ffn = FastGroupedSwiGLUMoE(cfg).eval()
        for parameter in ffn.parameters():
            parameter.fill_(.2)
        ffn.sh_gate[7].bias.fill_(-.4)
        ffn.sh_gate[8].bias.fill_(.7)
        net = SimpleNamespace(ffn=ffn, shared_stage_map=(0,) * 10)
        n = loop.observe.P + 2
        tokens = torch.arange(n).unsqueeze(0)
        x = (tokens.float() / n).unsqueeze(-1).expand(1, n, 3)

        def forward(model, ids):
            self.assertIs(ids, tokens)
            for t in (6, 7, 8, 9):
                model.ffn(x + t, step_idx=t, shared_stage_idx=0)

        captured = loop.capture(net, forward, tokens)
        self.assertFalse(ffn._forward_pre_hooks)
        self.assertFalse(ffn.sh_w2_list[0]._forward_hooks)
        for t in (7, 8):
            xf = (x + t)[:, loop.observe.P:]
            flat = xf.flatten(0, 1)
            w1, w3, w2 = (getattr(ffn, f'sh_w{i}_list')[0] for i in (1, 3, 2))
            expected_gate = ffn.sh_gate[t](flat).sigmoid()
            expected = w2(torch.nn.functional.silu(w1(flat)) * w3(flat)) * expected_gate
            torch.testing.assert_close(captured[t]['x'], xf)
            torch.testing.assert_close(captured[t]['gate'], expected_gate.reshape(1, 2))
            torch.testing.assert_close(captured[t]['c'], expected.reshape_as(xf))
        self.assertFalse(torch.equal(captured[7]['c'], captured[8]['c']))


    def capture_stats(self, native, suffix, teacher):
        return dict(top3_exact=True, fourth_exact=True, buffers_exact=True, scores_max_abs=0., gate_max_abs=0.,
                    **loop.x8_diagnostics(native, suffix, teacher))

    def test_close_native_value_can_cross_half_rounding_boundary(self):
        midpoint = 1. + 2. ** -11
        native = np.array([midpoint - 2. ** -23, 2.], dtype=np.float32).reshape(1, 1, 2)
        suffix = np.array([midpoint + 2. ** -23, 2.], dtype=np.float32).reshape(1, 1, 2)
        stats = self.capture_stats(native, suffix, suffix.astype(np.float16))
        self.assertTrue(stats['x8_half_exact'])
        self.assertFalse(stats['native_x8_half_exact'])
        self.assertEqual(stats['native_x8_half_mismatch_count'], 1)
        self.assertEqual(stats['native_x8_half_total'], 2)
        self.assertEqual(stats['x8_native_vs_suffix_max_abs'], 2. ** -22)
        self.assertEqual(stats['x8_native_vs_suffix_mean_abs'], 2. ** -23)
        loop.check_capture(stats)

    def test_capture_rejects_wrong_suffix_half_or_wrong_native_input(self):
        suffix = np.array([[[1., 2.]]], dtype=np.float32)
        teacher = suffix.astype(np.float16)
        shifted = suffix.copy()
        shifted[..., 0] += 5.e-5
        for native, reference, expected in ((suffix, suffix, teacher[..., ::-1]),
                                            (suffix[..., ::-1], suffix, teacher),
                                            (shifted, suffix, teacher)):
            with self.subTest(native=native, teacher=expected):
                with self.assertRaises(AssertionError):
                    loop.check_capture(self.capture_stats(native, reference, expected))
        nonfinite = suffix.copy()
        nonfinite[..., 0] = np.inf
        for native, reference in ((nonfinite, suffix), (suffix, nonfinite)):
            with self.assertRaises(AssertionError):
                loop.x8_diagnostics(native, reference, teacher)


if __name__ == '__main__':
    unittest.main()
