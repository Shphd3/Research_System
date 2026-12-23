"""Synthetic CPU checks for shared FFN null-space transfer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import common_null as null
import gate_transfer as g


class CommonNullTest(unittest.TestCase):
    def test_end_to_end_energy_and_shifted_control(self):
        import json
        rng = np.random.default_rng(31)
        n, t = 32, 2
        ids = np.arange(n * (g.PREFIX + g.POSITIONS + 1)).reshape(n, -1)
        rank = np.broadcast_to([0, 1], (n, t, 2))
        slopes = np.ones((n, t))
        d, k = rng.normal(size=(2, n, t))
        vectors = {key: rng.normal(size=(n, t, 2)) for key in ('x8', 'c7')}
        hidden = rng.normal(size=(n, t, 4)).astype(np.float32)
        directions, _ = null.bases(np.eye(2, 4))
        with patch.multiple(g, FIT=16, POSITIONS=t):
            result = null.analyze(ids, rank, slopes, slopes, d, k, vectors, hidden, directions)
        self.assertEqual(result['held_positions'], 32)
        self.assertAlmostEqual(result['null_activation_energy_fraction'],
                               np.sum(hidden[..., 2:].astype(float)**2) / np.sum(hidden.astype(float)**2))
        self.assertIn('null_minus_null_shift', result['paired_contrasts'])
        json.dumps(result, allow_nan=False)

    def test_full_rank_null_and_orthonormal_controls(self):
        w2 = np.array([[3., 0., 0., 0.], [0., 2., 0., 0.]])
        directions, stats = null.bases(w2)
        self.assertEqual(stats['rank'], 2)
        for basis in directions.values():
            np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(w2 @ directions['null'], 0., atol=1e-12)
        np.testing.assert_allclose(directions['null'] @ directions['null'].T, np.diag([0., 0., 1., 1.]))
        with self.assertRaisesRegex(ValueError, 'full row rank'):
            null.bases(np.vstack((w2[0], w2[0])))

    def test_standardization_and_ridge_fit_ignore_held_changes(self):
        fit = np.array([[0., 1.], [2., 1.], [4., 1.]])
        held = np.array([[3., 1.], [6., 1.]])
        fit_y = np.array([[2.], [5.], [8.]])
        held_y = np.array([[7.], [11.]])

        def run(x, y):
            fx, hx = null.standardize(fit, x)
            gram = fx.T @ fx / len(fx) + null.RIDGE * np.eye(2)
            return null.conditional_residuals(fx, hx, fit_y, y, gram)

        fitted, residual = run(held, held_y)
        changed_fit, _ = run(held + 100, held_y - 300)
        np.testing.assert_array_equal(fitted, changed_fit)
        expected = held_y - fit_y.mean() - (held[:, :1] - 2) * 1.5 / (1 + null.RIDGE)
        np.testing.assert_allclose(residual, expected)

    def test_pairing_sign_and_draw_specific_rms(self):
        d = np.array([[3.], [-2.], [1.], [-4.]])
        k = np.array([[.1], [.5], [0.], [-.3]])
        h = np.array([[1.], [-2.], [0.], [-4.]])
        other = np.array([[-1.], [3.], [1.], [0.]])
        boot = g.block_draws(np.ones(4, dtype=bool), block=2, draws=30, seed=7)
        left, left_draws = null.measure(h, d, k, boot)
        right, right_draws = null.measure(other, d, k, boot)
        contrast = null.paired_contrast(left, right, left_draws, right_draws)
        self.assertEqual(contrast['gain']['delta'], 1.)
        expected = []
        for counts in boot[0]:
            rows = np.repeat(np.arange(4), counts.repeat(2))
            scores = []
            for prediction in (h, other):
                pred = prediction[rows]
                scores.append(np.mean(pred * (d + k)[rows]) / np.sqrt(np.mean(pred ** 2)))
            expected.append(scores[0] - scores[1])
        np.testing.assert_allclose([contrast['normalized_h_centered']['lo'], contrast['normalized_h_centered']['hi']],
                                   np.quantile(expected, [.025, .975]))

    def test_checkpoint_contract_and_applied_shared_gate(self):
        w1 = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
        w3 = torch.ones_like(w1)
        w2 = torch.eye(2, 4)
        state = {f'ffn.sh_w{i}_list.2.weight': w for i, w in ((1, w1), (3, w3), (2, w2))}
        ck = dict(step=6000, config=dict(model=dict(d_model=2, d_shared=4, shared_stage_map=[2] * 9)),
                  arms={'base': state})
        with TemporaryDirectory() as directory, patch.multiple(null, SHARED=4), patch.object(g, 'DIM', 2):
            path = Path(directory) / 'weights.pt'
            torch.save(ck, path)
            weights = null.load_weights(path, 'base')
            x = np.array([[[1., 2.], [-2., 1.]]], dtype=np.float16)
            gate = np.array([[.25, .75]], dtype=np.float32)
            tokens = torch.from_numpy(x).float()
            known = torch.from_numpy(gate)[..., None] * (torch.nn.functional.silu(tokens @ w1.T) * (tokens @ w3.T))
            c7 = (known @ w2.T).numpy().astype(np.float16)
            hidden, error = null.reconstruct(x, c7, gate, *weights)
            np.testing.assert_allclose(hidden, known.numpy())
            self.assertLess(error, .01)
            with self.assertRaisesRegex(ValueError, 'Invalid applied gate7'):
                null.reconstruct(x, c7, gate + 1, *weights)
            ck['config']['model']['shared_stage_map'][8] = 1
            torch.save(ck, path)
            with self.assertRaisesRegex(ValueError, 'shared FFN configuration'):
                null.load_weights(path, 'base')


if __name__ == '__main__':
    unittest.main()
