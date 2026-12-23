"""Small NumPy checks for boundary-gradient transfer and the held split."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import gate_transfer as gate


class GateTransferTest(unittest.TestCase):
    def test_grouped_direction_matches_explicit_tensor_gradient(self):
        x = np.array([[1., 2.], [-1., 3.], [2., 1.]])
        ranks = np.array([[0, 1], [2, 1], [1, 0]])
        a = np.array([.2, .4, .3])
        b = np.array([.5, .1, .2])
        target = np.array([1., -3., 2.])
        test_x, test_rank = x[::-1], ranks[::-1]
        test_a, test_b = a[::-1], b[::-1]
        eye = np.eye(3)
        psi = (a[:, None] * eye[ranks[:, 0]] - b[:, None] * eye[ranks[:, 1]])[..., None] * x[:, None, :]
        delta = np.mean(target[:, None, None] * psi, axis=0)
        expected = np.einsum('ned,ed->n', psi[::-1], delta)
        h = gate.predict_dense(x, test_x, ranks, test_rank, a, b, test_a, test_b, target, 3)
        np.testing.assert_allclose(h, expected)

    def test_token_lookup_uses_fit_only_and_score_sign_selects_fourth(self):
        rank = np.array([[0, 1], [0, 1]])
        a = b = np.ones(2)
        h = gate.predict_tokens(np.array([5, 9]), np.array([5, 8]), rank, rank,
                               a, b, a, b, np.array([2., -1.]), 2)
        np.testing.assert_array_equal(h, [2., 0.])
        boot = gate.block_draws(np.ones(2, dtype=bool), block=1, draws=12, seed=3)
        k = np.array([[.5], [-.5]])
        first, _ = gate.measure(h[:, None], np.array([[3.], [-4.]]), k, boot)
        changed, _ = gate.measure(h[:, None], np.array([[-3.], [4.]]), k, boot)
        self.assertEqual(first['switch_count'], changed['switch_count'])
        self.assertEqual(first['switch_fraction'], .5)
        self.assertEqual(first['gain'], 1.5)
        self.assertEqual(changed['gain'], -1.5)

    def test_prefix_filter_uses_all_windows_without_last_answer(self):
        fit = np.array([[100, 1, 2, 3, 4, 5, 900]])
        held = np.array([[101, 7, 8, 1, 2, 3, 901],
                         [102, 6, 7, 8, 90, 91, 901],
                         [103, 5, 900, 2, 7, 8, 3]])
        keep = gate.keep_held_rows(fit, held, prefix=3, positions=3)
        np.testing.assert_array_equal(keep, [False, True, True])

    def test_bootstrap_keeps_original_packed_clusters_and_denominators(self):
        keep = np.array([True, False, True, True, True, False, True, True])
        boot = gate.block_draws(keep, block=4, draws=40, seed=12)
        weights, row_blocks, row_count = boot
        np.testing.assert_array_equal(row_blocks, [0, 0, 0, 1, 1, 1])
        self.assertEqual(weights.shape, (40, 2))
        values = np.arange(12.).reshape(6, 2, 1)
        means = gate.sampled_means(values, boot)
        np.testing.assert_allclose(means[:, 0], (weights @ [15., 51.]) / (2 * row_count))
        zero, gain = gate.measure(np.zeros((6, 2)), values[..., 0], np.zeros((6, 2)), boot)
        self.assertEqual(zero['normalized_hd'], 0.)
        self.assertEqual(zero['ci95']['normalized_h_centered'], dict(lo=0., hi=0.))
        np.testing.assert_array_equal(gain, np.zeros(40))

    def test_report_refuses_existing_output(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'report.json'
            gate.save_report(path, {'gain': 1.})
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                gate.save_report(path, {'gain': 2.})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
