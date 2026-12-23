"""CPU checks for the local V and context interventions."""

import unittest

import torch

from detail_probe import RANGES, batch_slices, local_detail, read_errors, sign_table, swapped_prefix
from replay import P


class DetailProbeTests(unittest.TestCase):
    def test_groups_have_zero_mean_residual_and_shift_locally(self):
        v = torch.arange(P, dtype=torch.float64).reshape(1, 1, P, 1)
        pooled, residual, shifted = local_detail(v)
        expected = torch.arange(8, dtype=v.dtype) * 32 + 15.5
        torch.testing.assert_close(pooled[0, 0, :, 0], expected.repeat_interleave(32))
        torch.testing.assert_close(residual.view(8, 32).mean(1), torch.zeros_like(expected))
        torch.testing.assert_close(residual + pooled, v)
        for start in range(0, P, 32):
            torch.testing.assert_close(shifted[..., start:start + 16, :], residual[..., start + 16:start + 32, :])
            torch.testing.assert_close(shifted[..., start + 16:start + 32, :], residual[..., start:start + 16, :])

    def test_signs_are_shared_and_norm_matching_is_per_head_query(self):
        signs = sign_table()
        torch.testing.assert_close(signs, sign_table(), rtol=0, atol=0)
        self.assertEqual(signs.shape, (8, 8, 64))
        self.assertTrue((signs.abs() == 1).all())
        residual = torch.arange(1, 1 + 2 * 8 * 2 * 64, dtype=torch.float64).reshape(2, 8, 2, 64)
        shifted = residual.flip(-1) * 2
        probs = torch.eye(2, dtype=residual.dtype).expand(2, 8, -1, -1)
        delta = read_errors(probs, residual, shifted, signs)
        torch.testing.assert_close(delta[0], -residual)
        torch.testing.assert_close(delta[1], -shifted)
        for i, sign in enumerate(signs):
            torch.testing.assert_close(delta[2 + i] / delta[0], sign[None, :, None, :].expand_as(delta[0]).double())
        torch.testing.assert_close(delta[-1], -shifted / 2)
        with self.assertRaisesRegex(ValueError, 'zero shifted read error'):
            read_errors(probs, residual, torch.zeros_like(shifted), signs)

    def test_context_replaces_only_requested_positions_within_batch(self):
        prefix = torch.arange(3 * P).reshape(3, P)
        original = prefix.clone()
        for (_, span), (start, stop) in zip(RANGES, ((0, 32), (128, 160), (223, 255)), strict=True):
            changed = swapped_prefix(prefix, span)
            torch.testing.assert_close(changed[:, start:stop], original.roll(1, 0)[:, start:stop])
            torch.testing.assert_close(changed[:, :start], original[:, :start])
            torch.testing.assert_close(changed[:, stop:], original[:, stop:])
            torch.testing.assert_close(changed[:, 255], original[:, 255])
        torch.testing.assert_close(prefix, original)
        self.assertEqual(list(batch_slices(17, 8)), [slice(0, 8), slice(8, 17)])


if __name__ == '__main__':
    unittest.main()
