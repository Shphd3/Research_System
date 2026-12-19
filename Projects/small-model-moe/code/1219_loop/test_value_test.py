"""CPU checks for energy groups, packed values and intervention scope."""

import unittest

import torch

from value_test import CODE_BYTES, DIM, GROUP_SIZE, P, apply_head_changes, decode, encode, energy_components, grouped, suffix_attention


class ValueTests(unittest.TestCase):
    def test_block_and_interleaved_groups_and_energy(self):
        positions = torch.arange(P, dtype=torch.float64).view(1, 1, P, 1)
        torch.testing.assert_close(grouped(positions, False)[0, 0, 1, :, 0], torch.arange(32, 64).double())
        torch.testing.assert_close(grouped(positions, True)[0, 0, 1, :, 0], torch.arange(1, P, 8).double())
        values = (positions // GROUP_SIZE).double()
        actual = energy_components(values)[0, 0]
        expected = torch.tensor([17.5, 12.25, 5.25, 0., 0., 5.25], dtype=torch.float64)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_all_codes_pay_same_bytes_and_use_quantized_group_values(self):
        z = torch.zeros((1, 1, P, DIM))
        positions = torch.arange(P).float()
        z[0, 0, :, 0] = positions / 10 + 0.0007
        z[0, 0, :, 32] = positions + 0.02
        z[0, 0, :, 33] = 2 * positions + 0.01
        basis = torch.eye(DIM)[None]
        mu = torch.ones((1, DIM))
        for arm in ("A", "B", "C"):
            with self.subTest(arm=arm):
                codes = encode(z, arm)
                self.assertTrue(all(code.dtype == torch.float16 for code in codes))
                self.assertEqual(sum(code.numel() * code.element_size() for code in codes), CODE_BYTES)
                restored = decode(codes, arm, mu, basis) - 1
                torch.testing.assert_close(restored[..., 0], z[..., 0].half().float())
                if arm == "A":
                    torch.testing.assert_close(restored[..., 32], z[..., 32].half().float())
                    torch.testing.assert_close(restored[..., 33], torch.zeros_like(restored[..., 33]))
                else:
                    start = 32 if arm == "B" else 0
                    members = slice(start, 64 if arm == "B" else P, 1 if arm == "B" else 8)
                    position = 39 if arm == "B" else 0
                    for coordinate in (32, 33):
                        expected = z[0, 0, members, coordinate].mean().half().float()
                        torch.testing.assert_close(restored[0, 0, position, coordinate], expected)

    def test_attention_hides_future_and_only_changes_selected_heads(self):
        q = torch.ones((1, 2, 3, 1))
        k = torch.zeros_like(q)
        v = torch.full_like(q, 3.)
        pk = torch.zeros((1, 2, 2, 1))
        pv = torch.zeros_like(pk)
        future = torch.ones((3, 3), dtype=torch.bool).triu(1)
        native, probs = suffix_attention(q, k, v, pk, pv, future)
        changed_suffix = v.clone()
        changed_suffix[..., -1, :] = 100
        later, _ = suffix_attention(q, k, changed_suffix, pk, pv, future)
        torch.testing.assert_close(native[..., :-1, :], later[..., :-1, :], rtol=0, atol=0)
        self.assertFalse(torch.equal(native[..., -1, :], later[..., -1, :]))
        replacement = torch.tensor([[[[2.], [4.]], [[1.], [7.]]]])
        direct, _ = suffix_attention(q, k, v, pk, replacement, future)
        arms = apply_head_changes(native, probs @ (replacement - pv))
        torch.testing.assert_close(arms[0, :, 0], direct[:, 0])
        torch.testing.assert_close(arms[0, :, 1], native[:, 1], rtol=0, atol=0)
        torch.testing.assert_close(arms[1, :, 0], native[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(arms[1, :, 1], direct[:, 1])
        torch.testing.assert_close(arms[2], direct)


if __name__ == "__main__":
    unittest.main()
