"""CPU checks for fixed target coordinates, prefix boundaries and slot budgets."""

import unittest

import torch

from boundary import OFFSETS, POLICIES, address_plan, aligned_suffix, known_prefix
from replay import P, SPAN, T


class BoundaryTests(unittest.TestCase):
    def test_offsets_compare_the_same_original_target_and_native_logp(self):
        tokens = torch.arange(SPAN).view(1, 1, SPAN).expand(1, 2, -1)
        reference = torch.arange(T).view(1, 1, T, 1).expand(1, 2, -1, -1)
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                queries, targets, native = aligned_suffix(tokens, reference, offset)
                self.assertEqual(queries.shape, (1, 2, T - offset))
                torch.testing.assert_close(queries, tokens[..., P + offset:-1])
                torch.testing.assert_close(targets, queries + 1)
                torch.testing.assert_close(targets, native.squeeze(-1) + P + 1)

    def test_visible_address_budget_is_matched_at_common_queries(self):
        self.assertEqual(address_plan(0, POLICIES[0]), (256, 128, 64, 32, 16, 8))
        self.assertEqual(address_plan(0, POLICIES[1]), (8, 16, 32, 64, 128, 256))
        for policy in POLICIES:
            original = address_plan(0, policy)
            for offset in OFFSETS:
                shifted = address_plan(offset, policy)
                for query in range(offset, T):
                    self.assertEqual(tuple(slots + query - offset + 1 for slots in shifted),
                                     tuple(slots + query + 1 for slots in original))
        for offset in OFFSETS:
            self.assertEqual(sum(address_plan(offset, POLICIES[0])), 504 + 6 * offset)
            self.assertEqual(sum(address_plan(offset, POLICIES[1])), 504 + 6 * offset)

    def test_known_prefix_uses_each_tasks_own_history_before_the_query(self):
        positions = torch.arange(P + T).view(1, 1, -1, 1)
        q = positions.expand(2, 1, -1, -1).clone()
        q[1, :, P + 1:] += 1000
        qkv = (q, q + 1, q + 2)
        shared = known_prefix(qkv, 1)[0]
        torch.testing.assert_close(shared[0], shared[1])
        shifted = known_prefix(qkv, 4)
        for full, prefix in zip(qkv, shifted, strict=True):
            self.assertEqual(prefix.shape[-2], P + 4)
            torch.testing.assert_close(prefix[..., -T:, :], full[..., P + 4 - T:P + 4, :])
            self.assertFalse(torch.equal(prefix[0, :, -T:], prefix[1, :, -T:]))


if __name__ == "__main__":
    unittest.main()
