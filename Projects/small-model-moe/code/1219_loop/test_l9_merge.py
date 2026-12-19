"""CPU tests for paired-query group weights and causal L9 replay."""

import unittest

import torch
from torch.nn import functional as F

from l9_merge import N_GROUPS, group_prefix, prefix_probabilities
from model import expand_kv
from replay import P, T, tail_attention


class L9MergeTests(unittest.TestCase):
    def test_means_each_paired_heads_probabilities_after_softmax(self):
        k = torch.linspace(-1, 1, P + T).view(1, 1, -1, 1).repeat(1, 2, 1, 1)
        k[:, 1] *= -1
        q = torch.full((1, 4, P + T, 1), 80.0)
        amplitudes = torch.tensor([2., -6., 1., 3.])
        q[:, :, P - T:P, 0] = amplitudes.view(1, 4, 1)
        actual = prefix_probabilities(q, k)
        individual = torch.stack([(amplitudes[i] * k[0, i // 2, :P, 0]).softmax(dim=-1)
                                  for i in range(4)])
        expected = individual.view(1, 2, 2, P).mean(dim=2)
        torch.testing.assert_close(actual, expected)
        wrong = (amplitudes[:2].mean() * k[0, 0, :P, 0]).softmax(dim=-1)
        self.assertFalse(torch.allclose(actual[0, 0], wrong))

    def test_group_budget_and_shared_value_pooling(self):
        q = torch.ones((1, 8, P + T, 1))
        k = torch.linspace(-1, 1, P + T).view(1, 1, -1, 1).repeat(1, 4, 1, 1)
        values = torch.cat((3 * k, 7 - 2 * k), dim=-1)
        (groups, pooled_k, pooled_v, bias), counts = group_prefix(q, k, values)
        self.assertEqual(counts.shape, (1, 4, N_GROUPS))
        torch.testing.assert_close(counts[..., :-1], torch.ones_like(counts[..., :-1]))
        torch.testing.assert_close(counts[..., -1], torch.full((1, 4), 173))
        torch.testing.assert_close(groups[..., P - 1], torch.zeros((1, 4), dtype=torch.long))
        torch.testing.assert_close(pooled_v[..., :1], 3 * pooled_k)
        torch.testing.assert_close(pooled_v[..., 1:], 7 - 2 * pooled_k)
        torch.testing.assert_close(bias[..., :-1], torch.zeros_like(bias[..., :-1]))

    def test_full_retention_matches_native_and_merge_hides_future_suffix(self):
        rng = torch.Generator().manual_seed(9)
        q = torch.randn((1, 2, P + T, 4), generator=rng)
        k = torch.randn((1, 1, P + T, 4), generator=rng)
        v = torch.randn((1, 1, P + T, 8), generator=rng)
        bank, _ = group_prefix(q, k, v)
        bank = tuple(tensor.repeat_interleave(2, dim=1) for tensor in bank)
        k, v = expand_kv(q, k, v)
        future = torch.ones((T, T), dtype=torch.bool).triu(1)
        native = F.scaled_dot_product_attention(q, k, v, is_causal=True)[..., P:, :]
        full = tail_attention(q[..., P:, :], k[..., P:, :], v[..., P:, :], k[..., :P, :], v[..., :P, :], future)
        torch.testing.assert_close(full, native)

        def compressed(keys, values):
            return tail_attention(q[..., P:, :], keys[..., P:, :], values[..., P:, :], k[..., :P, :], v[..., :P, :],
                                  future, bank, mode="merge", verify_joint=True)

        changed_k, changed_v = k.clone(), v.clone()
        changed_k[..., -1, :] += 2
        changed_v[..., -1, :] += 7
        first = compressed(k, v)
        changed = compressed(changed_k, changed_v)
        torch.testing.assert_close(first[..., :-1, :], changed[..., :-1, :], rtol=0, atol=0)
        self.assertFalse(torch.allclose(first[..., -1, :], changed[..., -1, :]))


if __name__ == "__main__":
    unittest.main()
