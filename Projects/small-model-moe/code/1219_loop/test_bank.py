"""CPU checks for same-position donor assignment and last-query replacement."""

import unittest

import torch
from torch.nn import functional as F

from bank import last_query_weights, overlapping_tokens, run_swap, swap_position


class TinyAttention:
    attention_transform = None

    def __init__(self, q, k, v):
        self.q, self.k, self.v = q, k, v

    @staticmethod
    def native(q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)

    def __call__(self, _ids):
        if self.attention_transform is None:
            return self.native(self.q, self.k, self.v, None)
        return self.attention_transform(9, self.q, self.k, self.v, None, None, self.native)


class BankTests(unittest.TestCase):
    def test_offsets_select_word_without_bos_or_adjacent_punctuation(self):
        self.assertEqual(overlapping_tokens([(0, 0), (0, 2), (2, 7), (7, 8)], 3, 7), (2,))

    def test_fused_donors_do_not_change_raw_branch_or_other_positions(self):
        values = torch.arange(24).reshape(3, 1, 4, 2).float()
        unchanged = values.clone()
        donors = torch.tensor([2, 0, 1])
        changed = swap_position(values, 1, donors, "fused")
        expected = values.clone()
        expected[:, :, 1, 1] = values[donors, :, 1, 1]
        torch.testing.assert_close(changed, expected, rtol=0, atol=0)
        torch.testing.assert_close(values, unchanged, rtol=0, atol=0)
        torch.testing.assert_close(swap_position(values, 1, torch.arange(3), "fused"), values)

    def test_only_last_query_changes_by_its_original_attention_mass(self):
        q = torch.ones((2, 1, 3, 1))
        k = torch.tensor([0., 1., 2.]).view(1, 1, 3, 1).expand_as(q)
        raw = torch.tensor([1., 2., 3.]).view(1, 1, 3, 1).expand_as(q)
        fused = torch.tensor([[1., 4., 2.], [1., 7., 2.]]).view_as(q)
        values = torch.cat((raw, fused), dim=-1)
        net = TinyAttention(q, k, values)
        ids = torch.zeros((2, 3), dtype=torch.long)
        native = net(ids)
        donors = torch.tensor([1, 0])
        changed = run_swap(net, ids, 1, donors, "fused", native[..., :-1, :])
        torch.testing.assert_close(changed[..., :-1, :], native[..., :-1, :], rtol=0, atol=0)
        torch.testing.assert_close(changed[..., 0], native[..., 0])
        mass = last_query_weights(q, k, values)[:, 0, 1]
        torch.testing.assert_close(changed[:, 0, -1, 1] - native[:, 0, -1, 1], mass * torch.tensor([3., -3.]))
        raw_control = run_swap(net, ids, 1, donors, "raw", native[..., :-1, :])
        torch.testing.assert_close(raw_control, native)
        self.assertIsNone(net.attention_transform)


if __name__ == "__main__":
    unittest.main()
