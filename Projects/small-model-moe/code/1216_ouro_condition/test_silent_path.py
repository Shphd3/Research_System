"""Unit tests for silent_path.hide_column using CPU PyTorch."""

from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F

from silent_path import hide_column


class TestHideColumn(unittest.TestCase):
    def test_causal_non_arithmetic_values_and_immutability(self) -> None:
        q = torch.zeros(1, 1, 3, 2)
        k = torch.zeros(1, 1, 3, 2)
        v = torch.tensor([[[[1.0], [10.0], [7.0]]]])
        q_orig, k_orig, v_orig = q.clone(), k.clone(), v.clone()

        baseline = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        expected_baseline = torch.tensor([[[[1.0], [5.5], [6.0]]]])
        torch.testing.assert_close(baseline, expected_baseline)

        with hide_column(pos=1, expected=1):
            masked = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        expected_masked = torch.tensor([[[[1.0], [5.5], [4.0]]]])
        torch.testing.assert_close(masked, expected_masked)
        self.assertTrue(torch.equal(q, q_orig))
        self.assertTrue(torch.equal(k, k_orig))
        self.assertTrue(torch.equal(v, v_orig))

        after = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(after, baseline)

    def test_no_mask_non_causal_only_blocks_strictly_later_queries(self) -> None:
        q = torch.zeros(1, 1, 3, 2)
        k = torch.zeros(1, 1, 3, 2)
        v = torch.tensor([[[[1.0], [10.0], [7.0]]]])

        with hide_column(pos=1, expected=1):
            out = F.scaled_dot_product_attention(q, k, v)

        expected = torch.tensor([[[[6.0], [6.0], [4.0]]]])
        torch.testing.assert_close(out, expected)

    def test_bool_mask_2d_preserves_existing_blocks_and_input(self) -> None:
        q = torch.zeros(1, 2, 4, 2)
        k = torch.zeros(1, 2, 4, 2)
        v = torch.tensor([1.0, 20.0, 4.0, 100.0]).view(1, 1, 4, 1).expand(1, 2, 4, 1).clone()

        mask = torch.ones(4, 4, dtype=torch.bool).tril()
        mask[3, 0] = False
        mask_orig = mask.clone()

        with hide_column(pos=1, expected=1):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

        expected = torch.tensor([1.0, 10.5, 2.5, 52.0]).view(1, 1, 4, 1).expand(1, 2, 4, 1)
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.equal(mask, mask_orig))

    def test_bool_and_float_4d_masks_and_bias_preservation(self) -> None:
        gen = torch.Generator().manual_seed(0)
        q = torch.randn(2, 2, 4, 3, generator=gen)
        k = torch.randn(2, 2, 4, 3, generator=gen)
        v = torch.randn(2, 2, 4, 3, generator=gen)

        bmask = torch.ones(2, 1, 4, 4, dtype=torch.bool).tril()
        bmask[0, 0, 3, 0] = False
        bmask_orig = bmask.clone()
        bref_mask = bmask.clone()
        bref_mask[:, :, 2:, 1] = False
        bref = F.scaled_dot_product_attention(q, k, v, attn_mask=bref_mask, is_causal=False)

        with hide_column(pos=1, expected=1):
            bout = F.scaled_dot_product_attention(q, k, v, attn_mask=bmask, is_causal=False)

        torch.testing.assert_close(bout, bref)
        self.assertTrue(torch.equal(bmask, bmask_orig))

        fmask = torch.zeros(2, 1, 4, 4)
        upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
        fmask[:, :, upper] = float("-inf")
        fmask[0, 0, 3, 0] = float("-inf")
        fmask[1, 0, 2, 0] = 0.75
        fmask_orig = fmask.clone()
        fref_mask = fmask.clone()
        fref_mask[:, :, 2:, 1] = float("-inf")
        fref = F.scaled_dot_product_attention(q, k, v, attn_mask=fref_mask, is_causal=False)

        with hide_column(pos=1, expected=1):
            fout = F.scaled_dot_product_attention(q, k, v, attn_mask=fmask, is_causal=False)

        torch.testing.assert_close(fout, fref)
        self.assertTrue(torch.equal(fmask, fmask_orig))

    def test_float_2d_mask_and_scale_passthrough(self) -> None:
        gen = torch.Generator().manual_seed(1)
        q = torch.randn(1, 2, 4, 4, generator=gen)
        k = torch.randn(1, 2, 4, 4, generator=gen)
        v = torch.randn(1, 2, 4, 4, generator=gen)

        fmask = torch.zeros(4, 4)
        fmask[torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)] = float("-inf")
        fmask_orig = fmask.clone()
        ref_mask = fmask.clone()
        ref_mask[2:, 1] = float("-inf")

        ref_scaled = F.scaled_dot_product_attention(
            q, k, v, attn_mask=ref_mask, is_causal=False, scale=2.5, dropout_p=0.0
        )
        ref_default = F.scaled_dot_product_attention(
            q, k, v, attn_mask=ref_mask, is_causal=False
        )

        with hide_column(pos=1, expected=1):
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=fmask, is_causal=False, scale=2.5, dropout_p=0.0
            )

        torch.testing.assert_close(out, ref_scaled)
        self.assertFalse(torch.allclose(out, ref_default))
        self.assertTrue(torch.equal(fmask, fmask_orig))

    def test_boundary_positions_first_and_last(self) -> None:
        q = torch.zeros(1, 1, 3, 2)
        k = torch.zeros(1, 1, 3, 2)
        v = torch.tensor([[[[1.0], [10.0], [7.0]]]])

        with hide_column(pos=0, expected=1):
            out_first = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(out_first, torch.tensor([[[[1.0], [10.0], [8.5]]]]))

        baseline = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        with hide_column(pos=2, expected=1):
            out_last = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(out_last, baseline)

    def test_call_count_verification_and_restoration(self) -> None:
        orig = F.scaled_dot_product_attention
        q = torch.zeros(1, 1, 3, 2)
        k = torch.zeros(1, 1, 3, 2)
        v = torch.tensor([[[[1.0], [10.0], [7.0]]]])

        with hide_column(pos=1, expected=2):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertIs(F.scaled_dot_product_attention, orig)

        with self.assertRaises(RuntimeError):
            with hide_column(pos=1, expected=2):
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertIs(F.scaled_dot_product_attention, orig)

        with self.assertRaisesRegex(ValueError, "boom"):
            with hide_column(pos=1, expected=2):
                raise ValueError("boom")
        self.assertIs(F.scaled_dot_product_attention, orig)

    def test_invalid_inputs_rejected(self) -> None:
        orig = F.scaled_dot_product_attention
        q = torch.zeros(1, 2, 3, 2)
        k = torch.zeros(1, 2, 3, 2)
        v = torch.zeros(1, 2, 3, 2)

        with self.assertRaises(ValueError):
            with hide_column(pos=-1, expected=1):
                pass
        with self.assertRaises(ValueError):
            with hide_column(pos=True, expected=1):
                pass
        with self.assertRaises(ValueError):
            with hide_column(pos=1, expected=-1):
                pass

        with self.assertRaises(ValueError):
            with hide_column(pos=3, expected=1):
                F.scaled_dot_product_attention(q, k, v, is_causal=True)

        with self.assertRaises(ValueError):
            with hide_column(pos=0, expected=1):
                F.scaled_dot_product_attention(torch.zeros(1, 2, 1, 2), k, v, is_causal=True)

        with self.assertRaises(ValueError):
            with hide_column(pos=0, expected=1):
                F.scaled_dot_product_attention(
                    torch.zeros(2, 3, 2), torch.zeros(2, 3, 2), torch.zeros(2, 3, 2)
                )

        with self.assertRaises(TypeError):
            with hide_column(pos=1, expected=1):
                F.scaled_dot_product_attention(q, k, v, torch.ones(3, 3, dtype=torch.bool))

        with self.assertRaises(ValueError):
            with hide_column(pos=1, expected=1):
                F.scaled_dot_product_attention(
                    q, k, v, attn_mask=torch.ones(1, 2, 3, 3, dtype=torch.bool)
                )

        with self.assertRaises(ValueError):
            with hide_column(pos=1, expected=1):
                F.scaled_dot_product_attention(
                    q, k, v, attn_mask=torch.zeros(3, 3, dtype=torch.int64)
                )

        with self.assertRaises(ValueError):
            with hide_column(pos=1, expected=1):
                F.scaled_dot_product_attention(
                    q, k, v, attn_mask=torch.ones(3, 3, dtype=torch.bool), is_causal=True
                )

        self.assertIs(F.scaled_dot_product_attention, orig)


if __name__ == "__main__":
    unittest.main()
