import unittest

import torch
from torch.nn import functional as F

from gate import calibration_tables, latest_logits, swap_adjacent_rows


class GateTests(unittest.TestCase):
    def test_calibration_groups_current_tokens_and_falls_back_to_static(self):
        ids = torch.tensor([[1, 2, 1], [2, 1, 3]])
        sources = torch.tensor([[[0, 6], [3, 4], [1, 6]], [[3, 5], [0, 5], [2, 3]]])
        probs = F.one_hot(sources, num_classes=7).float()
        static, by_token, counts = calibration_tables(ids, probs, vocab_size=5)

        torch.testing.assert_close(counts, torch.tensor([0, 3, 2, 1, 0]))
        torch.testing.assert_close(static, probs.mean(dim=(0, 1)))
        torch.testing.assert_close(by_token[1], (probs[0, 0] + probs[0, 2] + probs[1, 1]) / 3)
        torch.testing.assert_close(by_token[2], (probs[0, 1] + probs[1, 0]) / 2)
        torch.testing.assert_close(by_token[3], probs[1, 2])
        torch.testing.assert_close(by_token[0], static)
        torch.testing.assert_close(by_token[4], static)

    def test_swap_moves_only_adjacent_rows_and_keeps_positions_and_heads(self):
        logits = torch.arange(4 * 3 * 2 * 7).view(4, 3, 2, 7)
        swapped = swap_adjacent_rows(logits)
        torch.testing.assert_close(swapped, logits[[1, 0, 3, 2]])
        torch.testing.assert_close(swap_adjacent_rows(swapped), logits)

    def test_latest_selects_only_v6(self):
        logits = torch.arange(2 * 3 * 2 * 7, dtype=torch.float32).view(2, 3, 2, 7)
        replacement = latest_logits(logits)
        self.assertTrue(torch.isneginf(replacement[..., :-1]).all())
        torch.testing.assert_close(replacement[..., -1], torch.zeros_like(logits[..., -1]))
        expected = torch.zeros_like(logits)
        expected[..., 6] = 1
        torch.testing.assert_close(replacement.softmax(dim=-1), expected)


if __name__ == "__main__":
    unittest.main()
