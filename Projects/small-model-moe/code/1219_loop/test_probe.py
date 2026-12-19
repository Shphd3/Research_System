"""Small CPU tests for V-source, position, and routing diagnostics."""

import unittest

import torch

from probe import fuse_values, l9_values, mean_group_values, route_overlap, select_routes
from replay import P


class ProbeTests(unittest.TestCase):
    def test_drop_v6_renormalizes_and_grouped_raw_keeps_suffix_and_other_sources(self):
        slots = tuple(torch.full((1, 1, 3, 1), float(value)) for value in (1, 2, 3, 4, 10))
        gates = torch.tensor([.1, .2, .1, .2, .4]).expand(1, 1, 3, 5)
        dropped = fuse_values(slots, gates, "drop_v6")
        expected = torch.full_like(slots[0], (.1 + .4 + .3 + .8) / .6)
        torch.testing.assert_close(dropped, expected)
        replacement = torch.full((1, 1, 2, 1), 5.)
        grouped = fuse_values(slots, gates, "group_raw_v6", replacement)
        torch.testing.assert_close(grouped.flatten(), torch.tensor([3.6, 3.6, 5.6]))
        self.assertIs(fuse_values(slots, gates, "only_v0"), slots[0])
        self.assertIs(fuse_values(slots, gates, "only_v6"), slots[-1])

    def test_group_means_are_broadcast_back_to_original_positions(self):
        groups = torch.tensor([[[1, 0, 1, 0]]])
        values = torch.tensor([[[[4.], [1.], [6.], [9.]]]])
        expected = torch.tensor([[[[5.], [5.], [5.], [5.]]]])
        values[0, 0, 3, 0] = 3
        expected[0, 0, [1, 3], 0] = 2
        torch.testing.assert_close(mean_group_values(groups, values, 2), expected)

    def test_l9_moves_only_the_designated_prefix_channels(self):
        raw = torch.arange(P + 2).float().view(1, 1, -1, 1)
        fused = raw + 1000
        key = raw + 2000
        grouped = torch.tensor([7., 8.]).view(1, 2, 1, 1).expand(1, 2, P, 1)
        moved_key, moved = l9_values(key, torch.cat((raw, fused), dim=-1), grouped, True)
        moved_raw, moved_fused = moved.chunk(2, dim=-1)
        torch.testing.assert_close(moved_key, key.repeat_interleave(2, dim=1))
        torch.testing.assert_close(moved_raw[..., :P, :], raw[..., :P, :].roll(P // 2, dims=-2).expand(1, 2, P, 1))
        torch.testing.assert_close(moved_fused[..., :P, :], grouped)
        torch.testing.assert_close(moved[..., P:, :], torch.cat((raw, fused), dim=-1)[..., P:, :].expand(1, 2, 2, 2))

    def test_route_scores_include_auxfree_bias_and_overlap_ignores_rank(self):
        logits = torch.tensor([[4., 3., 2., -4.]])
        bias = torch.tensor([0., 0., 0., 1.])
        selected = select_routes(logits, bias, 3)
        torch.testing.assert_close(selected, torch.tensor([[3, 0, 1]]))
        torch.testing.assert_close(route_overlap(selected, torch.tensor([[1, 3, 0]])), torch.ones(1))
        torch.testing.assert_close(route_overlap(selected, torch.tensor([[1, 2, 0]])), torch.tensor([2 / 3]))


if __name__ == "__main__":
    unittest.main()
