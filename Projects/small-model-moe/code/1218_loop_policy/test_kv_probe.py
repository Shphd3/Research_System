import unittest
from types import SimpleNamespace

import torch

from kv_probe import block_pairs, choose_value_pairs, merge_slots, pair_average, query_positions, rotate


class KVProbeTests(unittest.TestCase):
    def test_queries_end_at_final_block_with_next_token(self):
        torch.testing.assert_close(query_positions(512), torch.arange(3, 508, 4))

    def test_value_average_preserves_positions_and_cross_document_pairs(self):
        values = torch.arange(8, dtype=torch.float32).view(1, 1, 8, 1)
        docs = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]])
        averaged = pair_average(values, block_pairs(docs))
        expected = torch.tensor([0.5, 0.5, 2, 3, 4.5, 4.5, 6.5, 6.5])
        torch.testing.assert_close(averaged.flatten(), expected)

    def test_aligned_key_average_restores_position_and_slot_embedding(self):
        keys = torch.tensor([[[[1., 0.], [3., 0.], [6., 1.], [8., 1.]]]])
        angles = torch.tensor([0., 0.5, 1., 1.5]).view(1, 1, 4, 1)
        embedding = torch.tensor([[[[5., -2.]]]])
        net = SimpleNamespace(cos=angles.cos(), sin=angles.sin(), slot_k_emb=[embedding], h=1, dh=2)
        positioned = rotate(keys, net.cos, net.sin) + embedding
        eligible = torch.tensor([[True, False]])
        aligned, values = merge_slots(net, [positioned], [keys], (0,), "K", eligible)
        expected_content = torch.tensor([[[[2., 0.], [2., 0.], [6., 1.], [8., 1.]]]])
        expected = rotate(expected_content, net.cos, net.sin) + embedding
        torch.testing.assert_close(aligned[0], expected)
        self.assertTrue(torch.equal(aligned[0][:, :, 2:], positioned[:, :, 2:]))
        self.assertIs(values[0], keys)

        post, _ = merge_slots(net, [positioned], [keys], (0,), "Kpost", eligible)
        expected_post = positioned.clone()
        expected_post[:, :, :2] = positioned[:, :, :2].mean(dim=2, keepdim=True)
        torch.testing.assert_close(post[0], expected_post)

    def test_near_far_tie_and_document_boundaries(self):
        values = torch.tensor([[[[1., 0.], [1., 0.], [1., 0.], [1., 0.],
                                 [1., 0.], [-1., 0.], [1., 0.], [1., 0.],
                                 [1., 0.], [1., 0.], [1., 0.], [-1., 0.]]]])
        eligible = torch.tensor([[True, True, True, True, True, False]])
        near = torch.tensor([[True, False, False, True, False, False]])
        far = torch.tensor([[False, True, True, False, False, False]])
        torch.testing.assert_close(choose_value_pairs(values, eligible, "Vnear"), near)
        torch.testing.assert_close(choose_value_pairs(values, eligible, "Vfar"), far)


if __name__ == "__main__":
    unittest.main()
