import unittest

import numpy as np
import torch

from cross import bucket_mass_nll, replay_route, target_groups
from kv_probe import predictions


class CrossTests(unittest.TestCase):
    def test_mass_uses_whole_target_bucket_and_whole_vocabulary(self):
        counts = torch.tensor([1., 2., 3., 4., 5., 6.], dtype=torch.float64)
        logits = counts.log().expand(1, 3, -1)
        ids = torch.tensor([[4, 1, 5]])
        buckets = torch.tensor([0, 0, 1, 2, 3, 4])
        members = tuple(torch.where(buckets == bucket)[0] for bucket in range(5))
        mass = bucket_mass_nll(logits[:, :-1], buckets[ids[:, 1:]], members)
        total, _ = predictions(logits, ids)
        torch.testing.assert_close(mass, torch.tensor([[21 / 3, 21 / 6]], dtype=counts.dtype).log())
        torch.testing.assert_close(total - mass, torch.tensor([[3 / 2, 1.]], dtype=counts.dtype).log())

    def test_route_replay_preserves_order_and_exact_weights_at_every_position(self):
        ids = torch.tensor([[7, 3, 2, 1], [4, 0, 5, 6]])
        weights = torch.tensor([[.4, .3, .2, .1], [.7, .15, .10, .05]])
        native_ids, native_weights = ids.flip(-1), weights.flip(-1)
        recorded = {loop: (ids + loop, weights) for loop in range(6, 10)}
        for loop in range(6, 10):
            replayed = replay_route(recorded, loop, None, None, native_ids, native_weights)
            torch.testing.assert_close(replayed[0], ids + loop, rtol=0, atol=0)
            torch.testing.assert_close(replayed[1], weights, rtol=0, atol=0)
        unchanged = replay_route(recorded, 5, None, None, native_ids, native_weights)
        self.assertIs(unchanged[0], native_ids)
        self.assertIs(unchanged[1], native_weights)

    def test_groups_follow_next_token_and_target_document(self):
        ids = np.array([[2, 0, 1, 2, 2, 2]])
        documents = np.array([[7, 7, 7, 7, 8, 8]])
        groups = target_groups(ids, documents, np.array([0, 0, 4]))
        expected = {
            "all": [1, 1, 1, 1, 1], "common": [1, 1, 0, 0, 0],
            "common_known": [0, 1, 0, 0, 0], "unk": [1, 0, 0, 0, 0],
            "rare": [0, 0, 1, 1, 1], "rare_first": [0, 0, 0, 1, 0],
            "rare_repeat": [0, 0, 1, 0, 1], "rare_distant": [0, 0, 0, 0, 0],
        }
        for name, values in expected.items():
            np.testing.assert_array_equal(groups[name], [values], err_msg=name)


if __name__ == "__main__":
    unittest.main()
