"""CPU checks for the fixed unet2 recipe and distributed update contracts."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import runner
import single
from train_v7 import average_gradients, model_config, split_microbatches


class V7Tests(unittest.TestCase):
    def test_preserves_training_recipe(self):
        parent = dict(name=single.PARENT, d_model=640, steps=6000, global_batch=128,
                      micro_batch=8, seq=1024, seed=42, lr=0.0006, kv_refresh_loops=[1, 2, 4, 6])
        source = SimpleNamespace(get_d3_v6_configs=lambda: {single.PARENT: parent})
        unet = dict(stride=2, kv_rank=0, ngram=0, aux_ntp=0.0, hash_rows=65536,
                    hash_dim=64, kv_refresh_loops=[1, 2, 4, 7])
        arch = SimpleNamespace(config=lambda arm: {'unet2': dict(unet, seq=512, d_model=512,
                                                              global_batch=64, seed=0)}[arm])
        self.assertEqual(model_config(source, arch), dict(single.model_config(source), residual=384, **unet))

    def test_rank_shards_reconstitute_single_worker_order(self):
        sampler = runner.Sampler(301, 8, 42)
        reference = runner.Sampler(301, 8, 42)
        for _ in range(4):
            shards = split_microbatches(sampler.next_update(16))
            self.assertEqual([shard.shape for shard in shards], [(8, 8), (8, 8)])
            np.testing.assert_array_equal(np.concatenate(shards), reference.next_update(16))
        self.assertEqual(runner.token_counts(2 * 8 * 8, 1024), (130944, 131072))

    def test_gradient_average_preserves_globally_unused_parameters(self):
        model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1)) for _ in range(3)])
        model[0].grad = torch.tensor([2.0])
        peer = iter((torch.tensor([1, 1, 0], dtype=torch.int32), torch.tensor([4.0]), torch.tensor([6.0])))
        with patch('train_v7.dist.all_reduce', side_effect=lambda value: value.add_(next(peer))) as reduce:
            average_gradients(model)
        self.assertEqual(reduce.call_count, 3)
        torch.testing.assert_close(model[0].grad, torch.tensor([3.0]))
        torch.testing.assert_close(model[1].grad, torch.tensor([3.0]))
        self.assertIsNone(model[2].grad)


if __name__ == '__main__':
    unittest.main()
