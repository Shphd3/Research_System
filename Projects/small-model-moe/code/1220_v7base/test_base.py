"""CPU checks for the base recipe, sampler restore and per-rank memory records."""

import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch, sentinel

import numpy as np

import train_base as base


class BaseTests(unittest.TestCase):
    def test_base_changes_only_stride_relative_to_unet2(self):
        parent = dict(name=base.single.PARENT, d_model=640, steps=6000, global_batch=128,
                      micro_batch=8, seq=1024, seed=42, lr=6e-4, kv_refresh_loops=[1, 2, 4, 6])
        source = SimpleNamespace(get_d3_v6_configs=lambda: {base.single.PARENT: parent})
        arm_options = dict(kv_rank=0, ngram=0, aux_ntp=0.0, hash_rows=65536,
                           hash_dim=64, kv_refresh_loops=[1, 2, 4, 7])
        arch = SimpleNamespace(config=lambda arm: dict(arm_options, stride={'base': 1, 'unet2': 2}[arm]))
        cfg = base.model_config(source, arch)
        self.assertEqual(cfg, dict(base.v7.model_config(source, arch), stride=1))
        self.assertEqual((cfg['d_model'], cfg['residual'], cfg['steps']), (384, 384, 76294))
        self.assertEqual(cfg['kv_refresh_loops'], [1, 2, 4, 7])

    def test_rebatching_preserves_sample_order_and_hash_after_resume(self):
        rows = np.arange(301 * 3, dtype=np.int64).reshape(301, 3)
        sampler = base.runner.Sampler(len(rows), 8, 42)
        for _ in range(2):
            sampler.next_update(16)
        resumed = base.runner.Sampler(len(rows), 8, 42)
        resumed.load_state_dict(sampler.state_dict())
        indices = resumed.next_update(16)
        np.testing.assert_array_equal(indices, sampler.next_update(16))
        host = rows[indices]
        expected_hash = hashlib.sha256(host.tobytes()).digest()
        for micro_batch, local_accum in ((8, 8), (4, 16)):
            with self.subTest(micro_batch=micro_batch):
                shards = base.split_microbatches(host, micro_batch)
                self.assertEqual([part.shape for part in shards], [(local_accum, micro_batch, 3)] * 2)
                np.testing.assert_array_equal(shards[0].reshape(64, 3), host[:8].reshape(64, 3))
                merged = np.concatenate(shards).reshape(host.shape)
                self.assertEqual(hashlib.sha256(merged.tobytes()).digest(), expected_hash)
        self.assertEqual(base.runner.token_counts(128, 1024), (130944, 131072))

    def test_memory_record_is_local_to_the_given_rank_device(self):
        with patch('train_base.torch.cuda.mem_get_info', return_value=(10, 32)) as info, \
                patch('train_base.torch.cuda.max_memory_allocated', return_value=20) as allocated, \
                patch('train_base.torch.cuda.max_memory_reserved', return_value=22) as reserved:
            result = base.memory_record(1, sentinel.device, 3, 'smoke_eval')
        for query in (info, allocated, reserved):
            query.assert_called_once_with(sentinel.device)
        self.assertEqual(result, dict(rank=1, step=3, phase='smoke_eval', device_total_bytes=32,
                                      free_bytes=10, max_memory_allocated=20, max_memory_reserved=22))


if __name__ == '__main__':
    unittest.main()
