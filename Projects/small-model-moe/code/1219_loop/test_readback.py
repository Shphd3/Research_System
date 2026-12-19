"""CPU checks for prefix pooling, GQA readback, and causal boundaries."""

import math
import unittest

import numpy as np
import torch

import model
from readback import GROUP_SIZE, N_GROUPS, PREFIX, build_model, compressed_prefix, shallow_read, split_batch, suffix_bias


class ReadbackTests(unittest.TestCase):
    def test_group_end_queries_read_each_gqa_head_before_probability_averaging(self):
        q = torch.full((1, 4, PREFIX + 1, 1), 30.0)
        amplitudes = torch.tensor([2., -5., 1., 3.])
        q[:, :, GROUP_SIZE - 1:PREFIX:GROUP_SIZE, 0] = amplitudes.view(1, 4, 1)
        k = torch.linspace(-1, 1, GROUP_SIZE).repeat(N_GROUPS).view(1, 1, PREFIX, 1).repeat(1, 2, 1, 1)
        k[:, 1] *= -1
        v = torch.arange(2 * PREFIX).view(1, 2, PREFIX, 1).float()
        actual = shallow_read(q, k, v)
        expected = torch.empty((1, 2, N_GROUPS, 1))
        for kv in range(2):
            for group in range(N_GROUPS):
                positions = slice(group * GROUP_SIZE, (group + 1) * GROUP_SIZE)
                keys = k[0, kv, positions, 0]
                weights = torch.stack([(a * keys).softmax(dim=-1) for a in amplitudes[2 * kv:2 * kv + 2]])
                expected[0, kv, group, 0] = weights.mean(0) @ v[0, kv, positions, 0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(shallow_read(q, k, v, shift=True), expected.roll(-1, dims=2))

    def test_uniform_aligned_read_is_pooling_and_shift_keeps_original_subtraction(self):
        q = torch.zeros((1, 4, PREFIX, 1))
        k0 = torch.randn((1, 2, PREFIX, 1), generator=torch.Generator().manual_seed(8))
        k6 = k0 + 2
        raw = torch.arange(PREFIX).float().view(1, 1, PREFIX, 1).expand(1, 2, -1, -1)
        fused = 3 + 2 * raw
        values = torch.cat((raw, fused), dim=-1)
        gate = torch.full_like(raw[..., 0], 0.25)
        pool_k, pool_v = compressed_prefix("pool", q, k6, values)
        self.assertEqual(pool_k.shape, (1, 2, 4, 1))
        self.assertEqual(pool_v.shape, (1, 2, 4, 2))
        aligned = compressed_prefix("aligned", q, k6, values, k0, gate)
        torch.testing.assert_close(aligned[0], pool_k, rtol=0, atol=0)
        torch.testing.assert_close(aligned[1], pool_v, rtol=0, atol=0)
        shifted_k, shifted_v = compressed_prefix("shift", q, k6, values, k0, gate)
        raw_mean, fused_mean = pool_v.chunk(2, dim=-1)
        read = raw_mean.roll(-1, dims=2)
        torch.testing.assert_close(shifted_k, pool_k, rtol=0, atol=0)
        torch.testing.assert_close(shifted_v, torch.cat((read, fused_mean + 0.25 * (read - raw_mean)), dim=-1))

    def test_prefix_and_suffix_are_causal_and_training_keeps_255_targets(self):
        bias = suffix_bias(127, torch.device("cpu"))
        self.assertEqual(bias.shape, (127, 131))
        torch.testing.assert_close(bias[:, :4], torch.full((127, 4), math.log(32)))
        torch.testing.assert_close(torch.isneginf(bias[:, 4:]), torch.ones((127, 127), dtype=torch.bool).triu(1))
        self.assertEqual(bias[0, 4], 0)
        self.assertEqual(bias[-1, -1], 0)
        rows = np.arange(512, dtype=np.uint16)[None]
        inputs, targets = split_batch(rows, torch.device("cpu"))
        torch.testing.assert_close(inputs, torch.arange(255)[None])
        torch.testing.assert_close(targets, torch.arange(1, 256)[None])

        cfg = {**model.model_config("v6"), "vocab": 17, "seq": 132, "d_model": 8, "n_heads": 2,
               "n_kv_heads": 1, "head_dim": 4, "n_routed": 4, "d_expert": 8, "d_shared": 4, "og_rank": 2}
        base = build_model("v6", cfg).eval()
        ids = (torch.arange(131) % 17)[None]
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 17
        with torch.inference_mode():
            original = base(ids)
            for arm in ("pool", "aligned", "shift"):
                with self.subTest(arm=arm):
                    net = build_model(arm, cfg).eval()
                    net.load_state_dict(base.state_dict(), strict=True)
                    actual = net(ids)
                    torch.testing.assert_close(actual[:, :PREFIX], original[:, :PREFIX], rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(net(changed)[:, :-1], actual[:, :-1], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
