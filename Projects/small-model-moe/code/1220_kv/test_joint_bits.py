import unittest

import torch
from torch.nn import functional as F

from joint_bits import (choose, collect, decode_mixed, group_write_vectors, legal_vectors,
                        make_mixed, mixed_forward, pack_mixed)
from model import build_model, model_config
from value_quant import decode, encode, make_plan, quant_forward


class JointBitsTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=8, n_kv_heads=4, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(112)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [2, 4, 6, 8, 1]])
        source = torch.eye(16, dtype=torch.float64).repeat(4, 1, 1)
        source[:, :8, 8:] = 0.25 * torch.eye(8)
        source[:, 8:, :8] = source[:, :8, 8:].transpose(-1, -2)
        self.stats = {write: {'source': source} for write in (4, 6)}

    def test_legal_count_and_cross_terms_flip_the_choice(self):
        vectors = legal_vectors()
        self.assertEqual(len(vectors), 1107)
        self.assertEqual(vectors, tuple(sorted(set(vectors))))
        self.assertTrue(all(len(v) == 8 and sum(v) == 24 and set(v) <= {2, 3, 4} for v in vectors))
        write_vectors = torch.zeros(12, 2, dtype=torch.float64)
        for head in range(4):
            write_vectors[3 * head + 1, 0] = 1
            write_vectors[3 * head, 1] = 2 * (-1) ** head
            write_vectors[3 * head + 2, 1] = 2 * (-1) ** head
        gram = (write_vectors @ write_vectors.T).repeat(2, 1, 1)
        zeros = torch.zeros(2, 12)
        allocation = choose({'gram': gram, 'source': zeros, 'read': zeros})
        self.assertEqual(allocation['write'], (3,) * 8)
        self.assertEqual(allocation['joint'], (2,) * 4 + (4,) * 4)
        self.assertEqual(allocation['source'], vectors[0])
        self.assertEqual(allocation['read'], vectors[0])
        self.assertEqual(allocation['four_two'], (4,) * 4 + (2,) * 4)

    def test_group_projection_equals_sum_of_individual_query_head_writes(self):
        delta = torch.arange(32, dtype=torch.float32).reshape(1, 4, 4, 2) - 13
        weight = (torch.arange(24, dtype=torch.float32).reshape(3, 8) % 7) - 3
        actual = group_write_vectors(delta, weight, heads=2)
        projected = [F.linear(delta[:, h], weight[:, 2 * h:2 * h + 2]) for h in range(4)]
        expected = torch.stack((projected[0] + projected[1], projected[2] + projected[3]))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.sum(dim=0), F.linear(delta.transpose(1, 2).flatten(-2), weight),
                                   rtol=0, atol=0)

    def test_mixed_codes_have_real_bytes_and_match_per_head_quantization(self):
        widths = (4, 2, 3, 2, 2, 4, 3, 4)
        write = 4
        item = make_mixed(self.stats, 'matrix', widths, 'cpu')[write]
        rng = torch.Generator().manual_seed(119)
        x, y = torch.randn(2, 2, 4, 5, 8, generator=rng)
        packed = pack_mixed(x, y, item)
        total = 0
        for bits, (codes, scales) in packed.items():
            self.assertEqual(codes.dtype, torch.uint8)
            self.assertEqual(scales.dtype, torch.float16)
            self.assertEqual(codes.shape[-1], bits)
            self.assertEqual(codes.numel(), codes.untyped_storage().nbytes())
            self.assertEqual(2 * scales.numel(), scales.untyped_storage().nbytes())
            total += codes.untyped_storage().nbytes() + scales.untyped_storage().nbytes()
        self.assertEqual(total, 2 * 5 * sum(bits + 2 for bits in widths[:4]))
        expected = []
        for head, bits in enumerate(widths[:4]):
            single = make_plan(self.stats, 'matrix', bits)[write]
            single['B'] = single['B'][head:head + 1]
            expected.append(decode(*encode(x[:, head:head + 1], y[:, head:head + 1], single), single))
        torch.testing.assert_close(decode_mixed(packed, item), torch.cat(expected, dim=1), rtol=0, atol=0)

    def test_uniform_matches_original_quantization_and_restores_hook(self):
        def passthrough(loop, q, k, v, mask, window, native):
            return native(q, k, v, mask)

        self.net.attention_transform = passthrough
        for mode in ('direct', 'matrix'):
            expected = quant_forward(self.net, self.ids, make_plan(self.stats, mode, 3))
            actual = mixed_forward(self.net, self.ids, make_mixed(self.stats, mode, (3,) * 8, 'cpu'))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertIs(self.net.attention_transform, passthrough)

    @torch.inference_mode()
    def test_collect_normalizes_once_and_preserves_native_hooks(self):
        hook_counts = [len(norm._forward_hooks) for norm in self.net.n1]
        seen = {}

        def observe(loop, q, k, values, mask, window, native):
            if loop == 4:
                seen['fused'] = values[..., 8:]
            return native(q, k, values, mask)

        self.net.attention_transform = observe
        expected = self.net(self.ids)
        record = collect(self.net, self.ids.numpy(), self.stats, 'direct', batch=3, device='cpu')
        self.assertEqual(record['source'].shape, (2, 12))
        self.assertEqual(record['read'].shape, (2, 12))
        self.assertEqual(record['gram'].shape, (2, 12, 12))
        for name in ('source', 'read', 'write'):
            self.assertEqual(record[f'{name}_denominator'].item(), self.ids.numel())
        fused = seen['fused']
        item = make_plan(self.stats, 'direct', 2)[4]
        rebuilt = decode(*encode(fused, fused, item), item) @ item['H'].T
        source_error = (rebuilt[:, 0] - fused[:, 0]).square().sum(dtype=torch.float64) / self.ids.numel()
        torch.testing.assert_close(record['source'][0, 0], source_error, rtol=0, atol=0)
        torch.testing.assert_close(record['gram'], record['gram'].transpose(-2, -1))
        self.assertTrue((record['gram'].diagonal(dim1=-2, dim2=-1) > 0).all())
        self.assertIs(self.net.attention_transform, observe)
        self.assertEqual([len(norm._forward_hooks) for norm in self.net.n1], hook_counts)
        torch.testing.assert_close(self.net(self.ids), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
