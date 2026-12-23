import argparse
import unittest

import torch

from packed_read import read_one, reference_read, unpack3
from value_quant import decode, normal_levels, pack


LENGTHS = (1, 17, 63, 64, 65, 255, 256, 505, 511, 1017, 1024)


def example(batch, d, length, offset, device, rng):
    capacity = length + offset + 5
    q = torch.randn((batch, 8, 3, d), device=device, generator=rng)[:, :, 1:2]
    storage = torch.randn((3, batch, 4, capacity, d), device=device, generator=rng).half()
    k, v0, fused = (tensor[:, :, offset:offset + length] for tensor in storage)
    codes = torch.randint(8, (batch, 4, capacity, d), device=device, generator=rng, dtype=torch.uint8)
    packed = pack(codes, 3)[:, :, offset:offset + length]
    scale = torch.rand((batch, 4, capacity, 1), device=device, generator=rng).half()
    scale[:, :, offset] = 0
    scale = scale[:, :, offset:offset + length]
    levels = torch.tensor(normal_levels(3), dtype=torch.float32, device=device)
    return q, k, v0, fused, packed, scale, levels


class PackedReadTests(unittest.TestCase):
    def test_reference_matches_independent_head_reads_for_views(self):
        rng = torch.Generator().manual_seed(1220)
        for d in (32, 128):
            q, k, v0, fused, packed, scale, levels = example(2, d, 17, 3, 'cpu', rng)
            decoded = decode(packed, scale, {'bits': 3, 'levels': levels})
            for value, s, codebook, expected_value in ((fused, None, None, fused.float()),
                                                        (packed, scale, levels, decoded)):
                actual = reference_read(q, k, v0, value, s, codebook)
                expected = torch.empty_like(actual)
                for row in range(2):
                    for head in range(8):
                        bank = head // 2
                        logits = (k[row, bank].float() * q[row, head, 0]).sum(-1) / d ** 0.5
                        weights = logits.softmax(-1)
                        x = (weights[:, None] * v0[row, bank].float()).sum(0)
                        y = (weights[:, None] * expected_value[row, bank]).sum(0)
                        expected[row, head, 0] = torch.cat((x, y))
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)

    def test_one_token_decodes_known_bit_planes_for_the_correct_group(self):
        d = 32
        q = torch.zeros((1, 8, 1, d))
        k = torch.zeros((1, 4, 1, d), dtype=torch.float16)
        v0 = torch.arange(4, dtype=torch.float16).view(1, 4, 1, 1).expand_as(k)
        planes = torch.tensor([170, 204, 240] * 4, dtype=torch.uint8).view(1, 1, 1, 12).repeat(1, 4, 1, 1)
        scales = torch.tensor([0., 0.5, 1., 2.], dtype=torch.float16).view(1, 4, 1, 1)
        levels = torch.arange(8, dtype=torch.float32) - 3.5
        expected_f = levels.repeat(4).view(1, 1, 1, d) * scales.float()
        actual = reference_read(q, k, v0, planes, scales, levels)
        expected = torch.cat((v0.float(), expected_f), dim=-1).repeat_interleave(2, dim=1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_reference_rejects_mismatched_cache_metadata(self):
        rng = torch.Generator().manual_seed(5)
        q, k, v0, fused, packed, scale, levels = example(1, 32, 1, 0, 'cpu', rng)
        with self.assertRaisesRegex(ValueError, 'both scale and levels'):
            reference_read(q, k, v0, packed, scale)
        with self.assertRaisesRegex(ValueError, 'k must have'):
            reference_read(q, k.float(), v0, fused)
        with self.assertRaisesRegex(ValueError, 'levels must have'):
            reference_read(q, k, v0, packed, scale, levels[:7])


def report(label, actual, expected, *, atol, rtol):
    difference = (actual - expected).abs()
    finite = torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
    print(f'{label} max_abs={difference.max().item():.9g} mean_abs={difference.mean().item():.9g} '
          f'finite={finite}', flush=True)
    if not finite:
        raise FloatingPointError(label)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@torch.inference_mode()
def cuda_check():
    device = torch.device('cuda', torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(1220)
    for d in (32, 128):
        for batch in (1, 2):
            for offset in (0, 3):
                for length in LENGTHS:
                    args = example(batch, d, length, offset, device, rng)
                    q, k, v0, fused, packed, scale, levels = args
                    label = f'B={batch} D={d} T={length} offset={offset}'
                    expected = decode(packed, scale, {'bits': 3, 'levels': levels})
                    report(f'{label} unpack', unpack3(packed, scale, levels), expected, atol=0, rtol=0)
                    for mode, value, s, cb in (('plain', fused, None, None), ('packed', packed, scale, levels)):
                        report(f'{label} {mode}', read_one(q, k, v0, value, s, cb),
                               reference_read(q, k, v0, value, s, cb), atol=1e-5, rtol=2e-5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda-check', action='store_true')
    args = parser.parse_args()
    if args.cuda_check:
        cuda_check()
    else:
        unittest.main(argv=[__file__])
