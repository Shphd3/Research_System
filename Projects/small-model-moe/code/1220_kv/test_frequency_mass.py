import math
import unittest

import torch

from frequency_mass import split_nll


class FrequencyMassTests(unittest.TestCase):
    def test_uneven_buckets_include_id_zero_and_singletons(self):
        logits = torch.tensor([[[1.0, -2.0, 3.0, 0.5, -0.5], [0.1, 0.3, -1.0, 2.0, 0.2]]],
                              dtype=torch.float32, requires_grad=True)
        target = torch.tensor([[0, 3]])
        bucket = torch.tensor([2, 4, 2, 1, 2], dtype=torch.uint8)
        saved = logits.detach().clone()
        nll, group, within = split_nll(logits, target, bucket)
        expected = -logits.log_softmax(dim=-1, dtype=torch.float32).gather(-1, target[..., None]).squeeze(-1)
        torch.testing.assert_close(nll, expected, atol=0, rtol=0)
        prob = saved.double().softmax(-1)
        mass = torch.stack((prob[0, 0, [0, 2, 4]].sum(), prob[0, 1, 3])).reshape(1, 2)
        selected = prob.gather(-1, target[..., None]).squeeze(-1)
        torch.testing.assert_close(group, -mass.log())
        torch.testing.assert_close(within, -(selected / mass).log())
        torch.testing.assert_close(group + within, -selected.log())
        self.assertEqual(within[0, 1].item(), 0)
        self.assertTrue(all(not item.requires_grad for item in (nll, group, within)))
        torch.testing.assert_close(logits, saved, atol=0, rtol=0)

    def test_extreme_offsets_and_tiny_bucket_mass_stay_in_log_space(self):
        logits = torch.tensor([[[1e30, 1e30, 0., 1.], [1e30, 1e30, 1e30, 1e30]]], dtype=torch.float32)
        target = torch.tensor([[2, 0]])
        bucket = torch.tensor([4, 4, 0, 0])
        nll, group, within = split_nll(logits, target, bucket)
        torch.testing.assert_close(nll, -logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1),
                                   atol=0, rtol=0)
        self.assertEqual(group[0, 0].item(), logits[0, 0, 0].double().item())
        self.assertAlmostEqual(within[0, 0].item(), math.log1p(math.e), places=14)
        self.assertAlmostEqual(group[0, 1].item(), math.log(2), places=14)
        self.assertAlmostEqual(within[0, 1].item(), math.log(2), places=14)
        self.assertTrue(torch.isfinite(group).all() and torch.isfinite(within).all())

    def test_noncontiguous_inputs_preserve_order_across_chunks_and_tail(self):
        rng = torch.Generator().manual_seed(41)
        logits = torch.randn((257, 2, 11), generator=rng).transpose(0, 1)
        target = torch.randint(11, (257, 2), generator=rng).transpose(0, 1)
        bucket = torch.tensor([0, 3, 4, 0, 0, 2, 4, 1, 3, 0, 2])
        nll, group, within = split_nll(logits, target, bucket)
        torch.testing.assert_close(nll, -logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1),
                                   atol=0, rtol=0)
        logp = logits.double().log_softmax(-1)
        target_logp = logp.gather(-1, target[..., None]).squeeze(-1)
        same = bucket == bucket[target][..., None]
        bucket_logp = logp.masked_fill(~same, -torch.inf).logsumexp(-1)
        torch.testing.assert_close(group, -bucket_logp)
        torch.testing.assert_close(within, bucket_logp - target_logp)
        torch.testing.assert_close(group + within, -target_logp)

    def test_rejects_invalid_inputs(self):
        logits = torch.zeros((1, 2, 3))
        target = torch.tensor([[0, 2]])
        bucket = torch.tensor([0, 2, 4])
        for x, y, groups, message in (
            (logits.double(), target, bucket, 'logits'),
            (logits, target.int(), bucket, 'target'),
            (logits, target[:, :1], bucket, 'target'),
            (logits, torch.tensor([[-1, 2]]), bucket, 'vocabulary'),
            (logits, torch.tensor([[0, 3]]), bucket, 'vocabulary'),
            (logits, target, bucket[:2], 'integer table'),
            (logits, target, bucket.float(), 'integer table'),
            (logits, target, torch.tensor([0, 2, 5]), '0..4'),
            (logits + torch.nan, target, bucket, 'finite'),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                split_nll(x, y, groups)


if __name__ == '__main__':
    unittest.main()
