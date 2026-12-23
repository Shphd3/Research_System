import unittest

import torch

from aligned_reuse import replay
from v6score import forward_policy, parse_policy
from v6cache import materialized


class FakeNet:
    training = False
    dh = 2

    def __init__(self):
        self.attention_transform = None
        self.fail_at = None

    def __call__(self, ids):
        self.writes, self.reads = {}, []
        pattern = torch.arange(ids.numel() * self.dh, dtype=torch.float32).reshape(*ids.shape, self.dh)
        pattern = pattern.unsqueeze(1) * 0.01337
        v0 = pattern + 0.27183
        local = torch.ones((ids.shape[1], ids.shape[1]), dtype=torch.bool).tril().triu(-1)
        self.masks = [None if loop in (4, 7, 9) else local for loop in range(10)]
        feedback = 0.0
        outputs = []
        for loop, mask in enumerate(self.masks):
            if loop in (0, 1, 2, 4, 6):
                k = pattern + loop + 0.13579 + feedback
                f = v0 if loop == 0 else pattern * (loop + 1) - loop - 0.24357 + feedback
                self.writes[loop] = k, f
            values = v0 if loop == 0 else torch.cat((v0, f), dim=-1)

            def native(q, used_key, used_values, used_mask):
                if loop == self.fail_at:
                    raise RuntimeError('read failed')
                self.reads.append((used_key, used_values, used_mask))
                return used_key + used_values[..., :self.dh] + used_values[..., -self.dh:]

            if self.attention_transform is None:
                out = native(None, k, values, mask)
            else:
                out = self.attention_transform(loop, None, k, values, mask,
                                               None if mask is None else 2, native)
            feedback = out.sum() * 0.0003
            outputs.append(out)
        return torch.stack(outputs)


class AlignedReuseTests(unittest.TestCase):
    def setUp(self):
        self.net = FakeNet()
        self.ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    def test_half_replays_each_selected_write_and_its_readers(self):
        native_sources = (0, 1, 2, 2, 4, 4, 6, 6, 6, 6)
        for slot in ('K4', 'F4', 'K6', 'F6'):
            with self.subTest(slot=slot):
                replay(self.net, self.ids, slot)
                self.assertEqual(len(self.net.reads), 10)
                self.assertEqual(tuple(self.net.writes), (0, 1, 2, 4, 6))
                skipped = int(slot[1])
                previous = {4: 2, 6: 4}[skipped]
                v0 = self.net.writes[0][1].half().float()
                for loop, (key, values, mask) in enumerate(self.net.reads):
                    source = native_sources[loop]
                    key_source = previous if source == skipped and slot[0] == 'K' else source
                    fused_source = previous if source == skipped and slot[0] == 'F' else source
                    expected_key = self.net.writes[key_source][0].half().float()
                    expected_fused = self.net.writes[fused_source][1].half().float()
                    expected_values = v0 if loop == 0 else torch.cat((v0, expected_fused), dim=-1)
                    torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
                    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
                    self.assertIs(mask, self.net.masks[loop])
                self.assertFalse(torch.equal(v0, self.net.writes[0][1]))
                self.assertIsNone(self.net.attention_transform)

    def test_none_matches_materialized_and_fp32_matches_write_policy(self):
        for dtype in (torch.float16, torch.float32):
            expected = materialized(self.net, self.ids, None, dtype)
            actual = replay(self.net, self.ids, None, dtype)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for slot in ('K4', 'F4', 'K6', 'F6'):
            with self.subTest(slot=slot):
                expected = forward_policy(self.net, self.ids, parse_policy(slot, '01246'))
                actual = replay(self.net, self.ids, slot, torch.float32)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_restore_after_success_and_exception_and_reject_invalid_parameters(self):
        def passthrough(loop, q, key, values, mask, window, native):
            return native(q, key, values, mask)

        self.net.attention_transform = passthrough
        replay(self.net, self.ids, 'F4')
        self.assertIs(self.net.attention_transform, passthrough)
        self.net.fail_at = 7
        with self.assertRaisesRegex(RuntimeError, 'read failed'):
            replay(self.net, self.ids, 'K6')
        self.assertIs(self.net.attention_transform, passthrough)
        with self.assertRaisesRegex(ValueError, 'slot'):
            replay(self.net, self.ids, 'K2')
        with self.assertRaisesRegex(ValueError, 'dtype'):
            replay(self.net, self.ids, None, torch.bfloat16)
        self.net.training = True
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            replay(self.net, self.ids, None)
        self.assertIs(self.net.attention_transform, passthrough)


if __name__ == '__main__':
    unittest.main()
