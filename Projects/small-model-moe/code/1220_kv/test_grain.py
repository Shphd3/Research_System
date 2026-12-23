import unittest

import torch

from grain import capture, compress


SOURCE = (0, 1, 2, 2, 4, 4, 6, 6, 6, 6)
WRITES = (0, 1, 2, 4, 6)


class TinyReads:
    dh = 2
    training = False

    def __init__(self):
        self.attention_transform = None
        self.calls = 0
        self.fail_on_second = None
        self.cos = torch.tensor([1., 0., 1., 0., 1., 0.]).reshape(1, 1, 6, 1).expand(-1, -1, -1, 2)
        self.sin = 1 - self.cos
        t = torch.arange(6, dtype=torch.float32)
        self.raw_keys = {write: torch.stack((t + write + 1, 2 * t - write), dim=-1)[None, None]
                         for write in WRITES}
        self.values = {write: torch.stack((3 * t - write, t + 2 * write), dim=-1)[None, None]
                       for write in WRITES}
        self.local = (t[:, None] >= t[None, :]) & (t[:, None] - t[None, :] < 3)
        self.global_mask = t[:, None] >= t[None, :]

    def position_keys(self, keys):
        rotated = torch.stack((-keys[..., 1], keys[..., 0]), dim=-1)
        return torch.where(self.sin.bool(), rotated, keys)

    def __call__(self, ids):
        self.calls += 1
        self.reads = [[] for _ in SOURCE]
        query = torch.full((1, 1, 6, 2), 0.125)
        outputs = []
        for loop, write in enumerate(SOURCE):
            key = self.position_keys(self.raw_keys[write])
            value = self.values[0] if loop == 0 else torch.cat((self.values[0], self.values[write]), dim=-1)
            mask = None if loop in (4, 7, 9) else self.local

            def native(q, k, v, m):
                self.reads[loop].append((k, v, m))
                if loop == self.fail_on_second and len(self.reads[loop]) == 2:
                    raise RuntimeError('alternate read failed')
                score = q @ k.transpose(-2, -1) / (2 ** 0.5)
                if loop == 0:
                    score = 12 * (score / 12).tanh()
                visible = self.global_mask if m is None else m
                return score.masked_fill(~visible, -torch.inf).softmax(-1) @ v

            if self.attention_transform is None:
                result = native(query, key, value, mask)
            else:
                result = self.attention_transform(loop, query, key, value, mask, None if mask is None else 3, native)
            outputs.append(result)
        return torch.cat(outputs, dim=-1)


class GrainTests(unittest.TestCase):
    def setUp(self):
        self.net = TinyReads()
        self.ids = torch.arange(6)[None]

    def test_key_pairs_are_averaged_before_rotation_at_every_write(self):
        baseline = self.net(self.ids)
        for write in WRITES:
            with self.subTest(write=write):
                result = compress(self.net, self.ids, prefix=4, write=write, side='K', n=2)
                expected = self.net.raw_keys[write].clone()
                expected[..., :2, :] = expected[..., :2, :].mean(dim=-2, keepdim=True)
                expected = self.net.position_keys(expected)
                torch.testing.assert_close(result[..., :4, :], baseline[..., :4, :], rtol=0, atol=0)
                for loop, reads in enumerate(self.net.reads):
                    self.assertEqual(len(reads), 2 if SOURCE[loop] == write else 1)
                    if len(reads) == 2:
                        torch.testing.assert_close(reads[1][0], expected, rtol=0, atol=0)
                        self.assertIs(reads[1][1], reads[0][1])
                        self.assertIs(reads[1][2], reads[0][2])

    def test_value_averaging_changes_only_the_designated_lane(self):
        baseline = self.net(self.ids)
        for write in WRITES:
            with self.subTest(write=write):
                result = compress(self.net, self.ids, prefix=4, write=write, side='V', n=2)
                torch.testing.assert_close(result[..., :4, :], baseline[..., :4, :], rtol=0, atol=0)
                for loop, reads in enumerate(self.net.reads):
                    changed = write == 0 or SOURCE[loop] == write
                    self.assertEqual(len(reads), 2 if changed else 1)
                    if changed:
                        expected = reads[0][1].clone()
                        lane = slice(0, 2) if write == 0 else slice(2, 4)
                        expected[..., :2, lane] = expected[..., :2, lane].mean(dim=-2, keepdim=True)
                        torch.testing.assert_close(reads[1][1], expected, rtol=0, atol=0)
                        self.assertIs(reads[1][0], reads[0][0])
                        self.assertIs(reads[1][2], reads[0][2])

    def test_swap_with_zero_and_nonzero_n_changes_body_v0_only_outside_f6(self):
        baseline = self.net(self.ids)
        exact = compress(self.net, self.ids, prefix=4, write=6, side='KV', n=0)
        torch.testing.assert_close(exact, baseline, rtol=0, atol=0)
        for n in (0, 2):
            result = compress(self.net, self.ids, prefix=4, write=6, side='KV', n=n, swap=True)
            torch.testing.assert_close(result[..., :4, :], baseline[..., :4, :], rtol=0, atol=0)
            self.assertFalse(torch.equal(result[..., 4:, :], baseline[..., 4:, :]))
            self.assertEqual(len(self.net.reads[0]), 1)
            for loop, reads in enumerate(self.net.reads[1:], start=1):
                self.assertEqual(len(reads), 2)
                expected = reads[0][1].clone()
                expected[..., :4, :2] = expected[..., [1, 0, 3, 2], :2]
                if n and SOURCE[loop] == 6:
                    expected[..., :2, 2:] = expected[..., :2, 2:].mean(dim=-2, keepdim=True)
                else:
                    self.assertIs(reads[1][0], reads[0][0])
                torch.testing.assert_close(reads[1][1], expected, rtol=0, atol=0)
                self.assertIs(reads[1][2], reads[0][2])

    def test_capture_runs_once_and_hooks_restore_on_success_and_failure(self):
        expected = self.net(self.ids)

        def sentinel(*args):
            self.fail('The previous hook should be restored, not invoked')

        self.net.attention_transform = sentinel
        before = self.net.calls
        actual, records = capture(self.net, self.ids)
        self.assertEqual(self.net.calls, before + 1)
        self.assertEqual(tuple(records), tuple(f'{side}{write}' for write in WRITES for side in ('K', 'V')))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for write in WRITES:
            torch.testing.assert_close(records[f'K{write}'], self.net.raw_keys[write], rtol=0, atol=0)
            torch.testing.assert_close(records[f'V{write}'], self.net.values[write], rtol=0, atol=0)
        self.assertIs(self.net.attention_transform, sentinel)
        self.net.fail_on_second = 7
        with self.assertRaisesRegex(RuntimeError, 'alternate read failed'):
            compress(self.net, self.ids, prefix=4, write=6, side='K', n=2)
        self.assertIs(self.net.attention_transform, sentinel)

    def test_rejects_invalid_prefix_count_and_swap_scope(self):
        for prefix, write, side, n, swap in ((3, 6, 'V', 2, False), (4, 6, 'K', 3, False),
                                              (4, 6, 'K', 6, False), (4, 4, 'V', 0, True)):
            with self.subTest(prefix=prefix, write=write, n=n), self.assertRaises(ValueError):
                compress(self.net, self.ids, prefix, write, side, n, swap)
        self.assertEqual(self.net.calls, 0)


if __name__ == '__main__':
    unittest.main()
