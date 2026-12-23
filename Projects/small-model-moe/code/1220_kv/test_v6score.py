import unittest

import numpy as np
import torch

from v6score import V6_WRITES, forward_policy, parse_policy, score


class ScoreTests(unittest.TestCase):
    def test_tail_batch_teacher_forcing_and_forward_kl(self):
        rows = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=np.uint16)
        buckets = np.array([8, 6, 3], dtype=np.uint8)
        native_calls, substitute_calls = [], []
        p = np.array([0.60, 0.30, 0.10], dtype=np.float32)
        q = np.array([0.20, 0.70, 0.10], dtype=np.float32)

        def native(ids):
            self.assertFalse(torch.is_grad_enabled())
            native_calls.append(ids.numpy().copy())
            return torch.from_numpy(np.log(p)).expand(*ids.shape, -1)

        def substitute(net, ids):
            self.assertIs(net, native)
            substitute_calls.append(ids.numpy().copy())
            return torch.from_numpy(np.log(q)).expand(*ids.shape, -1)

        result = score(native, rows, buckets, {'substitute': substitute}, batch=2, device='cpu')
        self.assertEqual(result['names'].tolist(), ['native', 'substitute'])
        self.assertEqual(result['nll'].shape, (2, 3, 2))
        for calls in (native_calls, substitute_calls):
            self.assertEqual([len(ids) for ids in calls], [2, 1])
            np.testing.assert_array_equal(np.concatenate(calls), rows[:, :-1])
        labels = rows[:, 1:]
        np.testing.assert_array_equal(result['targets'], labels)
        np.testing.assert_array_equal(result['bucket'], buckets[labels])
        np.testing.assert_allclose(result['nll'], -np.log(np.stack((p[labels], q[labels]))), rtol=1e-6)
        np.testing.assert_array_equal(result['hit'], np.stack((labels == 0, labels == 1)))
        np.testing.assert_array_equal(result['flip'], np.broadcast_to([False, True], (3, 2, 2)).transpose(2, 0, 1))
        np.testing.assert_array_equal(result['kl'][0], np.zeros_like(labels))
        forward_kl = (p * (np.log(p) - np.log(q))).sum()
        np.testing.assert_allclose(result['kl'][1], forward_kl, rtol=1e-6)
        self.assertEqual(result['seconds'].shape, (2,))

    def test_delete_policy_carries_selected_sides_and_preserves_v0(self):
        self.assertEqual(parse_policy('0124/01246', V6_WRITES), ('0124', '01246'))
        self.assertEqual(parse_policy('0124/', V6_WRITES), ('0124', '01246'))
        self.assertEqual(parse_policy('/0124', V6_WRITES), ('01246', '0124'))
        self.assertEqual(parse_policy('K7', '0123456789'), ('012345689', '0123456789'))
        self.assertEqual(parse_policy('K2', V6_WRITES), ('0146', V6_WRITES))
        self.assertEqual(parse_policy('F2', V6_WRITES), (V6_WRITES, '0146'))
        self.assertEqual(parse_policy('KF2', V6_WRITES), ('0146', '0146'))

        class Reads:
            attention_transform = None

            def __call__(self, ids):
                def native(q, k, v, mask):
                    return (k.item(), *v.flatten().tolist())

                observed = []
                for loop, source in enumerate((0, 1, 2, 2, 4)):
                    k = torch.tensor([source])
                    v = torch.tensor([99] if loop == 0 else [99, 10 + source])
                    observed.append(self.attention_transform(loop, None, k, v, None, None, native))
                return observed

        model = Reads()
        for spec, expected in (
            ('K2', [(1, 99, 12), (1, 99, 12)]),
            ('F2', [(2, 99, 11), (2, 99, 11)]),
            ('KF2', [(1, 99, 11), (1, 99, 11)]),
        ):
            with self.subTest(spec=spec):
                result = forward_policy(model, None, parse_policy(spec, V6_WRITES))
                self.assertEqual(result[0], (0, 99))
                self.assertEqual(result[2:4], expected)
                self.assertEqual(result[4], (4, 99, 14))
                self.assertIsNone(model.attention_transform)

    def test_native_only_and_nonfinite_scores(self):
        rows = np.array([[0, 1]])
        buckets = np.array([0, 1])

        def native(ids):
            return torch.zeros((*ids.shape, 2))

        result = score(native, rows, buckets, {}, batch=8, device='cpu')
        self.assertEqual(result['names'].tolist(), ['native'])

        def bad(net, ids):
            return torch.full((*ids.shape, 2), float('nan'))

        with self.assertRaisesRegex(FloatingPointError, 'bad'):
            score(native, rows, buckets, {'bad': bad}, batch=8, device='cpu')


if __name__ == '__main__':
    unittest.main()
