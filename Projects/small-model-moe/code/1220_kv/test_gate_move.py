import unittest

import torch

from gate_move import capture


class TinyFusion:
    training = False
    hkv = 1
    dh = 1

    def __init__(self, moved=True):
        old = [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]]
        middle = ([[0.4375, 0.125, 0.1875, 0.25], [0.0625, 0.3125, 0.125, 0.5]] if moved
                  else [[0.375, 0.1875, 0.1875, 0.25], [0.125, 0.25, 0.125, 0.5]])
        final = [[0.125, 0.125, 0.125, 0.125, 0.5]] * 2
        self.gates = {write: torch.tensor(gate, dtype=torch.float32)[None, None]
                      for write, gate in ((2, old), (4, middle), (6, final))}
        self.raw = tuple(torch.full((1, 1, 2, 1), value, dtype=torch.float32)
                         for value in (0., 2., 4., 8., 16.))
        self.counts = {2: 3, 4: 4, 6: 5}
        self.fusion_transform = None
        self.calls = 0
        self.fail = False

    def __call__(self, ids):
        if not torch.is_inference_mode_enabled():
            raise AssertionError('Expected inference mode')
        self.calls += 1
        for write, count in self.counts.items():
            if self.fail and write == 6:
                raise RuntimeError('forward interrupted')
            gates = self.gates[write]
            raw = self.raw[:count]
            fused = (sum(gates[..., i:i + 1] * value for i, value in enumerate(raw))
                     if gates is not None and gates.shape[-1] == count else raw[-1])
            result = self.fusion_transform(write, raw[0], raw, gates, fused)
            if result is not fused:
                raise AssertionError('Capture changed the native fused value')


class GateMoveTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[11, 13]])

    def test_both_transitions_match_hand_calculation(self):
        net = TinyFusion()
        result = capture(net, self.ids)
        self.assertEqual(net.calls, 1)
        for write, gates in net.gates.items():
            self.assertIs(result[f'g{write}'], gates)
        expected = {
            'c4': [0.25, 0.5], 'm4': [0.0625, 0.0625],
            'i4': [1.625 ** 2, 3. ** 2], 'r4': [0.125 ** 2, 0.125 ** 2],
            'c6': [0.5, 0.5], 'm6': [0.09375, 0.15625],
            'i6': [6.5 ** 2, 5.4375 ** 2], 'r6': [0.25 ** 2, 0.8125 ** 2],
        }
        self.assertEqual(set(result), {'g2', 'g4', 'g6', *expected})
        for key, values in expected.items():
            with self.subTest(key=key):
                torch.testing.assert_close(result[key], torch.tensor([[values]], dtype=torch.float64),
                                           atol=0, rtol=0)
        self.assertIsNone(net.fusion_transform)

    def test_same_mean_gates_can_have_different_tokenwise_movement(self):
        native_share = capture(TinyFusion(moved=False), self.ids)
        moved = capture(TinyFusion(moved=True), self.ids)
        for write in (2, 4, 6):
            key = f'g{write}'
            torch.testing.assert_close(native_share[key].mean(dim=2), moved[key].mean(dim=2),
                                       atol=0, rtol=0)
        self.assertEqual(native_share['m4'].count_nonzero().item(), 0)
        self.assertEqual(moved['m4'].count_nonzero().item(), 2)

    def test_restores_original_callback_after_success_and_failure(self):
        net = TinyFusion()

        def original(*args):
            self.fail('Original fusion callback should not run during native capture')

        net.fusion_transform = original
        capture(net, self.ids)
        self.assertIs(net.fusion_transform, original)
        net.fail = True
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            capture(net, self.ids)
        self.assertIs(net.fusion_transform, original)

    def test_rejects_training_bad_input_missing_gates_and_invalid_shapes(self):
        net = TinyFusion()
        net.training = True
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            capture(net, self.ids)
        net.training = False
        for ids in (self.ids.float(), self.ids.flatten(), self.ids[:, :0]):
            with self.subTest(shape=ids.shape, dtype=ids.dtype), self.assertRaisesRegex(ValueError, 'ids'):
                capture(net, ids)
        self.assertEqual(net.calls, 0)

        net = TinyFusion()
        net.gates[4] = None
        with self.assertRaisesRegex(ValueError, 'L4 has no fusion gates'):
            capture(net, self.ids)
        self.assertIsNone(net.fusion_transform)

        net = TinyFusion()
        net.gates[4] = net.gates[4][..., :3]
        with self.assertRaisesRegex(ValueError, 'L4 gates must have shape'):
            capture(net, self.ids)
        self.assertIsNone(net.fusion_transform)

        net = TinyFusion()
        net.raw = tuple(value.expand(1, 1, 2, 2) for value in net.raw)
        with self.assertRaisesRegex(ValueError, 'L2 expected'):
            capture(net, self.ids)
        self.assertIsNone(net.fusion_transform)

        net = TinyFusion()
        del net.counts[6]
        with self.assertRaisesRegex(ValueError, 'Missing fusion writes.*6'):
            capture(net, self.ids)
        self.assertIsNone(net.fusion_transform)


if __name__ == '__main__':
    unittest.main()
