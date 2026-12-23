"""Small CPU checks for V7 output interventions."""

import unittest

import torch

import probe


class ProbeTest(unittest.TestCase):
    def test_shared_routed_and_joint_arms_preserve_original_tensors(self):
        out = torch.tensor([[[8., 0.], [4., 8.]], [[0., -4.], [12., 2.]]], dtype=torch.bfloat16)
        sh = torch.tensor([[2., 4.], [-2., 2.], [4., -2.], [6., -4.]], dtype=torch.bfloat16)
        aux = torch.tensor(3.)
        original = tuple(value.clone() for value in (out, aux, sh))
        expected_c = torch.tensor([[[7., -2.], [5., 7.]], [[-2., -3.], [9., 4.]]], dtype=out.dtype)
        expected_p = torch.tensor([[[5., 2.], [1., 5.]], [[2., -3.], [9., -1.]]], dtype=out.dtype)
        arms = {name: (c, p) for name, c, p in probe.ARMS}
        for t in probe.LAYERS:
            for name, step, expected in ((f'C{t}', t - 1, expected_c), (f'P{t}', t, expected_p),
                                         (f'CP{t}', t - 1, expected_c), (f'CP{t}', t, expected_p)):
                with self.subTest(name=name, step=step):
                    actual, same_aux, carry = probe.intervene((out, aux, sh), step, *arms[name])
                    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
                    self.assertIs(same_aux, aux)
                    self.assertIs(carry, sh)
        packet = (out, aux, sh)
        self.assertIs(probe.intervene(packet, 0, *arms['CP4']), packet)
        self.assertIs(probe.intervene(packet, 4, *arms['base']), packet)
        for value, initial in zip(packet, original, strict=True):
            torch.testing.assert_close(value, initial, atol=0., rtol=0.)

    def test_intervention_order_is_fixed(self):
        self.assertEqual(tuple(name for name, _, _ in probe.ARMS),
                         ('base', 'C4', 'P4', 'CP4', 'C8', 'P8', 'CP8', 'C9', 'P9', 'CP9'))


if __name__ == '__main__':
    unittest.main()
