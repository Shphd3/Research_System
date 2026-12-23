"""CPU checks of role gradient collection, W2 selection and source cleanup."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from bias_causality import SEQ
from role_transfer import ARM_READS, EvaluationBank, accumulate_roles, load_train_rows, muon_step, source_training
from test_bias_read import SmallLoop


class RoleTransferTest(unittest.TestCase):
    def test_train_rows_keep_complete_rows_and_check_permutation_length(self):
        tokens = np.arange(2 * SEQ + 3, dtype=np.uint16)
        with TemporaryDirectory() as work:
            path = Path(work) / 'train.bin'
            tokens.tofile(path)
            rows = load_train_rows(path, torch.tensor([1, 0]))
            np.testing.assert_array_equal(rows, tokens[:2 * SEQ].reshape(2, SEQ))
            del rows
            with self.assertRaisesRegex(ValueError, 'number of complete training rows'):
                load_train_rows(path, torch.arange(3))

    def test_gradient_split_accumulates_same_expert_in_both_roles(self):
        home, guest = torch.zeros(4, 1, 2), torch.zeros(4, 1, 2)
        active = torch.tensor([0, 2, 3])
        roles = torch.tensor([True, False, True, False])
        grad = torch.tensor([[[1., 2.]], [[3., 4.]], [[5., 6.]]], dtype=torch.bfloat16)
        accumulate_roles(home, guest, active, roles, grad)
        accumulate_roles(home, guest, active, ~roles, -2 * grad)
        expected_home = torch.tensor([[1., 2.], [0., 0.], [3., 4.], [-10., -12.]])
        expected_guest = torch.tensor([[-2., -4.], [0., 0.], [-6., -8.], [5., 6.]])
        torch.testing.assert_close(home[:, 0], expected_home)
        torch.testing.assert_close(guest[:, 0], expected_guest)
        torch.testing.assert_close((home + guest)[active], -grad.float())

    def test_table_mixes_w2_by_loop_and_reuses_identical_tables(self):
        h = torch.arange(4, dtype=torch.bfloat16).reshape(4, 1, 1)
        g = h + 10
        roles = torch.tensor([[True, False, True, False], [False, True, False, True]])
        counts = torch.tensor([2, 0, 1, 1])
        w1, w3 = torch.empty_like(h), torch.empty_like(h)
        bank = EvaluationBank(w1, w3, h, g, roles)
        offsets, weights = bank.for_loop(1, counts)
        torch.testing.assert_close(offsets, torch.tensor([2, 2, 3, 4], dtype=torch.int32))
        self.assertIs(weights[0], w1)
        self.assertIs(weights[1], w3)
        torch.testing.assert_close(weights[2], torch.stack((g[0], h[1], g[2], h[3])))
        same = EvaluationBank(w1, w3, h, h, roles)
        self.assertIs(same.for_loop(0, counts)[1][2], h)
        self.assertEqual(ARM_READS, {
            'raw': ('parent', 'parent'), 'zero': ('zero', 'zero'), 'shared': ('joint', 'joint'),
            'home': ('home', 'home'), 'guest': ('guest', 'guest'), 'private': ('home', 'guest'),
            'to_guest': ('home', 'joint'), 'to_home': ('joint', 'guest'),
            'boost': ('boost', 'boost'), 'twice': ('twice', 'twice'),
        })

    def test_zero_gradient_uses_old_momentum_on_isolated_parameter(self):
        class StubUpdater:
            def __init__(self, params, lr_mult, momentum, wd):
                self.param, = params
                self.bufs = [torch.zeros_like(self.param)]
                self.lr_mult, self.momentum, self.wd = lr_mult, momentum, wd

            def step(self, lr):
                self.bufs[0].mul_(self.momentum).add_(self.param.grad)
                self.param.mul_(1 - lr * self.wd).add_(self.bufs[0], alpha=-lr * self.lr_mult)

        parent = nn.Parameter(torch.full((2, 1, 1), 2.))
        momentum = torch.full_like(parent, 4.)
        hyper = dict(lr_mult=2., momentum=.5, wd=.5)
        updated = muon_step(parent, momentum, torch.zeros_like(parent), StubUpdater, hyper, .25)
        torch.testing.assert_close(updated, torch.full_like(parent, .75, dtype=torch.bfloat16))
        torch.testing.assert_close(parent, torch.full_like(parent, 2.))
        torch.testing.assert_close(momentum, torch.full_like(momentum, 4.))
        self.assertIsNone(parent.grad)

    def test_source_cleanup_restores_state_even_on_failure(self):
        model = SmallLoop().eval()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, 'probe failed'), source_training(model):
            self.assertTrue(model.training)
            output, _, _ = model.ffn(torch.ones(1, 2, 2), return_mask=True)
            output.sum().backward()
            self.assertIsNotNone(model.ffn.w2.grad)
            self.assertFalse(torch.equal(model.ffn.usage_ema, before['ffn.usage_ema']))
            raise RuntimeError('probe failed')
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
