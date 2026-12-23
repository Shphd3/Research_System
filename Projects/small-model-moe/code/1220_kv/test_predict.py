import unittest

import numpy as np
import torch
from torch.nn import functional as F

from predict import attention_concentration, grouped_write_mse, head_forward, predict, storage_sums
from v6score import forward_policy
from model import build_model, model_config


class PredictTests(unittest.TestCase):
    def setUp(self):
        self.cfg = model_config('v6')
        self.cfg.update(vocab=17, seq=34, d_model=8, n_heads=4, n_kv_heads=2, head_dim=2,
                        n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        self.ids = torch.tensor([[1, 8, 3, 6, 2], [4, 2, 9, 7, 5]])

    @torch.inference_mode()
    def test_all_heads_match_write_policy_deletion_and_restore_hook(self):
        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        for arm in ('v6', 'latest'):
            net = build_model(arm, self.cfg).eval()
            net.attention_transform = passthrough
            baseline = net(self.ids)
            for tables, sides in ((('0146', '01246'), 'K'), (('01246', '0146'), 'F'),
                                  (('016', '016'), 'KF')):
                with self.subTest(arm=arm, sides=sides):
                    edits = [(side, write, head) for side in sides for write in (2, 4)
                             if str(write) not in tables['KF'.index(side)]
                             for head in range(net.hkv)]
                    expected = forward_policy(net, self.ids, tables)
                    actual = head_forward(net, self.ids, edits)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertIs(net.attention_transform, passthrough)
            torch.testing.assert_close(net(self.ids), baseline, rtol=0, atol=0)

    def test_grouped_wo_matches_sum_of_head_writes_before_squaring(self):
        delta = torch.tensor([[[[1., 2.]], [[3., 4.]], [[-1., 2.]], [[2., -3.]]]])
        weight = torch.tensor([[1., 2., 3., 4., 1., -1., 2., 3.],
                               [0., 1., 2., -1., 3., 2., 1., 1.]])
        separate = [F.linear(delta[:, head], weight[:, 2 * head:2 * head + 2])
                    for head in range(4)]
        expected = torch.stack([(separate[i] + separate[i + 1]).square().sum()
                                for i in (0, 2)]).double()
        actual = grouped_write_mse(delta, weight, kv_heads=2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertNotEqual(expected[0].item(), sum(x.square().sum().item() for x in separate[:2]))

    def test_masked_concentration_and_complete_common_groups(self):
        q = torch.zeros(1, 2, 3, 1)
        k = torch.zeros(1, 1, 3, 1)
        local = torch.tensor([[True, False, False], [True, True, False], [False, True, True]])
        torch.testing.assert_close(attention_concentration(q, k, local), torch.tensor([2.], dtype=torch.float64))
        torch.testing.assert_close(attention_concentration(q, k, None),
                                   torch.tensor([1 + 1 / 2 + 1 / 3], dtype=torch.float64))
        new = torch.ones(1, 1, 33, 1)
        new[..., -1, :] = 4
        actual = storage_sums(new, -new)
        torch.testing.assert_close(actual, torch.tensor([[-33.], [32.], [48.]], dtype=torch.float64))

    def test_prediction_preserves_native_trajectory_and_removes_capture_hooks(self):
        net = build_model('v6', self.cfg).eval()

        def passthrough(loop, q, k, values, mask, window, native):
            return native(q, k, values, mask)

        net.attention_transform = passthrough
        hook_counts = [len(norm._forward_hooks) for norm in net.n1]
        rows = np.tile(self.ids[:1].numpy(), (1, 7))[:, :33]
        with torch.inference_mode():
            baseline = net(torch.from_numpy(rows))
        records = list(predict(net, rows, batch=1, device='cpu'))
        self.assertEqual(len(records), 4 * 2 * net.hkv)
        self.assertEqual({write: readers for write, _, _, readers, *_ in records}, {1: 1, 2: 2, 4: 2, 6: 4})
        for k_record, f_record in zip(records[::4], records[2::4], strict=True):
            self.assertEqual(k_record[6], f_record[6])
        self.assertIs(net.attention_transform, passthrough)
        self.assertEqual([len(norm._forward_hooks) for norm in net.n1], hook_counts)
        with torch.inference_mode():
            torch.testing.assert_close(net(torch.from_numpy(rows)), baseline, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
