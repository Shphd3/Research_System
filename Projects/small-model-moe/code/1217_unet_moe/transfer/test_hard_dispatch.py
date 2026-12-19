import unittest

import torch
import torch.nn.functional as F

from compact import Compact
from hard_dispatch import predict, prepare
from ss_model import Head


class HardDispatchTest(unittest.TestCase):
    def assert_prediction(self, prepared, model, prefix, names):
        reference = model(prefix, names)
        if isinstance(model, Compact):
            selected = reference['weights'].reshape(-1, 2, 4).argmax(-1)
            selected = selected + selected.new_tensor([0, 4])
            expected_logits = reference['hard_logits']
            self.assertGreater(
                (expected_logits - reference['hard_coarse']).abs().max().item(), 0.0
            )
        else:
            selected = reference['scores'].topk(2, dim=-1).indices
            expected_logits = reference['logits']

        actual = predict(prepared, prefix, names)
        self.assertEqual(actual['selected'].shape, (len(names), 2))
        torch.testing.assert_close(actual['selected'], selected, rtol=0, atol=0)
        expected_rows = F.one_hot(selected, num_classes=8).sum((0, 1))
        torch.testing.assert_close(actual['expert_rows'], expected_rows, rtol=0, atol=0)
        self.assertEqual(actual['expert_rows'].sum().item(), 2 * len(names))
        tolerance = 1e-10 if prefix.dtype == torch.float64 else 3e-6
        torch.testing.assert_close(
            actual['logits'], expected_logits, rtol=tolerance, atol=tolerance
        )
        self.assertFalse(actual['logits'].requires_grad)
        return actual

    @torch.no_grad()
    def exercise(self, device, dtype):
        torch.manual_seed(53)
        for arm in ('flat0', 'flat', 'cap_cuv_5'):
            for load in ('random', 'tie', 'skew'):
                with self.subTest(arm=arm, load=load, device=device, dtype=dtype):
                    model = Compact(arm) if arm == 'cap_cuv_5' else Head(arm)
                    model = model.to(device=device, dtype=dtype).eval()
                    if isinstance(model, Compact):
                        model.private.normal_(std=0.25)
                    if load != 'random':
                        model.bank.router.weight.zero_()
                        if not isinstance(model, Compact):
                            model.bank.refine.weight.zero_()
                    if load == 'skew':
                        word = model.words.weight[0].clone()
                        model.words.weight.copy_(word.expand_as(model.words.weight))
                        model.read.weight.zero_()
                        model.bank.router.weight[2].copy_(word)
                        model.bank.router.weight[5].copy_(word * 2)

                    initial = {key: value.clone() for key, value in model.state_dict().items()}
                    prefixes = torch.randn(33, 96, device=device, dtype=dtype)
                    names = torch.arange(33, device=device) % 9
                    with torch.enable_grad():
                        prepared = prepare(model)
                        single = predict(prepared, prefixes[:1], names[:1])
                    self.assertFalse(single['logits'].requires_grad)
                    self.assert_prediction(prepared, model, prefixes[:1], names[:1])
                    full = self.assert_prediction(prepared, model, prefixes, names)
                    self.assert_prediction(prepared, model, prefixes[1:9], names[1:9])
                    repeated = self.assert_prediction(prepared, model, prefixes, names)
                    torch.testing.assert_close(repeated, full, rtol=0, atol=0)

                    if load != 'random':
                        self.assertEqual(full['expert_rows'].count_nonzero().item(), 2)
                        if load == 'skew':
                            route = [2, 5] if isinstance(model, Compact) else [5, 2]
                            expected = names.new_tensor(route).expand(len(names), 2)
                            torch.testing.assert_close(full['selected'], expected)
                        elif isinstance(model, Compact):
                            expected = names.new_tensor([0, 4]).expand(len(names), 2)
                            torch.testing.assert_close(full['selected'], expected)

                    empty = predict(prepared, prefixes[:0], names[:0])
                    self.assertEqual(empty['logits'].shape, (0, 16))
                    self.assertEqual(empty['selected'].shape, (0, 2))
                    torch.testing.assert_close(empty['expert_rows'], names.new_zeros(8))
                    torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
                    self.assertFalse(model.training)

    def test_cpu_float32(self):
        self.exercise('cpu', torch.float32)

    def test_cpu_float64(self):
        self.exercise('cpu', torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_float32(self):
        self.exercise('cuda', torch.float32)


if __name__ == '__main__':
    unittest.main()
