"""CPU checks for the single-card V7 recipes and LoopA interface."""

from types import SimpleNamespace
import unittest

import torch

import pair_single as pair


class FakeLoopA(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, ids, targets=None, threshold=None):
        logits = ids.float() * self.weight
        if targets is None:
            return logits, 0
        return (logits - targets).square().mean(), 0


class PairTests(unittest.TestCase):
    def test_d384_recipe_differs_only_by_stride(self):
        parent = dict(name=pair.single.PARENT, d_model=640, steps=6000, global_batch=128,
                      micro_batch=8, seq=1024, seed=42, lr=6e-4, kv_refresh_loops=[1, 2, 4, 6])
        source = SimpleNamespace(get_d3_v6_configs=lambda: {pair.single.PARENT: parent})
        options = dict(kv_rank=0, ngram=0, aux_ntp=0.0, hash_rows=65536,
                       hash_dim=64, kv_refresh_loops=[1, 2, 4, 7])
        arch = SimpleNamespace(config=lambda arm: dict(options, stride={'base': 1, 'unet2': 2}[arm]))
        expected = dict(pair.single.model_config(source), residual=384, **options)
        for arm, stride in (('base', 1), ('unet2', 2)):
            with self.subTest(arm=arm):
                self.assertEqual(pair.model_config(source, arch, arm), dict(expected, stride=stride))
        self.assertEqual(pair.EVAL_BATCH, 16)
        self.assertEqual(expected['global_batch'] // expected['micro_batch'], 16)

    def test_adapter_preserves_forward_gradients_and_state_keys(self):
        cfg = {'stride': 2}
        original = FakeLoopA(cfg)
        adapted = pair.build_model(SimpleNamespace(LoopA=FakeLoopA), cfg)
        adapted.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(tuple(adapted.state_dict()), tuple(original.state_dict()))
        ids = torch.tensor([[1, 2, 3]])
        nll, stats = adapted(ids, ids)
        expected, _ = original(ids, ids)
        torch.testing.assert_close(nll, expected)
        self.assertEqual(stats, {'ntp': float(expected.detach())})
        nll.backward()
        expected.backward()
        torch.testing.assert_close(adapted.weight.grad, original.weight.grad)
        logits, auxiliary = adapted(ids, targets=None, eval_window=None)
        torch.testing.assert_close(logits, original(ids)[0])
        self.assertEqual(auxiliary, 0)


if __name__ == '__main__':
    unittest.main()
