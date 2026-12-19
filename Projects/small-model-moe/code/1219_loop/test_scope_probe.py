"""Mock-only CPU checks for scope along source positions and the L6–L9 hooks."""

import unittest

import torch

from model import causal_mask
from replay import P, T
from scope_probe import ROUTE_LOOPS, run_scoped, scope_values


class MockLoop:
    def __init__(self):
        shape = (1, 1, P + T, 1)
        self.q = torch.zeros(shape)
        self.k = torch.ones(shape)
        self.raw = torch.full(shape, 7.0)
        self.slots = (torch.zeros(shape),) * 4 + (torch.full(shape, 10.0),)
        self.gates = torch.full((1, 1, P + T, 5), 0.2)
        self.fused = torch.full(shape, 2.0)
        self.local = causal_mask(P + T, "cpu", 256)
        self.fusion_transform = None
        self.attention_transform = None
        self.calls = {}
        self.outputs = {}

    def __call__(self, ids):
        fused = self.fusion_transform(6, self.raw, self.slots, self.gates, self.fused)
        torch.testing.assert_close(fused, self.fused, rtol=0, atol=0)
        values = torch.cat((self.raw, fused), dim=-1)
        for loop in ROUTE_LOOPS:
            mask = None if loop == 9 else self.local

            def native(q, k, v, tail_mask):
                self.calls[loop] = (q, k, v, tail_mask)
                weights = tail_mask.to(v.dtype)
                weights = weights / weights.sum(dim=-1, keepdim=True)
                return weights @ v

            self.outputs[loop] = self.attention_transform(loop, self.q + loop, self.k, values, mask, None, native)
        return self.outputs[9].squeeze(1)


class ScopeProbeTests(unittest.TestCase):
    def test_native_and_full_boundaries_and_partition_along_source_positions(self):
        original = torch.arange((P + T) * 2).reshape(1, 1, P + T, 2)
        dropped = original + 1000
        self.assertIs(scope_values(original, dropped, "native"), original)
        self.assertIs(scope_values(original, dropped, "all"), dropped)
        prefix = scope_values(original, dropped, "prefix")
        recent = scope_values(original, dropped, "recent")
        torch.testing.assert_close(prefix[..., :P, :], dropped[..., :P, :])
        torch.testing.assert_close(prefix[..., P:, :], original[..., P:, :])
        torch.testing.assert_close(recent[..., :P, :], original[..., :P, :])
        torch.testing.assert_close(recent[..., P:, :], dropped[..., P:, :])

    def test_reads_apply_same_source_split_at_l6_and_l9_and_keep_causal_rows(self):
        for scope in ("native", "prefix", "recent", "all"):
            with self.subTest(scope=scope):
                net = MockLoop()
                ids = torch.zeros((1, P + T), dtype=torch.long)
                prefix_reads = {loop: torch.full((1, 1, P, 2), float(loop)) for loop in ROUTE_LOOPS}
                source = None if scope == "native" else "drop_v6"
                run_scoped(net, ids, prefix_reads, scope, source)
                expected = torch.full_like(net.fused, 2.0)
                if scope in ("prefix", "all"):
                    expected[..., :P, :] = 0
                if scope in ("recent", "all"):
                    expected[..., P:, :] = 0
                for loop in ROUTE_LOOPS:
                    q, k, values, mask = net.calls[loop]
                    torch.testing.assert_close(q, (net.q + loop)[..., P:, :])
                    self.assertIs(k, net.k)
                    torch.testing.assert_close(values[..., :1], net.raw, rtol=0, atol=0)
                    torch.testing.assert_close(values[..., 1:], expected, rtol=0, atol=0)
                    visible = causal_mask(P + T, "cpu", None if loop == 9 else 256)
                    torch.testing.assert_close(mask, visible[P:])
                    self.assertFalse(mask[0, P + 1])
                    torch.testing.assert_close(net.outputs[loop][..., :P, :], prefix_reads[loop], rtol=0, atol=0)
                self.assertIsNone(net.fusion_transform)
                self.assertIsNone(net.attention_transform)


if __name__ == "__main__":
    unittest.main()
