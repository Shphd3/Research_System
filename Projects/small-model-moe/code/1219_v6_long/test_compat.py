"""CPU check for the FlexAttention dtype adapter."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, sentinel

import torch

from compat import install


class CompatTests(unittest.TestCase):
    def test_casts_q_and_k_and_preserves_value_options_and_gradients(self):
        compiled = Mock(side_effect=lambda *args, **kwargs: args)
        source = SimpleNamespace(_flex_attn_compiled=compiled)
        install(source)
        q = torch.randn(1, 8, 2, 128, dtype=torch.float32, requires_grad=True)
        k = torch.randn(1, 4, 2, 128, dtype=torch.float32, requires_grad=True)
        v = torch.randn(1, 4, 2, 256, dtype=torch.bfloat16, requires_grad=True)
        options = dict(score_mod=sentinel.softcap, block_mask=sentinel.block_mask, enable_gqa=True)

        q_cast, k_cast, value = source._flex_attn_compiled(q, k, v, **options)

        compiled.assert_called_once()
        self.assertEqual(compiled.call_args.kwargs, options)
        self.assertIs(compiled.call_args.args[2], v)
        self.assertIs(value, v)
        torch.testing.assert_close(q_cast, q.detach().to(torch.bfloat16), atol=0, rtol=0)
        torch.testing.assert_close(k_cast, k.detach().to(torch.bfloat16), atol=0, rtol=0)
        (q_cast.float().sum() + k_cast.float().sum() + value.float().sum()).backward()
        for tensor in (q, k, v):
            torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))


if __name__ == '__main__':
    unittest.main()
