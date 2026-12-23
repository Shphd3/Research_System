"""CPU checks for single- and dual-value FlexAttention calls."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, sentinel

import torch

from h100_compat import install


class H100CompatTests(unittest.TestCase):
    def test_width_specific_options_and_gradients(self):
        backward_options = dict(bwd_BLOCK_M1=32, bwd_BLOCK_N1=32, bwd_BLOCK_M2=32,
                                bwd_BLOCK_N2=32, bwd_num_stages=2)
        for width, score_options, extra in (
            (128, {'score_mod': sentinel.softcap}, {}),
            (256, {}, {'kernel_options': backward_options}),
        ):
            with self.subTest(value_width=width):
                compiled = Mock(side_effect=lambda *args, **kwargs: args)
                source = SimpleNamespace(_flex_attn_compiled=compiled)
                install(source)
                q = torch.randn(1, 8, 2, 128, dtype=torch.float32, requires_grad=True)
                k = torch.randn(1, 4, 2, 128, dtype=torch.float32, requires_grad=True)
                v = torch.randn(1, 4, 2, width, dtype=torch.bfloat16, requires_grad=True)
                options = dict(block_mask=sentinel.block_mask, enable_gqa=True, **score_options)

                q_cast, k_cast, value = source._flex_attn_compiled(q, k, v, **options)

                compiled.assert_called_once()
                self.assertEqual(compiled.call_args.kwargs, dict(options, **extra))
                self.assertIs(value, v)
                torch.testing.assert_close(q_cast, q.detach().to(v.dtype), atol=0, rtol=0)
                torch.testing.assert_close(k_cast, k.detach().to(v.dtype), atol=0, rtol=0)
                (q_cast.float().sum() + k_cast.float().sum() + value.float().sum()).backward()
                for tensor in (q, k, v):
                    torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))


if __name__ == '__main__':
    unittest.main()
