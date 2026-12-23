"""Small CPU checks for E170, runnable with python test_route.py."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from route import ResidualRouter, attach, remaining
from train_qwen3_vs_loop import FastGroupedSwiGLUMoE


def model():
    net = nn.Module()
    net.stride = 1
    net.aux_ntp = 0.
    net.n_loops = 3
    net.ffn = FastGroupedSwiGLUMoE(4, n_routed=4, d_expert=3, top_k=3, max_loops=3,
                                  n_shared=1, d_shared=3, shared_gate=True, aux_free=True,
                                  route_act='sigmoid', n_shared_stages=2)
    return net


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


class RouteTest(unittest.TestCase):
    def test_remaining_is_float32_and_independent_in_each_block(self):
        u = torch.tensor([[2., 1., 0., 0., 2., 1., 0., 0.],
                          [2., 0., 0., 0., 0., 0., 0., 0.]], dtype=torch.float16)
        v = torch.tensor([[1., 0., 0., 0., -1., 0., 0., 0.],
                          [0., 1., 0., 0., 0., 0., 0., 0.]], dtype=torch.float16)
        value = remaining(u, v)
        expected = u.float()
        expected[0, 0] -= 2. / (torch.tensor(1.) + 1.e-6)
        exact(value, expected)
        exact(remaining(u, torch.zeros_like(v)), u.float())
        exact(remaining(torch.zeros_like(u), v), torch.zeros_like(u, dtype=torch.float32))

    def test_initial_equivalence_and_checkpoint_keys(self):
        torch.manual_seed(170)
        reference = model().train()
        original = reference.state_dict()
        x = torch.arange(24, dtype=torch.float32).view(2, 3, 4) / 12. - .5
        for mode in ('native', 'common', 'previous', 'current'):
            with self.subTest(mode=mode):
                native = model().train()
                net = model().train()
                native.load_state_dict(original, strict=True)
                net.load_state_dict(original, strict=True)
                inherited = dict(net.named_parameters())
                adam = torch.optim.AdamW(net.parameters())
                router = attach(net, mode, width=4)
                extra_keys = set(net.state_dict()) - set(original)
                if mode == 'native':
                    self.assertIsNone(router)
                    self.assertEqual(extra_keys, set())
                    self.assertFalse(hasattr(net.ffn, 'extra_gates'))
                else:
                    self.assertEqual(extra_keys, {f'ffn.extra_gates.{name}' for name in router.state_dict()})
                    self.assertTrue(all(net.get_parameter(key) is p for key, p in inherited.items()))
                    adam.add_param_group(dict(params=router.parameters()))
                    all_ids = [id(p) for group in adam.param_groups for p in group['params']]
                    self.assertEqual(len(all_ids), len(set(all_ids)))
                    self.assertEqual(set(all_ids), {id(p) for p in net.parameters()})
                    restored = model()
                    attach(restored, mode, width=4)
                    restored.load_state_dict(net.state_dict(), strict=True)
                carry = None
                for step in range(net.n_loops):
                    previous = x + step
                    expected = native.ffn(previous, step, None, True, 1)
                    if router is None:
                        actual = net.ffn(previous, step, None, True, 1)
                    else:
                        *actual, carry = net.ffn(previous, step, None, True, 1,
                                                 carry=carry, return_carry=True)
                        self.assertEqual(carry.shape, (6, 4))
                        flat = previous.reshape(-1, 4)
                        if mode == 'common':
                            ffn = net.ffn
                            shared = ffn.sh_w2_list[1](F.silu(ffn.sh_w1_list[1](flat)) * ffn.sh_w3_list[1](flat))
                            exact(carry, shared * ffn.sh_gate[step](flat).sigmoid())
                        else:
                            exact(carry, flat)
                    for found, want in zip(actual, expected, strict=True):
                        exact(found, want)
                exact(net.ffn.expert_bias, native.ffn.expert_bias)
                exact(net.ffn.usage_ema, native.ffn.usage_ema)

    def test_history_changes_topk_without_batch_state(self):
        net = model().eval()
        router = attach(net, 'previous', width=4)
        with torch.no_grad():
            router.need.weight.copy_(torch.eye(4))
            router.given.weight.copy_(torch.eye(4))
            router.write[0].weight[3, 0] = 2.
            net.ffn.gates[1].weight.zero_()
            net.ffn.gates[1].weight[:, 0] = torch.tensor([.3, .2, .1, 0.])
        x = torch.tensor([[[1., 0., 0., 0.]]])

        def run(previous):
            zero, _, carry = net.ffn(previous, return_carry=True)
            exact(zero, net.ffn(previous)[0])
            _, _, mask, _ = net.ffn(x, step_idx=1, carry=carry, return_carry=True, return_mask=True)
            return mask

        exact(run(x), torch.tensor([[1., 1., 1., 0.]]))
        exact(run(-x), torch.tensor([[1., 1., 0., 1.]]))
        exact(run(x), torch.tensor([[1., 1., 1., 0.]]))
        current = ResidualRouter(4, 4, 3, 'current', width=4)
        current.load_state_dict(router.state_dict(), strict=True)
        exact(current(x.view(1, 4), x.view(1, 4), 1), current(x.view(1, 4), -x.view(1, 4), 1))

    def test_router_detaches_inputs_and_preserves_main_gradients(self):
        torch.manual_seed(171)
        net = model().eval()
        router = attach(net, 'common', width=8)
        with torch.no_grad():
            router.write[0].weight.normal_(std=.2)
        x = torch.randn(2, 3, 4, requires_grad=True)
        carry = torch.randn(6, 4, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = router(x.flatten(0, 1), carry, 1)
        self.assertEqual(logits.shape, (6, 4))
        self.assertEqual(logits.dtype, torch.float32)
        logits.square().sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(carry.grad)
        for layer in (router.need, router.given, router.write[0]):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)
        net.zero_grad(set_to_none=True)

        old_input = torch.randn_like(x, requires_grad=True)
        old_output, _, shared_carry = net.ffn(old_input, return_carry=True)
        out, _, _ = net.ffn(x, step_idx=1, return_carry=True, carry=shared_carry)
        out.square().sum().backward()
        self.assertIsNone(old_input.grad)
        for parameter in (x, net.ffn.gates[1].weight, net.ffn.w1, net.ffn.w2, net.ffn.w3,
                          net.ffn.sh_w2_list[0].weight, net.ffn.sh_gate[1].weight, router.write[0].weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        self.assertIsNone(net.ffn.sh_gate[0].weight.grad)
        old_output.square().sum().backward()
        self.assertGreater(old_input.grad.abs().sum().item(), 0.)
        self.assertGreater(net.ffn.sh_gate[0].weight.grad.abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
