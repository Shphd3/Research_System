from copy import deepcopy
import unittest

import torch

from adapt import evaluate, forward_train, learning_rate, restore_resume, straight_through_residual
from model import build_model, model_config
from value_quant import decode, encode, make_plan, quant_forward


class AdaptTests(unittest.TestCase):
    def setUp(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=6, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(65)
            self.net = build_model('v6', cfg).eval()
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        source = torch.eye(16, dtype=torch.float64).repeat(2, 1, 1)
        source[:, :8, 8:] = 0.25 * torch.eye(8)
        source[:, 8:, :8] = source[:, :8, 8:].transpose(-1, -2)
        self.stats = {write: {'source': source} for write in (4, 6)}

    def test_forward_matches_quantized_logits_and_restores_hook(self):
        net = self.net

        def passthrough(loop, q, k, v, mask, window, native):
            return native(q, k, v, mask)

        net.attention_transform = passthrough
        torch.testing.assert_close(forward_train(net, self.ids, None), net(self.ids), rtol=0, atol=0)
        for mode in ('direct', 'matrix', 'scalar'):
            with self.subTest(mode=mode):
                plan = make_plan(self.stats, mode, 3)
                expected = quant_forward(net, self.ids, plan)
                actual = forward_train(net, self.ids, plan)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(actual.requires_grad)
                self.assertIs(net.attention_transform, passthrough)
        actual.square().mean().backward()
        self.assertGreater(net.body_wv[net.body_layer_map[5]].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(not tensor.requires_grad for item in plan.values()
                            for tensor in item.values() if isinstance(tensor, torch.Tensor)))

    def test_residual_ste_gradient_matches_unquantized_rotation(self):
        item = make_plan(self.stats, 'matrix', 3)[4]
        rng = torch.Generator().manual_seed(18)
        x, y, upstream = torch.randn(3, 1, 2, 3, 8, generator=rng)
        x.requires_grad_()
        y.requires_grad_()
        actual = straight_through_residual(x, y, item)
        expected = decode(*encode(x, y, item), item)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        x_grad, y_grad = torch.autograd.grad(actual, (x, y), upstream)
        expected_y = upstream @ item['H'].T
        expected_x = -expected_y @ item['B'].transpose(-2, -1)
        torch.testing.assert_close(x_grad, expected_x)
        torch.testing.assert_close(y_grad, expected_y)

    def test_causal_forward_and_evaluation_leave_expert_state_alone(self):
        net = self.net
        plan = make_plan(self.stats, 'matrix', 3)
        changed = self.ids.clone()
        changed[:, 3:] = torch.tensor([12, 13])
        original = forward_train(net, self.ids, plan)
        other = forward_train(net, changed, plan)
        torch.testing.assert_close(original[:, :3], other[:, :3], rtol=0, atol=0)
        net.train()
        previous = [tensor.clone() for tensor in (net.ffn.usage_ema, net.ffn.expert_bias)]
        loss, count = evaluate(net, self.ids.numpy(), 1, torch.device('cpu'), plan)
        self.assertTrue(net.training)
        self.assertEqual(count, 8)
        self.assertGreater(loss, 0)
        for actual, expected in zip((net.ffn.usage_ema, net.ffn.expert_bias), previous, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_local_learning_rate(self):
        self.assertAlmostEqual(learning_rate(1, 256), 1.5e-4 / 13)
        self.assertAlmostEqual(learning_rate(13, 256), 1.5e-4)
        self.assertLess(learning_rate(14, 256), learning_rate(13, 256))
        self.assertAlmostEqual(learning_rate(256, 256), 1.5e-5)

    def test_resume_coordinates_optimizer_and_rng(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(93)
            source = torch.nn.Linear(3, 1)
            opt = torch.optim.AdamW(source.parameters(), lr=1.5e-4)

            def update(net, optimizer):
                optimizer.zero_grad(set_to_none=True)
                inputs = torch.randn(2, 3)
                net(inputs).square().mean().backward()
                optimizer.step()
                return inputs

            update(source, opt)
            update(source, opt)
            config, initial = {'batch': 2, 'targets_per_row': 511}, {'model_sha256': 'source'}
            state = deepcopy({'config': config, 'initial': initial, 'step': 2, 'tokens_seen': 2044,
                              'model': source.state_dict(), 'optimizer': opt.state_dict(),
                              'torch_rng': torch.get_rng_state()})
            expected_inputs = update(source, opt)
            resumed = torch.nn.Linear(3, 1)
            resumed_opt = torch.optim.AdamW(resumed.parameters())
            with self.assertRaisesRegex(ValueError, 'configuration'):
                restore_resume(resumed, resumed_opt, state, {**config, 'batch': 1}, initial, 4, 'cpu')
            with self.assertRaisesRegex(ValueError, 'coordinates'):
                restore_resume(resumed, resumed_opt, {**state, 'tokens_seen': 2043}, config, initial, 4, 'cpu')
            step, tokens = restore_resume(resumed, resumed_opt, state, config, initial, 4, 'cpu')
            self.assertEqual((step + 1, tokens), (3, 2044))
            torch.testing.assert_close(update(resumed, resumed_opt), expected_inputs, rtol=0, atol=0)
            for p, expected in zip(resumed.parameters(), source.parameters(), strict=True):
                torch.testing.assert_close(p, expected, rtol=0, atol=0)
                self.assertEqual(resumed_opt.state[p]['step'].item(), 3)


if __name__ == '__main__':
    unittest.main()
