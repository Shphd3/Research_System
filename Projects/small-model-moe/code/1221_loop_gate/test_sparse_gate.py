"""CPU fixtures for sparse action selection and actual dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from model import FastGroupedSwiGLUMoE
import observe
import policy
import sparse_gate as sparse


class SparseGateTest(unittest.TestCase):
    @torch.inference_mode()
    def test_actions_and_dispatched_rows_against_offline_paths(self):
        dim, heads, experts = 5, 2, 6
        cfg = dict(d_model=dim, n_routed=experts, d_expert=4, top_k=3, d_shared=3,
                   n_loops=10, n_shared_stages=3)
        module = FastGroupedSwiGLUMoE(cfg).eval()
        rng = torch.Generator().manual_seed(169)

        def sample(*shape):
            return torch.randn(shape, generator=rng)

        for param in module.parameters():
            param.copy_(.2 * sample(*param.shape))
        module.expert_bias.copy_(torch.linspace(-.15, .1, experts))
        ffn = observe.L8Experts(module, 2)
        xf, previous, residual, update, update7 = (sample(2, 3, dim) for _ in range(5))
        q, q7, read, read7 = (sample(2, heads, 3, 4) for _ in range(4))
        raw7 = module.gates[7](previous.flatten(0, 1))
        state = dict(layer7=(q7, read7, update7, previous), gate7=raw7)
        captured = {7: q7, 8: q, 'xf7': previous, 'update7': update7, 'scores7': raw7.reshape(2, 3, experts).sigmoid()}
        scores = module.gates[8](xf.flatten(0, 1)).sigmoid().reshape(2, 3, experts)
        idx, biased = observe.ranked_candidates(scores, module.expert_bias)
        weights = scores.gather(-1, idx)
        shared, gate = observe.shared_output(ffn, xf)
        first = observe.candidate_outputs(module, xf, idx)[..., 0, :]
        observed = observe.features(SimpleNamespace(ffn=module), captured, read7, read, update, residual, xf,
                                    idx, scores, biased, weights, shared, gate, first)
        panel = dict(hidden=xf.half().numpy())
        for group, fields in observed.items():
            panel[group] = torch.stack(tuple(fields.values()), dim=-1).numpy()
            panel[f'{group}_names'] = np.asarray(tuple(fields))
        gen = np.random.default_rng(169)
        projection = gen.normal(size=(dim, policy.PROJECTION_DIM)) / np.sqrt(dim)
        with patch.object(policy, 'HIDDEN', dim):
            feature_sets = policy.feature_sets(panel, projection)
        action_ids = torch.tensor(sparse.B_ACTIONS)
        original = observe.grouped_outputs
        for family in ('HC', 'H', 'R', 'C', 'X', 'simple'):
            with self.subTest(family=family):
                fit = None
                if family == 'simple':
                    costs = policy.low_costs(panel, 'B')['simple']
                else:
                    x, names = feature_sets[family]
                    p = len(names)
                    method = family + '_ce'
                    model = dict(names=np.asarray(names), mean=gen.normal(size=p), scale=gen.uniform(.4, 2., p),
                                 coef=gen.normal(size=(p, 6)), intercept=gen.normal(size=6))
                    archive = dict(projection=projection, **{f'{method}__{key}': arr for key, arr in model.items()})
                    fit = sparse.fold_fit(archive, method, heads=heads, dim=dim, device='cpu')
                    costs = policy.predict({method: model}, feature_sets)[method]
                expected = torch.from_numpy(policy.decide('B', costs))
                mask = observe.action_masks(xf.device)[expected]
                expected_value = observe.apply_subset(ffn, xf, idx, weights, mask)
                with patch.object(observe, 'grouped_outputs', wraps=original) as dispatch:
                    actual_value, action = sparse.forward_gate(ffn, family, fit, action_ids,
                                                               xf, residual, q, read, update, state)
                torch.testing.assert_close(action, expected)
                torch.testing.assert_close(actual_value, expected_value, atol=1.e-7, rtol=1.e-6)
                expected_ids = idx[mask]
                flat = xf.flatten(0, 1)
                if family == 'HC':
                    self.assertEqual(dispatch.call_count, 2)
                    for i, call in enumerate(dispatch.call_args_list):
                        torch.testing.assert_close(call.args[1], flat)
                        torch.testing.assert_close(call.args[2], expected_ids.reshape(-1, 2)[:, i])
                else:
                    self.assertEqual(dispatch.call_count, 1)
                    torch.testing.assert_close(dispatch.call_args.args[1], flat.repeat_interleave(2, dim=0))
                    torch.testing.assert_close(dispatch.call_args.args[2], expected_ids)

    @torch.inference_mode()
    def test_two_expert_output_uses_raw_sigmoid_normalization(self):
        module = FastGroupedSwiGLUMoE(dict(d_model=1, n_routed=4, d_expert=1, top_k=3, d_shared=1,
                                           n_loops=10, n_shared_stages=1)).eval()
        raw = torch.tensor([.8, .4, .6, .2])
        module.gates[8].weight.copy_(raw.logit()[:, None])
        module.expert_bias.copy_(torch.tensor([0., .25, -.2, .25]))
        for p in module.sh_w2_list.parameters():
            p.zero_()
        module.w1.fill_(1.)
        module.w3.fill_(1.)
        module.w2.copy_(torch.arange(1., 5.).reshape(4, 1, 1))
        xf = torch.ones(1, 1, 1)
        actual, action = sparse.forward_gate(observe.L8Experts(module, 0), 'simple', None,
                                              torch.tensor(sparse.B_ACTIONS), xf, None, None, None, None, {})
        # Biased order is 0, 1, 3, 2. Expert 2 has the largest raw score after rank one.
        self.assertEqual(action.item(), 4)
        expected = F_silu_one() * (.8 * 1. + .6 * 3.) / (.8 + .6 + 1.e-9)
        torch.testing.assert_close(actual, torch.full_like(actual, expected))


def F_silu_one():
    return torch.sigmoid(torch.tensor(1.)).item()


if __name__ == '__main__':
    unittest.main()
