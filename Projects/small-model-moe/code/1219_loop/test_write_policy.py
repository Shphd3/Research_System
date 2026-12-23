import unittest

import numpy as np
import torch
from torch.nn import functional as F

from model import build_model, model_config
from write_policy import (BOUNDARY, FULL, ROUNDS, check_empty_replay, dev_families,
                          forward_policy, score_batch, select_policies,
                          test_policies as make_test_policies, write_transform)


class PolicyTests(unittest.TestCase):
    def test_enumeration(self):
        families = dev_families()
        self.assertEqual([len(family) for family in families.values()], [126, 6, 15, 36, 15, 66])
        self.assertEqual(len(set.union(*families.values())), 186)
        for k, v in families['best_boundary_any']:
            self.assertEqual(len(k) + len(v), 10)
            for table in (k, v):
                self.assertEqual(table, ''.join(sorted(set(table))))
                self.assertTrue(set(BOUNDARY).issubset(table))
        self.assertEqual(families['best_boundary_sync'], families['best_sync'] & families['best_boundary_any'])

    def test_selection_uses_all_seeds_docs_and_tokens_and_breaks_ties(self):
        families = dev_families()
        policies = sorted(set.union(*families.values()), reverse=True)
        loss = np.full((3, len(policies), 2, 3), 4, dtype=np.float32)
        tied = select_policies(policies, loss, families)
        self.assertEqual(tied, {name: min(family) for name, family in families.items()})
        candidate = max(families['best_5K5V'] & families['best_boundary_sync'])
        column = policies.index(candidate)
        loss[0, column] = 5
        self.assertEqual(select_policies(policies, loss, families), tied)
        loss[2, column, 1, -1] = -3
        selected = select_policies(policies, loss, families)
        for name, family in families.items():
            self.assertEqual(selected[name], candidate if candidate in family else tied[name])
        test = make_test_policies(selected)
        self.assertEqual(len(test), 36)
        self.assertEqual(test['full'], FULL)
        self.assertEqual(test['fixed_01246'], ('01246', '01246'))
        self.assertEqual(test['fixed_02468'], ('02468', '02468'))
        for loop in ROUNDS[1:]:
            shortened = ROUNDS.replace(loop, '')
            self.assertEqual(test[f'skip_K_{loop}'], (shortened, ROUNDS))
            self.assertEqual(test[f'skip_V_{loop}'], (ROUNDS, shortened))
            self.assertEqual(test[f'skip_KV_{loop}'], (shortened, shortened))

    def test_independent_sources_follow_current_branch_and_keep_native_bypass(self):
        transform = write_transform('02', '01')
        mask = torch.ones(2, 2, dtype=torch.bool).tril()
        q = torch.ones(1, 1, 2, 1)
        for offset in (0, 1000):
            branch = offset
            v0 = torch.full_like(q, offset + 10)
            for loop, (expected_k, expected_v) in enumerate(((0, 10), (0, 21), (22, 21), (22, 21))):
                k = torch.full_like(q, branch)
                values = v0 if loop == 0 else torch.cat((v0, k + 10), dim=-1)
                current_mask = mask if loop < 2 else None
                window = 2 if current_mask is not None else None

                def native(actual_q, actual_k, actual_v, actual_mask):
                    self.assertIs(actual_q, q)
                    self.assertIs(actual_mask, current_mask)
                    torch.testing.assert_close(actual_k, torch.full_like(k, offset + expected_k))
                    expected = torch.full_like(v0, offset + expected_v)
                    if loop:
                        expected = torch.cat((v0, expected), dim=-1)
                    torch.testing.assert_close(actual_v, expected)
                    return actual_k + actual_v[..., -1:]

                output = transform(loop, q, k, values, current_mask, window, native)
                branch = int(output[0, 0, 0, 0]) - offset + 1

    @torch.inference_mode()
    def test_full_replay_matches_same_model_and_scores_every_shifted_target(self):
        cfg = model_config('full')
        cfg.update(vocab=13, seq=4, d_model=8, n_heads=2, n_kv_heads=1, head_dim=4,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=2)
        net = build_model('full', cfg).eval()
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        ids = tokens[:, :-1]
        baseline = net(ids)
        check_empty_replay(net, ids)
        forward_policy(net, tokens[:1, :-1], ('02', '03'))
        torch.testing.assert_close(net(ids), baseline, rtol=0, atol=0)
        self.assertIsNone(net.attention_transform)
        expected = -F.log_softmax(baseline, dim=-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)
        np.testing.assert_allclose(score_batch(net, tokens, FULL), expected.numpy(), rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
