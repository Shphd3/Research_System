import numpy as np
import torch

import ffn_allocation as allocation


def test_mixture_delta_tracks_physical_expert_and_renaming():
    scores = torch.tensor([[0., 2., -2., 1.], [1., -1., 2., 0.]], dtype=torch.float64)
    ranks = scores.argsort(descending=True)
    pairs = torch.tensor(allocation.PAIRS)
    rank_columns = torch.arange(4).expand_as(ranks)
    physical = allocation.mixture_deltas(scores, ranks, ranks, pairs)
    ranked = allocation.mixture_deltas(scores, ranks, rank_columns, pairs)
    torch.testing.assert_close(physical.gather(-1, ranks[:, None].expand_as(physical)), ranked)
    assert physical[:, 0].count_nonzero() == 0
    torch.testing.assert_close(physical.sum(-1), torch.zeros((2, 6), dtype=torch.float64))
    expected = scores.new_zeros(4)
    expected[[1, 0]] += scores[0, [1, 0]].softmax(0)
    expected[[1, 3]] -= scores[0, [1, 3]].softmax(0)
    torch.testing.assert_close(physical[0, 1], expected)
    renamed = torch.tensor([2, 0, 3, 1])
    permuted_scores = torch.zeros_like(scores).scatter(-1, renamed.expand_as(ranks), scores)
    renamed_ranks = renamed[ranks]
    other = allocation.mixture_deltas(permuted_scores, renamed_ranks, renamed_ranks, pairs)
    torch.testing.assert_close(other[..., renamed], physical)
    utility = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    renamed_utility = torch.zeros_like(utility).scatter(-1, renamed.expand_as(ranks), utility)
    torch.testing.assert_close(other @ renamed_utility[..., None], physical @ utility[..., None])


def test_joint_fit_matches_direct_solve_and_uses_action_intercepts(monkeypatch):
    monkeypatch.setattr(allocation.route, 'BATCH', 2)
    rng = torch.Generator().manual_seed(5)
    x = torch.randn(12, 3, generator=rng, dtype=torch.float64)
    x[:, 2] = 12
    logits = torch.randn(12, 4, generator=rng, dtype=torch.float64)
    ranks = logits.argsort(descending=True)
    d = allocation.mixture_deltas(logits, ranks, ranks, torch.tensor(allocation.PAIRS))
    y = torch.randn(12, 5, generator=rng, dtype=torch.float64) + torch.arange(5)
    native = torch.full((12, 1), 10., dtype=torch.float64)
    ce = torch.cat((native, native - y), dim=-1).reshape(6, 2, 6).numpy()

    def read(part):
        assert part.stop <= 6
        return x[2 * part.start:2 * part.stop].clone()

    def deltas(part):
        assert part.stop <= 6
        return d[2 * part.start:2 * part.stop]

    fit = allocation.fit_joint(read, deltas, 3, ce, slice(0, 6), 'cpu')
    assert fit['constant'].tolist() == [False, False, True]
    standard = (x[:, :2] - x[:, :2].mean(0)) / x[:, :2].std(0, correction=0)
    standard = torch.cat((standard, torch.zeros_like(x[:, :1])), dim=-1)
    block = (standard[:, None, :, None] * d[:, 1:, None, :]).flatten(2)
    identity = torch.eye(5, dtype=torch.float64).expand(len(x), -1, -1)
    design = torch.cat((block, identity), dim=-1).flatten(0, 1)
    for i, alpha in enumerate(allocation.ALPHAS):
        penalty = torch.diag(torch.tensor([len(y) * 5 * alpha] * 12 + [0.] * 5, dtype=torch.float64))
        expected = torch.linalg.solve(design.T @ design + penalty, design.T @ y.flatten())
        torch.testing.assert_close(fit['weights'][i].flatten(), expected[:12])
        torch.testing.assert_close(fit['intercept'][i], expected[12:])
        predicted = allocation.predict(read, deltas, fit, slice(0, 6))[i]
        assert predicted[:, 0].count_nonzero() == 0
        torch.testing.assert_close(predicted[:, 1:], (design @ expected).reshape_as(y))


def test_tune_and_infer_scope_forcing_without_test_targets(monkeypatch):
    monkeypatch.setattr(allocation.route, 'BATCH', 1)
    dtype = torch.float64
    bank = dict(origin=torch.zeros(1, dtype=dtype), centered_mean=torch.zeros(1, dtype=dtype),
                scale=torch.ones(1, dtype=dtype), constant=torch.zeros(1, dtype=torch.bool),
                weights=torch.zeros(3, 1, 4, dtype=dtype),
                intercept=torch.tensor([[-1, -2, 3, 0, 0], [1, 2, 0, 0, 0], [2, 1, 1, 0, 0]], dtype=dtype))
    touched = []

    def read(part):
        touched.append(part.start)
        return torch.ones(2, 1, dtype=dtype)

    def deltas(part):
        return torch.zeros(2, 6, 4, dtype=dtype)

    tune_ce = np.broadcast_to([4., 3., 2., 1., 9., 9.], (1, 2, 6)).copy()
    nll, selected = allocation.tune(read, deltas, bank, tune_ce, slice(1, 2))
    assert touched == [1] and selected == dict(anchor=1, any=0)
    np.testing.assert_array_equal(nll, [[4, 2, 3], [1, 2, 3]])
    scores, normal, forced = allocation.infer(read, deltas, bank, dict(anchor=0, any=0), slice(2, 3), 2, force=True)
    assert touched == [1, 2]
    np.testing.assert_array_equal(normal['anchor'], [[0, 0]])
    np.testing.assert_array_equal(forced['anchor'], [[1, 1]])
    np.testing.assert_array_equal(normal['any'], [[3, 3]])
    np.testing.assert_array_equal(forced['any'], normal['any'])
    np.testing.assert_array_equal(scores['any'][0, 0], [0, -1, -2, 3, 0, 0])


def test_travel_conserves_replaced_slots_and_signed_ce():
    ranks = np.array([[[2, 1, 3, 0], [0, 3, 1, 2], [1, 0, 3, 2]]], dtype=np.uint8)
    actions = np.array([[1, 5, 0]], dtype=np.uint8)
    ce = np.full((1, 3, 6), 6., dtype=np.float32)
    ce[0, 0, 1], ce[0, 1, 5] = 3., 8.
    common = np.array([[True, False, True]])
    masks = dict(all=np.ones_like(common), common=common, tail=~common)
    results = allocation.travel_statistics(ranks, actions, ce, masks)
    np.testing.assert_array_equal(results['all'][0], [[1, 1, 0, 1], [0, 1, 1, 1]])
    np.testing.assert_array_equal(results['all'][1], [[1, -3, 0, 1], [0, 1, 1, -3]])
    for i in range(2):
        np.testing.assert_array_equal(results['all'][i], results['common'][i] + results['tail'][i])


def test_document_displacement_and_paired_sums():
    ce = np.full((2, 2, 6), 10., dtype=np.float32)
    ce[..., 1] += [[-4, 1], [2, -3]]
    choices = {(scope, policy): np.zeros((2, 2), dtype=np.uint8)
               for scope in allocation.SCOPES for policy in allocation.POLICIES}
    chosen = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    choices['anchor', 'ID'] = chosen
    actions = allocation.assemble(choices, ce[:1], ce)
    displaced = actions[0, allocation.POLICIES.index('ID_displaced')]
    np.testing.assert_array_equal(displaced, chosen[::-1])
    np.testing.assert_array_equal(displaced.sum(0), chosen.sum(0))
    masks = {bucket: np.ones_like(chosen, dtype=bool) for bucket in allocation.nr.BUCKETS}
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    sums, loads = allocation.f.document_results(ce, actions, masks)
    np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
    summary = {(r['scope'], r['policy'], r['bucket']): r
               for r in allocation.summary_rows({}, 2 * sums, 2 * loads, counts, 2)}
    row = summary['anchor', 'ID', 'all']
    assert (row['n'], row['model_token_count'], row['nll_sum'], row['win_total'], row['chosen_1']) == (4, 8, 66., 14., 4)
    paired = {(r['scope'], r['policy'], r['reference'], r['bucket']): r
              for r in allocation.paired_rows(np.stack((sums, sums)), counts, draws=32)}
    assert paired['anchor', 'ID', 'ID_displaced', 'all']['point'] == -2.5
    assert paired['anchor', 'ID', 'native', 'all']['point'] == -1.75
    assert paired['any', 'ID_R', 'rank_R', 'all']['valid_draws'] == 32
