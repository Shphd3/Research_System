import numpy as np
import pytest
import torch

import ffn_mass as m


def test_quartiles_are_independent_within_native_orders_and_ties_go_right():
    ranks = np.tile([0, 1, 2, 3], (3, 4, 1))
    ranks[2] = [1, 0, 2, 3]
    ordered = np.array([[[7, 4, 3, 0], [8, 4, 2, 0], [9, 4, 1, 0], [10, 4, 0, 0]],
                        [[7, 4, 3, 0], [8, 4, 2, 0], [9, 4, 1, 0], [10, 4, 0, 0]],
                        [[9, 4, 2, 0]] * 4])
    scores = np.empty_like(ordered)
    np.put_along_axis(scores, ranks, ordered, axis=-1)
    expected = np.array([[0, 5, 10, 15], [0, 5, 10, 15], [6 * 16 + 15] * 4])
    np.testing.assert_array_equal(m.strata(scores, ranks), expected)
    ordered[0, :, 2] = [0, 1, 2, 3]
    ordered[1, :, 2] = [0, 1, 2, 3]
    np.put_along_axis(scores, ranks, ordered, axis=-1)
    np.testing.assert_array_equal(m.strata(scores, ranks)[:2], [[3, 6, 9, 12]] * 2)


def test_matched_permutations_keep_rank_bins_singletons_and_policy_margins():
    bins = np.array([[0, 3, 16, 0], [3, 16, 32, 0]], dtype=np.uint16)
    actions = np.array([[[0, 1, 2, 1], [2, 0, 2, 2]], [[2, 0, 1, 0], [1, 2, 0, 1]]], dtype=np.uint8)
    weights, audit = m.matched_counts(bins, actions)
    reference = np.zeros_like(weights)
    donors = list(m.donor_draws(bins, np.random.default_rng(m.f.SEED), m.PERMUTATIONS))
    assert len({tuple(donor) for donor in donors}) > 1
    for donor in donors:
        np.testing.assert_array_equal(np.sort(donor), np.arange(bins.size))
        np.testing.assert_array_equal(bins.ravel()[donor], bins.ravel())
        assert donor[6] == 6
        choices = actions.reshape(len(actions), -1)[:, donor].reshape(actions.shape)
        reference += np.eye(len(m.PAIRS), dtype=np.int64)[choices]
    np.testing.assert_array_equal(weights, reference)
    for key in np.unique(bins):
        keep = bins == key
        original = np.eye(len(m.PAIRS), dtype=np.int64)[actions[:, keep]].sum(axis=1)
        np.testing.assert_array_equal(weights[:, keep].sum(axis=1), original * m.PERMUTATIONS)
    assert (audit['possible_bins'], audit['empty_bins'], audit['singleton_bins'], audit['positions']) == (384, 380, 1, 8)
    np.testing.assert_allclose(audit['mean_same_position'], np.mean(np.stack(donors) == np.arange(bins.size)))
    np.testing.assert_allclose(audit['mean_same_document'], np.mean(np.stack(donors) // 4 == np.arange(bins.size) // 4))
    np.testing.assert_allclose(audit['mean_same_action'], (weights * np.eye(3)[actions]).sum((1, 2, 3)) / (32 * 8))


def test_decomposition_and_measured_placebo_outcomes():
    common = torch.tensor([True, True, False, False])
    common_ids, tail_ids = torch.tensor([0, 1]), torch.tensor([2, 3])
    y = torch.tensor([[0, 3]])
    logits = (torch.tensor([[[2., 2., 1., 0.], [0., 0., 0., 1.]]]),
              torch.tensor([[[0., 2., 3., 1.], [1., 1., 0., 0.]]]),
              torch.tensor([[[1., 0., 3., 4.], [2., 2., 0., 1.]]]))
    values = np.stack([m.token_values(z, y, common, common_ids, tail_ids).numpy() for z in logits], axis=-2)
    assert m.check_additivity(values) < 1e-12
    for j, z in enumerate(logits):
        p = z.double().softmax(-1)
        group = torch.stack((p[0, 0, :2].sum(), p[0, 1, 2:].sum())).numpy()
        gold = p.gather(-1, y[..., None]).numpy().ravel()
        np.testing.assert_allclose(values[0, :, j, :3], np.stack((-np.log(gold), -np.log(group), -np.log(gold / group)), -1))
    np.testing.assert_array_equal(values[0, :, :, 3], [[1, 0, 1], [1, 0, 1]])
    actions = {policy: np.array([[0, 2]]) for policy in m.ORIGINAL}
    weights = np.broadcast_to(np.array([[[8, 24, 0], [0, 16, 16]]]), (len(m.PLACEBOS), 1, 2, 3))
    outcomes = m.outcomes(values, actions, weights)
    expected = np.stack((.25 * values[0, 0, 0] + .75 * values[0, 0, 1],
                         .5 * values[0, 1, 1] + .5 * values[0, 1, 2]))
    np.testing.assert_allclose(outcomes[m.PLACEBOS[0]][0], expected)
    np.testing.assert_array_equal(outcomes['vector_RX'][0], values[0, [0, 1], [0, 2]])
    masks = {bucket: np.ones(y.shape, dtype=bool) for bucket in m.nr.BUCKETS}
    masks['common'] = np.array([[True, False]])
    masks['tail'] = ~masks['common']
    sums = m.document_sums(outcomes, masks)
    np.testing.assert_allclose(sums[len(m.ORIGINAL), 0, :, 0], expected.sum(0))
    np.testing.assert_allclose(sums[len(m.ORIGINAL), 0, :, 2], expected[1])


def test_resume_verifies_exact_members_and_recomputes_sums(tmp_path):
    ce = np.array([[[1., 2., 3.], [2., 1., 3.]]], dtype=np.float32)
    values = np.stack((ce, ce / 4, ce * .75, ce == 1), axis=-1).astype(np.float64)
    actions = {policy: np.array([[0, 1]], dtype=np.uint8) for policy in m.ORIGINAL}
    bins = np.array([[15, 15]], dtype=np.uint16)
    weights, _ = m.matched_counts(bins, np.stack([actions[policy] for policy in m.MATCHED]))
    masks = {bucket: np.ones((1, 2), dtype=bool) for bucket in m.nr.BUCKETS}
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    members = m.metric_members(dict(line=np.array([1280]), index=np.array([19])),
                               np.tile(np.arange(4, dtype=np.uint8), (1, 2, 1)), np.array([[0, 2]]),
                               bins, actions, weights, counts)
    sums = m.document_sums(m.outcomes(values, actions, weights), masks)
    payload = dict(members, values=values, document_sums=sums)
    path = tmp_path / 'test_metrics.npz'
    np.savez_compressed(path, **payload)
    restored, recomputed, audit = m.load_resumed_metrics(path, members, ce, actions, masks)
    np.testing.assert_array_equal(restored, values)
    np.testing.assert_array_equal(recomputed, sums)
    assert audit == dict(max_decomposition_error=0., max_f03_ce_error=[0., 0., 0.])

    for key in ('index', 'ranks', 'target_group', 'actions', 'placebo_counts', 'counts', 'document_sums'):
        corrupt = payload[key].copy()
        corrupt.flat[0] += 1
        np.savez_compressed(path, **(payload | {key: corrupt}))
        with pytest.raises(AssertionError, match=key):
            m.load_resumed_metrics(path, members, ce, actions, masks)

    for metrics in ((0,), (0, 2), (3,)):
        corrupt = values.copy()
        corrupt[0, 0, 0, list(metrics)] += 1
        np.savez_compressed(path, **dict(payload, values=corrupt))
        with pytest.raises(AssertionError):
            m.load_resumed_metrics(path, members, ce, actions, masks)
