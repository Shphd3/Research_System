import numpy as np
import torch

import v12_origin as origin


r = origin.r


def test_pseudo_pair_sign_raw_columns_and_strict_native_threshold():
    values = np.array([[3., 1., 5.], [4., 6., 5.]])
    loss = np.broadcast_to(values[:, None, None], (2, 1, len(r.PAIRS), 3))
    pseudo = origin.pseudo_pairs(loss)
    assert pseudo.shape == (2, 1, 6, 2)
    np.testing.assert_array_equal(pseudo[0, 0], np.tile([[3., 5.], [1., 5.]], (3, 1)))

    def read(part):
        return torch.tensor([[0.], [1.]], dtype=torch.float64)[part]

    fit = r.fit_ridges(read, 1, pseudo, slice(0, 2), 'cpu')
    pred = origin.raw_predictions(read, fit, slice(0, 2))
    assert pred.shape == (3, 2, 3, 2)
    np.testing.assert_allclose(pred.mean(dim=1), np.broadcast_to([[1.5, 1.5]] * 3, (3, 3, 2)))
    choices = origin.route_choices(torch.tensor([[0., 0.], [2., 2.], [-1., .01], [-2., -1.]]))
    assert choices.tolist() == [[2, 2, 0, 2], [0, 1, 0, 0], [2, 1, 1, 1], [2, 2, 1, 2]]


def test_tune_joint_policies_share_alpha_and_inference_reads_only_test_inputs():
    dtype = torch.float64
    # Alpha 0 uses A, alpha 1 uses B, alpha 2 uses native on TUNE.
    raw = torch.tensor([[2., 1.], [1., 2.], [-1., -2.]], dtype=dtype).repeat(1, 3)
    weights = torch.stack((raw, torch.full_like(raw, 999.)), dim=-1).flatten(1).unsqueeze(1)
    fit = dict(origin=torch.zeros(1, dtype=dtype), centered_mean=torch.zeros(1, dtype=dtype),
               scale=torch.ones(1, dtype=dtype), constant=torch.zeros(1, dtype=torch.bool),
               weights=weights, intercept=torch.zeros(12, dtype=dtype))
    loss = np.array([[[[4., 3., 1.], [1., 4., 3.], [3., 3., 9.]]]])
    seen = []

    def read(part):
        seen.append(part)
        return torch.ones((part.stop - part.start, 1), dtype=dtype)

    tune_nll, selected = origin.tune_ridges(read, fit, loss, slice(8, 9))
    np.testing.assert_array_equal(selected, [[2, 2, 2, 2], [0, 2, 0, 0], [0, 0, 0, 0]])
    assert tune_nll[:, 0, 2].argmin() == 1
    assert seen == [slice(8, 9)]
    seen.clear()
    choice = origin.infer(read, fit, selected, slice(10, 12), 1)
    assert choice.shape == (4, 3, 2, 1) and choice.dtype == np.uint8
    assert seen == [slice(10, 12)]
    np.testing.assert_array_equal(choice[:, 0, 0, 0], [2, 2, 0, 2])
    np.testing.assert_array_equal(choice[:, 1, 0, 0], [0, 2, 0, 0])


def test_cofailure_decomposition_and_frozen_choices_under_changed_losses():
    ce = np.array([[[4., 5., 3.], [2., 3., 4.]], [[3., 3., 3.], [4., 2., 3.]]])
    loss = np.broadcast_to(ce[:, :, None], (2, 2, len(r.PAIRS), 3))
    masks = dict.fromkeys(origin.nr.BUCKETS, np.ones((2, 2), dtype=bool))
    oracle = np.moveaxis((loss[..., 0] < loss[..., 1]).astype(np.uint8), -1, 0)
    fixed = np.broadcast_to(np.array([[0, 2], [1, 0]], dtype=np.uint8), oracle.shape)
    original = fixed.copy()
    frozen = {'fixed': fixed}
    sums, loads, oracles, diagnostics = origin.score_stage(loss, frozen, oracle, masks)
    assert sums.shape == (3, 3, 2, 7) and loads.shape == (3, 3, 2, 7, 3)
    np.testing.assert_array_equal(diagnostics[0, :, :, 0], [[1, 0], [-1, -1], [-2, -1], [1, 0]])
    np.testing.assert_allclose(diagnostics[:, 1] - diagnostics[:, 3], diagnostics[:, 2])
    np.testing.assert_allclose(sums[:, 1] - sums[:, 2], diagnostics[:, 3])
    np.testing.assert_array_equal(oracles[0, 1], [[2, 0], [2, 1]])
    final = loss + np.array([2., 1., 0.])
    final_oracle = np.moveaxis((final[..., 0] < final[..., 1]).astype(np.uint8), -1, 0)
    final_sums, final_loads, _, _ = origin.score_stage(final, frozen, final_oracle, masks)
    np.testing.assert_array_equal(frozen['fixed'], original)
    np.testing.assert_array_equal(loads[:, 0], final_loads[:, 0])
    assert (sums[:, 0] != final_sums[:, 0]).any()
    rotated = r.rotate(fixed)
    np.testing.assert_array_equal(rotated[:, 0, :], fixed[:, 1, :])
    for code in range(3):
        np.testing.assert_array_equal((rotated == code).sum(axis=1), (fixed == code).sum(axis=1))


def test_paired_bootstrap_uses_same_documents_and_token_denominator():
    policies = (*origin.BASELINES, origin.SEALED_PSBM,
                *(origin.policy(family, mode) for family in origin.FAMILIES
                  for mode in ('joint_ab', 'joint_or_native', 'joint_or_native_rotated')), *origin.ORACLES)
    counts = np.zeros((3, len(origin.nr.BUCKETS)), dtype=np.int64)
    counts[:, 0] = [1, 3, 2]
    sums = np.full((2, 3, 2, len(policies), *counts.shape), 10.)
    i = policies.index(origin.ORACLES[1])
    sums[:, 0, 0, i, :, 0] += [[-1, -6, 0], [-3, 0, -4]]
    rows = list(origin.paired_rows(sums, counts, policies, draws=64))
    row, = (row for row in rows if (row['pair'], row['stage'], row['policy'], row['reference'], row['bucket']) ==
            (r.PAIR_NAMES[0], 'mix', origin.ORACLES[1], origin.ORACLES[0], 'all'))
    index = np.random.default_rng(origin.SEED).integers(3, size=(64, 3))
    delta = np.array([-2., -3., -2.])
    ratios = delta[index].sum(1) / counts[index, 0].sum(1)
    assert row['n'] == 6 and row['n_models_negative'] == 2 and row['valid_draws'] == 64
    np.testing.assert_allclose([row['point'], row['lower'], row['upper']],
                               [delta.sum() / 6, *np.percentile(ratios, [2.5, 97.5])])
