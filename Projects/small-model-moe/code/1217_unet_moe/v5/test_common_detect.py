import numpy as np
import pytest

import common_detect as detect


def test_public_auc_uses_public_as_positive_and_splits_exact_ties():
    scores = np.array([3., 2., 2., 0.])
    public = np.array([True, True, False, False])
    assert detect.public_auc(scores, public) == .875
    assert detect.public_auc(-scores, public) == .125
    assert detect.public_auc(np.ones_like(scores), public) == .5


def test_sample_roles_separate_warm_exposure_and_rare_retrieval():
    a, b = np.indices((12, 12))
    function = ((a // 3) ^ (b // 3)).ravel()
    is_held = (a % 3 == b % 3).ravel()
    seen, held = np.flatnonzero(~is_held), np.flatnonzero(is_held)
    counts = ((~is_held) & (function == 0)).astype(int) * 1024
    warm, rare_sources, public_mask, rare_targets = detect.cue_roles(counts, seen, held, function)
    assert (len(warm), len(rare_sources), public_mask.sum(), len(rare_targets)) == (24, 72, 12, 36)
    assert not counts[np.r_[rare_sources, held]].any()
    i, j = detect.disjoint_token_pairs(rare_sources, rare_targets)
    source, target = rare_sources[i], rare_targets[j]
    assert (source // 12 != target // 12).all() and (source % 12 != target % 12).all()
    np.testing.assert_array_equal(np.unique(target), rare_targets)
    counts[rare_sources[0]] = 1
    with pytest.raises(AssertionError):
        detect.cue_roles(counts, seen, held, function)


def test_rare_retrieval_splits_near_ties_and_weights_targets_equally():
    score = np.array([1., 1. - 5e-13, 1. - 2e-12, 0.])
    same = np.array([True, False, True, True])
    target = np.array([7, 7, 7, 9])
    result = detect.nearest_function(score, same, target)
    assert result == dict(same_function_probability=.75, tie_fraction=.5, mean_tie_size=1.5)
    order = [3, 2, 0, 1]
    assert result == detect.nearest_function(score[order], same[order], target[order])


def test_transfer_uses_step48_qk_ce_reduction_for_the_preselected_source():
    source, target = np.array([0, 13, 26, 39]), np.array([40, 53])
    function = np.zeros(144, dtype=int)
    function[[13, 26, 39, 40]] = 1
    before = np.ones((3, 1, 4, 2))
    after = before.copy()
    after[0, 0, :, 0] = [1.125, .75, 1., .5]
    after[1:, 0, :, 0] = [.5, 1., 1., 1.]
    zero = np.zeros((3, 1, 4), dtype=bool)
    zero[0, 0, 2] = True
    fixed = dict(source_cue=source, target_cue=target, pair_e=function, eta=np.array([.03]),
                 zero_direction=zero, actual_step_norm=np.where(zero, 0., .03), gain=before - after)
    left, right, gain = detect.transfer_pairs(fixed, target[:1])
    np.testing.assert_array_equal(left, [0, 13])
    np.testing.assert_array_equal(right, [40, 40])
    np.testing.assert_array_equal(gain, [-.125, .25])
    z = np.zeros((144, 2))
    z[[0, 40]] = [1., 0.]
    z[13] = [0., 1.]
    a = dict(train_count=np.bincount(source[:1], minlength=144), gate_prior=np.full((144, 4), .25))
    selected = detect.transfer_rows(1, 0, a, dict(z=(z,)), fixed, target[:1])
    by_method = {r['method']: r['value'] for r in selected if r['metric'] == 'selected_mean_gain'}
    assert by_method['z'] == -.125
    assert by_method['uniform'] == .0625
    assert by_method['oracle_best_realized'] == .25
