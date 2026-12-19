import numpy as np
import torch

import ffn_validate as v


def test_causal_donors_and_action_partition():
    words = np.array([[7, 7, 9, 9]])
    ranks = np.array([[[0, 1, 2, 3], [0, 1, 3, 2], [0, 1, 3, 2], [0, 1, 2, 3]]])
    features = torch.ones(1, 4, 2, dtype=torch.float64)
    records = dict(v.history.donors(torch.from_numpy(ranks), torch.from_numpy(words), [('H', features)]))
    cosine, donor, support = (field.numpy() for field in records['H'])
    np.testing.assert_array_equal(donor, [[-1, 0, 1, 2]])
    np.testing.assert_array_equal(support, [[0, 1, 2, 3]])
    gains = np.broadcast_to([2., 1.], (len(v.normalizer.SIGNALS), 1, 4, 2)).copy()
    thresholds = dict.fromkeys(v.normalizer.METHODS, .5)
    actions, _, forced, same = v.decisions(words, ranks, donor, cosine, support, gains, thresholds)
    np.testing.assert_array_equal(actions[v.normalizer.PRIMARY], [[0, 2, 1, 2]])
    np.testing.assert_array_equal(actions[v.SAME_ONLY], [[0, 2, 0, 2]])
    np.testing.assert_array_equal(actions[v.DIFFERENT_ONLY], [[0, 0, 1, 0]])
    np.testing.assert_array_equal(actions['H_top16_sites_uniform'], [[0, 3, 3, 3]])
    np.testing.assert_array_equal(forced['top16'], actions[v.normalizer.PRIMARY])
    np.testing.assert_array_equal(same, [[False, True, False, True]])
    changed = gains.copy()
    changed[:, :, 2:] = [-5., -6.]
    other, _, _, _ = v.decisions(words, ranks, donor, cosine, support, changed, thresholds)
    for policy in v.POLICIES:
        np.testing.assert_array_equal(other[policy][:, :3], actions[policy][:, :3])
    v.normalizer.audit_prefix(ranks, donor, cosine, support, gains, thresholds, 3)


def test_document_aggregation_uses_native_outside_switch_sites():
    ce = np.array([[[2., 1., 3.], [4., 7., 3.], [3., 1., 1.]]])
    full = np.ones((1, 3), dtype=bool)
    masks = {bucket: full for bucket in v.nr.BUCKETS}
    same = np.array([[True, False, False]])
    actions = dict(native=np.array([[0, 0, 0]]), uniform=np.array([[3, 3, 0]]), same_only=np.array([[1, 0, 0]]))
    sums, placement = v.reduce_documents(ce, masks, actions, same)
    np.testing.assert_array_equal(sums[:, 0, 0], [9., 10., 8.])
    np.testing.assert_array_equal(placement[1, 0, :, 0], [2, 1, 1, 1, 0, 0, 2])
    np.testing.assert_array_equal(placement[2, 0, :, 0], [1, 0, 1, 0, 1, 0, 0])


def test_bootstrap_reuses_draws_and_keeps_bucket_denominators():
    counts = np.array([[4, 0], [8, 0], [12, 0]])
    delta = np.stack((counts * 2, counts * -3), axis=1)
    first, empty, second, _ = v.bootstrap(delta, counts, draws=64)
    assert first['n'] == second['n'] == 24
    assert first['point'] == first['lower'] == first['upper_975'] == 2.
    assert second['point'] == second['lower_975'] == second['upper'] == -3.
    assert empty['n'] == empty['valid_draws'] == 0 and empty['point'] is None
