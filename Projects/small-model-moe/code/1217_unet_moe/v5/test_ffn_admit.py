import numpy as np
import pytest

import ffn_admit as a


def example():
    words = np.array([[3, 4, 5, 4, 5]], dtype=np.uint16)
    ranks = np.tile(np.arange(4, dtype=np.uint8), (*words.shape, 1))
    ranks[0, 1] = [0, 1, 3, 2]
    donor = np.array([[[-1, 0, 0, 1, 2]], [[-1, 0, 1, 1, 2]]], dtype=np.int16)
    sim = np.array([[[-np.inf, .4, .1, .7, .9]], [[-np.inf, .8, .3, .6, .2]]])
    gains = np.empty((4, *words.shape, 2), dtype=np.float64)
    gains[:] = [[-2., -2.], [2., 2.], [0., -1.], [1., -2.], [3., 4.]]
    gains[a.SIGNALS.index('exact'), 0, 0] = [1., 2.]
    return words, ranks, donor, sim, gains


def test_donor_ties_inversion_and_same_site_priority():
    records, forced, suffix = a.recommendations(*example())
    np.testing.assert_array_equal(suffix, [[[0, 0, 0, 1, 2]], [[0, 0, 0, 1, 2]]])
    np.testing.assert_array_equal(records[a.PRIMARY]['recommended'], [[0, 0, 0, 2, 0]])
    np.testing.assert_array_equal(forced['H'][0], [[0, 2, 1, 2, 1]])
    np.testing.assert_array_equal(records['H_target_gain']['confidence'], [[0., 0., 0., 2., 0.]])
    np.testing.assert_array_equal(records['H_target_suffix']['confidence'], suffix[0])
    actions = {p: a.history.apply_threshold(records[p], 0) for p in a.METHODS}
    extra = a.fixed_sites(actions, forced)
    for p in a.EXACT_CONTROLS:
        np.testing.assert_array_equal(extra[p] != 0, actions[a.EXACT] != 0)
    assert extra['H_exact_sites_target'][0, 1] == 2
    assert actions[a.PRIMARY][0, 1] == 0
    np.testing.assert_array_equal(extra['H_exact_sites_exact'], actions[a.EXACT])
    np.testing.assert_array_equal(extra['H_target_sim_flipped'], [[0, 0, 0, 1, 0]])


def test_prefix_and_invalid_future_or_reordered_donor():
    words, ranks, donor, sim, gains = example()
    for cut in range(1, words.shape[1] + 1):
        a.audit_prefix(words, ranks, donor, sim, gains, cut)
    invalid = donor.copy()
    invalid[0, 0, 2] = 3
    with pytest.raises(AssertionError):
        a.recommendations(words, ranks, invalid, sim, gains)
    ranks[0, 2, :2] = [1, 0]
    with pytest.raises(AssertionError):
        a.recommendations(words, ranks, donor, sim, gains)


def test_suffix_ties_get_equal_admission_and_tune_keeps_abstention():
    words, ranks, donor, sim, gains = example()
    gains[:, 0, 0] = 3.
    records, _, _ = a.recommendations(words, ranks, donor, sim, gains)
    record = records['H_target_suffix']
    actions = a.history.apply_threshold(record, 0)
    assert actions[0, 1] and actions[0, 2]
    assert not a.history.apply_threshold(record, 1)[0, 1:3].any()
    threshold, rows = a.history.tune_threshold(record, np.ones((*words.shape, 3)))
    assert threshold is None and rows[0]['selected'] and len(rows) == 5


def test_document_totals_uniform_hurt_and_same_vs_different():
    words, ranks, donor, sim, gains = example()
    records, forced, suffix = a.recommendations(words, ranks, donor, sim, gains)
    actions = {p: a.history.apply_threshold(records[p], 0) for p in a.METHODS}
    actions['native'] = np.zeros(words.shape, dtype=np.uint8)
    actions.update(a.fixed_sites(actions, forced))
    actions = {key: np.concatenate((value, np.zeros_like(value))) for key, value in actions.items()}
    suffix = np.concatenate((suffix, suffix), axis=1)
    nll = np.broadcast_to([4., 2., 8.], (2, 5, 3))
    values = np.stack((nll, nll / 4, nll * .75, nll < 3), axis=-1)
    masks = {bucket: np.ones((2, 5), dtype=bool) for bucket in a.nr.BUCKETS}
    masks['common'][:, 1:] = False
    counts = np.stack([masks[b].sum(-1) for b in a.nr.BUCKETS], axis=-1)
    sums, placement = a.score_documents(values, masks, actions, suffix, a.POLICIES)
    rows = {(row['policy'], row['bucket']): row for row in
            a.summary_rows({}, sums * 2, placement * 2, counts, 2)}
    uniform = 'H_exact_sites_uniform'
    row = rows[uniform, 'all']
    assert (row['n'], row['nll_sum'], row['within_nll_sum']) == (20, 86., 64.5)
    assert (row['switched'], row['hurt'], row['same_input_switched'], row['different_input_switched']) == (6, 3., 2, 4)
    assert row['suffix_tokens_switched'] == 2
    paired = list(a.paired_rows(np.stack((sums, sums)), np.stack((counts, counts)), a.POLICIES,
                                [(uniform, 'native')], 'full_test', draws=16))
    result = next(row for row in paired if row['metric'] == 'nll' and row['bucket'] == 'all')
    assert result['n'] == 20
    np.testing.assert_allclose(result['point'], rows[uniform, 'all']['nll'] - rows['native', 'all']['nll'])
