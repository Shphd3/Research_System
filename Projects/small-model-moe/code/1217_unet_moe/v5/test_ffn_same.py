import numpy as np

import ffn_same as s


def example():
    words = np.array([[8, 7, 8, 7, 6, 7, 8, 7]], dtype=np.uint16)
    ranks = np.broadcast_to([0, 1, 2, 3], (*words.shape, 4)).copy().astype(np.uint8)
    ranks[0, 3] = [0, 1, 3, 2]
    ranks[0, 5] = [0, 1, 3, 2]
    ce = np.broadcast_to([4., 1., 3.], (*words.shape, 3)).copy().astype(np.float32)
    ce[0, 3] = [4., 3., 1.]
    ce[0, 5] = [4., 1., 1.]
    return words, ranks, ce


def test_suffix_ties_physical_remap_and_vote():
    words, ranks, ce = example()
    result = s.donor_choices(words, ranks, ce)
    np.testing.assert_array_equal(result['support'][0, [1, 3, 5, 7]], [0, 1, 2, 3])
    np.testing.assert_array_equal(result['donors'][:, 0, 1], [-1, -1, -1])
    np.testing.assert_array_equal(result['choices'][:, 0, 1], [0, 0, 0, 0])
    assert result['choices'][0, 0, 3] == 2
    np.testing.assert_array_equal(result['donors'][:, 0, 7], [5, 3, 5])
    np.testing.assert_array_equal(result['choices'][:, 0, 7], [2, 1, 2, 1])
    assert result['suffix_length'][0, 7] == 3 and result['rank3_votes'][0, 7] == 2
    suffix = s.suffix_lengths(words[:, :, None] == words[:, None, :])
    np.testing.assert_array_equal(suffix[0, 7, [1, 3]], [2, 3])

    tie_words = np.array([[1, 7, 2, 7, 3, 7]], dtype=np.uint16)
    tie_suffix = s.suffix_lengths(tie_words[:, :, None] == tie_words[:, None, :])
    np.testing.assert_array_equal(tie_suffix[0, 5, [1, 3]], [1, 1])
    tied = s.donor_choices(tie_words, ranks[:, :6], ce[:, :6])
    assert tied['support'][0, 5] == 2
    assert tied['donors'][1, 0, 5] == 3 and tied['suffix_length'][0, 5] == 1

    ranks[0, 5, :2] = [1, 0]
    result = s.donor_choices(words, ranks, ce)
    assert result['support'][0, 7] == 2 and result['donors'][0, 0, 7] == 3


def test_prefix_audit_and_no_cross_document_support():
    words, ranks, ce = example()
    words, ranks, ce = (np.repeat(a, 2, axis=0) for a in (words, ranks, ce))
    original = s.donor_choices(words, ranks, ce)
    assert (original['donors'][..., 0] == -1).all()
    for stop in (1, 4, 6, 7):
        s.audit_prefix(words, ranks, ce, original, stop)
    ce[0, 5] = [100., 99., 0.]
    updated = s.donor_choices(words, ranks, ce)
    for key, value in original.items():
        np.testing.assert_array_equal(value[..., 1, :], updated[key][..., 1, :])


def test_fixed_coverage_and_paired_denominators():
    words, ranks, ce = example()
    retrieval = s.donor_choices(words, ranks, ce)
    action = np.zeros_like(words, dtype=np.uint8)
    action[0, [3, 5, 7]] = [2, 2, 1]
    donor = np.full_like(words, -1, dtype=np.int16)
    donor[0, [3, 5, 7]] = [1, 3, 3]
    sites, actions, flags = s.frozen_decisions(dict(action=action, donor=donor, same_input=action != 0), retrieval)
    np.testing.assert_array_equal(sites.sum((1, 2)), [3, 2, 1])
    np.testing.assert_array_equal(flags[0].sum((1, 2)), [3, 2, 1, 1])
    assert not actions[:, 0].any()
    for block, site in zip(actions, sites, strict=True):
        assert (block[1:, site] != 0).all() and not block[:, ~site].any()
    values = np.broadcast_to([2., 1., 3.], ce.shape)
    metrics = np.stack((values, values / 4, values * .75, values == 1), axis=-1)
    masks = {key: np.ones_like(words, dtype=bool) for key in s.nr.BUCKETS}
    sums, placement, site_stats, counts = s.score(metrics, masks, sites, actions, flags)
    np.testing.assert_array_equal(counts[:, :, 0, 0], [[8, 3], [8, 2], [8, 1]])
    uniform = s.POLICIES.index('uniform')
    np.testing.assert_array_equal(placement[0, uniform, :, 0, 0], [3., 1.5, 1.5])
    assert sums[0, uniform, 1, 0, 0, 0] == 6.
    panel = np.stack((sums, sums))[:, None]
    denominator = np.stack((counts, counts))[:, None]
    panel = np.repeat(panel, len(s.ANCHORS), axis=1)
    denominator = np.repeat(denominator, len(s.ANCHORS), axis=1)
    rows = {(r['anchor'], r['scope'], r['population'], r['policy'], r['reference'], r['metric'], r['bucket']): r
            for r in s.paired_rows(panel, denominator, draws=8)}
    key = ('X_tuned', 'multiple_different', 'sites', 'f10', 'reverse', 'nll', 'all')
    row = rows[key]
    assert (row['n'], row['point'], row['lower'], row['upper'], row['n_models_negative']) == (2, -2., -2., -2., 2)
    full = rows[key[:2] + ('full_test',) + key[3:]]
    assert full['n'] == 16 and full['point'] == -.25
    # The subset estimand counts model-positions, even when support varies by model.
    panel[1, :, 2, :, 1] = 0
    denominator[1, :, 2, 1] = 0
    row = next(r for r in s.paired_rows(panel, denominator, draws=8)
               if tuple(r[k] for k in ('anchor', 'scope', 'population', 'policy', 'reference', 'metric', 'bucket')) == key)
    assert row['n'] == 1 and row['point'] == -2. and row['n_models_negative'] == 1


def test_summary_aggregates_documents_and_matches_paired_points():
    panel = (len(s.ANCHORS), len(s.SCOPES))
    docs, metrics, buckets = 5, len(s.mass.METRICS), len(s.nr.BUCKETS)
    counts = np.zeros((*panel, len(s.POPULATIONS), docs, buckets), dtype=np.int64)
    counts[..., 0] = [[5, 6, 7, 8, 9], [1, 2, 3, 4, 5]]
    counts[..., 1] = [[4, 5, 6, 7, 8], [0, 1, 2, 3, 4]]
    site_stats = np.zeros((*panel, len(s.SITE_FIELDS), docs, buckets), dtype=np.int64)
    site_stats[:, :, 0] = counts[:, :, 1]
    site_stats[:, :, 1, 2:] = counts[:, :, 1, 2:]
    doc_values = np.arange(1, docs + 1)[:, None, None] * np.arange(1, metrics + 1)[None, :, None]
    native = counts[..., None, :] * doc_values
    sums = np.repeat(native[:, :, None], len(s.POLICIES), axis=2).astype(np.float64)
    f10 = s.POLICIES.index('f10')
    sums[:, :, f10] -= counts[:, :, 1:2, :, None, :] * np.arange(1, metrics + 1)[None, None, None, :, None]
    placement = np.zeros((*panel, len(s.POLICIES), len(s.PLACEMENT), docs, buckets))
    placement[:, :, f10, 0] = counts[:, :, 1]
    placement[:, :, f10, 2] = counts[:, :, 1]
    rows = {(r['population'], r['bucket'], r['policy']): r
            for r in s.summary_rows({}, sums, placement, site_stats, counts, 1)
            if r['anchor'] == 'X_tuned' and r['scope'] == 'same'}
    full = rows['full_test', 'all', 'f10']
    assert (full['n'], full['n_sites'], full['support_ge2'], full['switched']) == (35, 15, 12, 15)
    assert (full['nll_sum'], full['agreement_on_sites']) == (100., 1.)
    sites = rows['sites', 'all', 'f10']
    assert (sites['n'], sites['n_sites'], sites['nll_sum']) == (15, 15, 40.)
    common = rows['sites', 'common', 'f10']
    assert (common['n'], common['support_ge2'], common['group_nll_sum'], common['group_nll']) == (10, 9, 60., 6.)
    paired = {(r['population'], r['bucket'], r['metric']): r
              for r in s.paired_rows(sums[None], counts[None], draws=8)
              if (r['anchor'], r['scope'], r['policy'], r['reference']) == ('X_tuned', 'same', 'f10', 'native')}
    for population, bucket, metric in (('full_test', 'all', 'nll'), ('sites', 'all', 'nll'),
                                       ('sites', 'common', 'group_nll')):
        treated, native_row = (rows[population, bucket, p] for p in ('f10', 'native'))
        contrast = paired[population, bucket, metric]
        assert contrast['n'] == treated['n']
        np.testing.assert_allclose(contrast['point'], treated[metric] - native_row[metric])


def test_recount_recovers_all_document_rows_including_uniform():
    from ffn_same_recount import recount_documents

    words, ranks, ce = example()
    candidates = s.donor_choices(words, ranks, ce)
    action = np.zeros(words.shape, dtype=np.uint8)
    action[0, [3, 7]] = [2, 1]
    donor = np.full(words.shape, -1, dtype=np.int16)
    donor[0, [3, 7]] = [1, 3]
    decisions = s.frozen_decisions(dict(action=action, donor=donor, same_input=action != 0), candidates)
    sites, actions, flags = (np.stack((value, value)) for value in decisions)
    nll = np.arange(ce.size, dtype=np.float64).reshape(ce.shape)
    nll[0, 7] = [3., 2., 5.]
    values = np.stack((nll, nll / 4, nll * .75, nll % 2), axis=-1)
    masks = {key: np.ones_like(words, dtype=bool) for key in s.nr.BUCKETS}
    masks['common'][0, ::2] = False
    expected = s.score(values, masks, *decisions)
    for actual, wanted in zip(recount_documents(values, masks, sites, actions, flags), expected, strict=True):
        np.testing.assert_array_equal(actual, np.stack((wanted, wanted)))
