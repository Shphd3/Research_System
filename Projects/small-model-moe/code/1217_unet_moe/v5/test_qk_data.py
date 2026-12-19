import numpy as np
import pytest

from qk_data import (BATCH, EVAL_ROWS, MIX, MIX_COUNTS, REVIEW, SEGMENT, STEPS, WARM,
                     corrupt, encode, eval_indices, eval_pairs, expected_accuracy, expected_nll,
                     learn_aliases, make_pairs, oracle_function, pool, select_rows, table_keys,
                     train_schedule, verify_disjoint_tables, verify_encoded, verify_pairs,
                     verify_source_panel)


def table(question_alias=23, shift=0):
    x = np.zeros(45, dtype=np.uint8)
    x[2:32:8] = [15, 16, 15, 16]
    x[4:32:8] = [39, 40, 40, 39]
    x[7:32:8] = np.arange(55 + shift, 59 + shift)
    x[37], x[40], x[44] = 39, question_alias, 14
    return x


def aliases():
    return np.arange(16, dtype=np.uint8) % 8 + 15


def test_aliases_are_learned_from_training_and_conflicts_fail():
    x = np.repeat(table()[None], 16, axis=0)
    x[:, 40] = np.arange(23, 39)
    x[:, 2:32:8] = np.column_stack((aliases(), 15 + (aliases() - 14) % 8,
                                      aliases(), 15 + (aliases() - 14) % 8))
    y = np.full(16, 55, dtype=np.uint8)
    np.testing.assert_array_equal(learn_aliases(x, y), aliases())
    with pytest.raises(AssertionError):
        learn_aliases(np.concatenate((x, x[:1])), np.append(y, np.uint8(58)))


def test_four_counterfactuals_read_distinct_rows_of_one_table():
    pairs = make_pairs(np.random.default_rng([82400, 121715]))
    ids = np.array([pool(pairs, e, False)[0] for e in range(4)])
    original = np.repeat(table()[None], 4, axis=0)
    encoded = encode(original, ids, aliases(), pairs)
    np.testing.assert_array_equal(encoded['pos'], [0, 3, 2, 1])
    np.testing.assert_array_equal(encoded['y'], [0, 3, 2, 1])
    np.testing.assert_array_equal(encoded['x'][:, :42], original[:, :42])
    np.testing.assert_array_equal(encoded['x'][:, 44], 14)
    np.testing.assert_array_equal(oracle_function(encoded['x'], pairs['pair_e']), np.arange(4))
    data = {'sample_' + key: value for key, value in encoded.items()}
    np.testing.assert_array_equal(verify_encoded(data, 'sample', original, aliases(), pairs, encoded['y']), ids)
    data['sample_x'][0, 7] = 66
    with pytest.raises(AssertionError):
        verify_encoded(data, 'sample', original, aliases(), pairs, encoded['y'])


def test_table_overlap_ignores_record_order_and_preserves_internal_repetition():
    first = table()
    reordered = first.copy()
    reordered[:32] = first[:32].reshape(4, 8)[[2, 0, 3, 1]].ravel()
    np.testing.assert_array_equal(table_keys(first[None]), table_keys(reordered[None]))
    splits = {'train': (np.stack([first, reordered]), np.array([55, 55])),
              'old': (table(shift=4)[None], np.array([59])),
              'tail': (table(shift=8)[None], np.array([63]))}
    verify_disjoint_tables(splits)
    assert len(splits['train'][0]) == 2
    splits['tail'] = (reordered[None], np.array([55]))
    with pytest.raises(AssertionError, match='train.*tail'):
        verify_disjoint_tables(splits)


def source_panel(blocks):
    original = table()
    reordered = original.copy()
    reordered[:32] = original[:32].reshape(4, 8)[[2, 0, 3, 1]].ravel()
    rows = np.tile(np.stack([original, reordered]), (blocks * 8, 1))
    return rows, np.full(len(rows), 55, dtype=np.uint8)


@pytest.mark.parametrize('blocks', [767, 768])
def test_old_accepts_retained_whole_table_blocks(blocks):
    x, y = source_panel(blocks)
    verify_source_panel('old', x, y)
    selected = eval_indices(len(x), np.random.default_rng(82405))
    assert len(selected) == np.unique(selected // 16).size == EVAL_ROWS


@pytest.mark.parametrize(('panel', 'blocks'), [('old', 752), ('old', 769), ('tail', 501), ('tail', 513)])
def test_eval_panel_rejects_row_counts_outside_retention_bounds(panel, blocks):
    with pytest.raises(AssertionError, match='retained rows'):
        verify_source_panel(panel, *source_panel(blocks))


def test_old_rejects_partial_blocks_mismatched_labels_and_mixed_tables():
    x, y = source_panel(767)
    with pytest.raises(AssertionError, match='incomplete table block'):
        verify_source_panel('old', x[:-1], y[:-1])
    with pytest.raises(AssertionError, match='input and label shapes'):
        verify_source_panel('old', x, y[:-1])
    x[15] = table(shift=4)
    with pytest.raises(AssertionError, match='mixed tables within a block'):
        verify_source_panel('old', x, y)


def test_training_retains_exact_row_count_without_block_requirement():
    x, y = source_panel(4096)
    x[15] = table(shift=4)
    verify_source_panel('train', x, y)
    with pytest.raises(AssertionError, match='training rows'):
        verify_source_panel('train', x[:-1], y[:-1])


def test_pairs_and_training_schedule_have_exact_margins():
    rng = np.random.default_rng([82401, 121715])
    pairs = make_pairs(rng)
    verify_pairs(pairs)
    schedule = train_schedule(pairs, rng)
    assert schedule.shape == (STEPS, BATCH)
    assert not pairs['pair_held'].ravel()[schedule].any()
    for part in (schedule[:WARM], schedule[-REVIEW:]):
        counts = np.bincount(part.ravel(), minlength=144)
        assert counts.sum() == counts[pool(pairs, 0, False)].sum()
        counts = counts[pool(pairs, 0, False)]
        assert counts.max() - counts.min() <= 1
    mix = schedule[WARM:WARM + MIX]
    e = pairs['pair_e'].ravel()[mix]
    for function, count in enumerate(MIX_COUNTS):
        assert ((e == function).sum(1) == count).all()
        for block in mix.reshape(-1, SEGMENT * BATCH):
            hits = np.bincount(block, minlength=144)[pool(pairs, function, False)]
            np.testing.assert_array_equal(hits, np.full(24, [26, 3, 2, 1][function]))
    bad = {name: value.copy() for name, value in pairs.items()}
    bad['pair_perm'].ravel()[pool(pairs, 1, False)[0]] = 0
    with pytest.raises(AssertionError):
        verify_pairs(bad)


def test_evaluation_uses_distinct_blocks_and_exact_pair_coverage():
    rng = np.random.default_rng([82402, 121715])
    pairs = make_pairs(rng)
    idx = eval_indices(8192, rng)
    assert len(idx) == len(np.unique(idx // 16)) == EVAL_ROWS
    for held, repeats in ((False, 16), (True, 32)):
        ids = eval_pairs(pairs, held, rng)
        assert ids.shape == (4, EVAL_ROWS)
        for e in range(4):
            chosen, counts = np.unique(ids[e], return_counts=True)
            np.testing.assert_array_equal(chosen, pool(pairs, e, held))
            assert (counts == repeats).all()


def test_noise_is_replayable_and_redraws_can_equal_the_clean_label():
    clean = np.tile(np.arange(16, dtype=np.uint8), (896, 4))
    actual, flags = corrupt(clean, np.random.default_rng(21))
    rng = np.random.default_rng(21)
    expected_flags = rng.random(clean.shape) < .1
    redraws = rng.integers(16, size=clean.shape, dtype=np.uint8)
    np.testing.assert_array_equal(flags, expected_flags)
    np.testing.assert_array_equal(actual[~flags], clean[~flags])
    np.testing.assert_array_equal(actual[flags], redraws[flags])
    assert (flags & (actual == clean)).any()


def test_expected_scores_match_explicit_label_distribution():
    logits = np.stack([np.arange(16) * 40., -np.arange(16) * 40.])
    clean = np.array([15, 9])
    weights = np.full_like(logits, .1 / 16)
    weights[np.arange(2), clean] += .9
    nll = np.logaddexp.reduce(logits, axis=1)[:, None] - logits
    np.testing.assert_allclose(expected_nll(logits, clean), (weights * nll).sum(1))
    predictions = logits.argmax(1)
    np.testing.assert_allclose(expected_accuracy(predictions, clean), weights[np.arange(2), predictions])
