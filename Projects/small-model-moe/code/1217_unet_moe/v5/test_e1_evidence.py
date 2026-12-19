import numpy as np
import pytest

import e1_evidence as evidence


@pytest.fixture(scope='module')
def design():
    pieces = evidence.prompt_pieces(range(4), range(4), 0)
    vocab = {piece: i for i, piece in enumerate(dict.fromkeys(pieces))}
    return evidence.build_design(vocab)


def test_complete_index_and_irrelevant_swap(design):
    original, related, unrelated = design['prompt_index'].T
    order, names, position = (design[key] for key in ('color_order', 'name_order', 'evidence_position'))
    assert design['tokens'].shape == (2304, 27) and design['prompt_index'].shape == (6912, 3)
    assert design['text'][0] == evidence.EXAMPLE_PROMPT
    np.testing.assert_array_equal(np.bincount(original), np.full(2304, 3))
    query = position[original]
    partner = design['partner_position']
    for swapped in (related, unrelated):
        np.testing.assert_array_equal(names[swapped], names[original])
        np.testing.assert_array_equal(position[swapped], query)
        np.testing.assert_array_equal(np.sort(order[swapped], axis=1), np.sort(order[original], axis=1))
    index = np.arange(len(original))
    related_changed = np.zeros((len(original), 4), dtype=bool)
    related_changed[index, query] = related_changed[index, partner] = True
    unrelated_changed = ~related_changed
    np.testing.assert_array_equal(order[related] != order[original], related_changed)
    np.testing.assert_array_equal(order[unrelated] != order[original], unrelated_changed)
    np.testing.assert_array_equal(order[related, query], order[original, partner])
    left, right = design['irrelevant_positions'].T
    np.testing.assert_array_equal(order[unrelated, left], order[original, right])
    np.testing.assert_array_equal(order[unrelated, right], order[original, left])
    np.testing.assert_array_equal((design['tokens'][related] != design['tokens'][original]).sum(1), 2)
    np.testing.assert_array_equal((design['tokens'][unrelated] != design['tokens'][original]).sum(1), 2)
    assert design['query_cross'].shape == (6912, 2)
    for crossed, table in zip(design['query_cross'].T, (original, related), strict=True):
        np.testing.assert_array_equal(names[crossed], names[table])
        np.testing.assert_array_equal(order[crossed], order[table])
        np.testing.assert_array_equal(position[crossed], partner)
        np.testing.assert_array_equal(design['tokens'][crossed, :-3], design['tokens'][table, :-3])
        np.testing.assert_array_equal((design['tokens'][crossed] != design['tokens'][table]).sum(1), 1)


def test_oracle_follows_swaps_and_uses_original_margin_orientation(design):
    target = design['target']
    logp = np.full((len(target), 4), -4.)
    logp[np.arange(len(target)), target] = -1.
    paired = evidence.pair_metrics(design, logp)
    np.testing.assert_array_equal(paired['margin'], np.tile([3., -3., 3.], (6912, 1)))
    assert np.all(paired['relevant_effect'] == 3.) and np.all(paired['irrelevant_effect'] == 0.)
    assert paired['sign_follows'].all() and paired['four_way_both'].all() and paired['four_way_all_three'].all()
    assert paired['four_way_crossed'].all()
    np.testing.assert_array_equal(paired['cross_margin'], np.tile([-3., 3.], (6912, 1)))
    np.testing.assert_array_equal(paired['double_difference'], np.full(6912, 3.))
    rows = list(evidence.summarize(design, dict(color_logp=logp, vocab_argmax=design['color_ids'][target],
                                              correct_logp=logp[np.arange(len(target)), target]), paired, {}))
    assert rows[0]['vocab_ce'] == 1. and rows[0]['vocab_accuracy'] == 1.
    assert all(row['four_way_crossed'] == 1. and row['double_difference'] == 3. for row in rows)
    assert all(row['n_prompts'] == 576 and row['n_pairs'] == 1728 for row in rows[1:])


def test_first_position_shortcut_passes_legacy_subset_but_fails_crossed_queries(design):
    order = design['color_order']
    logp = np.full((len(order), 4), -4.)
    logp[np.arange(len(order)), order[:, 0]] = -1.
    paired = evidence.pair_metrics(design, logp)
    original = design['prompt_index'][:, 0]
    query = design['evidence_position'][original]
    assert np.mean(logp.argmax(-1) == design['target']) == .25
    assert paired['sign_follows'][query == 0].all()
    assert not paired['sign_follows'][query != 0].any()
    assert paired['four_way_both'].mean() == .25
    assert paired['four_way_all_three'].mean() == .25
    assert not paired['irrelevant_effect'].any()
    assert not paired['four_way_crossed'].any()
    assert not paired['double_difference'].any()
    assert not evidence.pair_metrics(design, np.zeros_like(logp))['sign_follows'].any()
