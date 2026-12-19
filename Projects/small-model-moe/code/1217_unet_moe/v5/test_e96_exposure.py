import numpy as np

import e96_exposure as exposure


def test_windows_deduplicate_documents_and_keep_first_step_in_training_order():
    held = np.array([[8191, 4, 8191, 4, 7]], dtype=np.uint16)
    mix = np.array([[2, 2, 2, 2, 2], [8191, 4, 8191, 4, 7], [4, 8191, 4, 8191, 4]], dtype=np.uint16)
    got = exposure.exposures(held, mix[1:], mix, 8192, 1)
    np.testing.assert_array_equal(got['xy_parent_docs'], [[2, 2, 2, 1]])
    np.testing.assert_array_equal(got['xy_mix_docs'], [[2, 2, 2, 1]])
    np.testing.assert_array_equal(got['xy_first_mix_step'], [[2, 2, 2, 2]])
    np.testing.assert_array_equal(got['wxy_mix_docs'], [[-1, 2, 2, 1]])
    np.testing.assert_array_equal(got['wxy_first_mix_step'], [[-1, 2, 2, 2]])
    assert got['wxy_key'][0, 1] == (8191 * 8192 + 4) * 8192 + 8191
    reversed_mix = exposure.exposures(held, mix[1:], mix[::-1], 8192, 1)
    np.testing.assert_array_equal(reversed_mix['wxy_first_mix_step'], [[-1, 1, 1, 2]])
    # The only xy match would straddle the documents if they were flattened.
    words = np.array([[2, 2, 3], [4, 5, 5]], dtype=np.uint16)
    held = np.array([[3, 4, 5]], dtype=np.uint16)
    got = exposure.exposures(held, words, words, 6, 1)
    np.testing.assert_array_equal(got['xy_mix_docs'], [[0, 1]])
    np.testing.assert_array_equal(got['xy_first_mix_step'], [[-1, 2]])
    np.testing.assert_array_equal(got['wxy_mix_docs'], [[-1, 0]])


def test_document_frequency_across_chunk_and_batch_boundaries():
    words = np.array([[1, 2, 1, 2], [3, 1, 2, 0], [0, 1, 2, 3]], dtype=np.uint16)
    counts, first = exposure.document_frequency(words, (np.array([6, 11]), np.array([6, 22])),
                                               4, batch=2, block=1)
    np.testing.assert_array_equal(counts[0], [3, 1])
    np.testing.assert_array_equal(first[0], [1, 2])
    np.testing.assert_array_equal(counts[1], [1, 0])
    np.testing.assert_array_equal(first[1], [2, -1])


def test_joined_edges_use_ascii_bytes():
    tokenizer = dict(model=dict(type='BPE', vocab={'ĠAb': 0, 'c-': 1, 'éA': 2, 'ĊD': 3, 'SPECIAL': 4, '': 5}),
                     decoder={'type': 'ByteLevel'}, added_tokens=[{'id': 4, 'special': True}])
    before, after = exposure.tokenizer_edges(tokenizer, 6)
    np.testing.assert_array_equal(before, [False, True, False, False, False, False])
    np.testing.assert_array_equal(after, [True, False, True, True, False, False])
    assert after[0] and before[1] and not before[0]


def test_matching_weights_documents_then_contexts_then_cells_then_y():
    # The first cell has two positions for w=1 in document zero, a second
    # document for w=1, and a different w in each of the other two documents.
    x = np.array([[10, 10], [10, 0], [10, 0], [10, 0], [11, 0], [11, 0], [10, 0], [10, 0],
                  [12, 12], [13, 0]])
    y = np.array([[20, 20], [20, 0], [20, 0], [20, 0], [20, 0], [20, 0], [21, 0], [21, 0], [21, 21], [21, 0]])
    w = np.array([[1, 1], [1, 0], [2, 0], [3, 0], [1, 0], [2, 0], [1, 0], [2, 0], [1, 2], [1, 0]])
    mix = np.where(w == 1, 0, 1)
    mix[3, 0] = 0
    raw = np.array([[0., 8.], [8., 0.], [2., 0.], [2., 0.], [0., 0.], [-6., 0.], [0., 0.], [-10., 0.],
                    [0., -100.], [-50., 0.]])
    scores = np.repeat(raw[..., None], len(exposure.COLUMNS), axis=-1)
    rows, eligible, support, ids = exposure.matched(x, y, w, x > 0, np.zeros_like(x), mix, scores)
    assert [row['status'] for row in rows] == ['matched', 'matched', 'matched', 'shared_document', 'missing_side']
    first = rows[0]
    assert (first['unexposed_positions'], first['unexposed_documents'], first['unexposed_w']) == (4, 3, 2)
    assert first['qf_minus_df_ce'] == -2.
    assert ids[0, 0] == ids[0, 1] == 0 and ids[1, 1] == -1
    per_y, result = exposure.summarize(eligible, support, draws=64)
    assert [row['qf_minus_df_ce'] for row in per_y] == [-4., -10.]
    point = result['estimates']['qf_minus_df_ce']
    assert point['estimate'] == -7.  # Equal y weights, despite unequal cell counts.
    assert point['ci95'] == [-10., -4.]
    assert result['unexposed_documents'] == 5 and result['exposed_documents'] == 3
    assert result['priority_pass'] is None and result['evidence'] == 'descriptive_only'
    _, empty = exposure.summarize([], [set(), set()], draws=64)
    assert empty['estimates']['qf_minus_df_ce'] == dict(estimate=None, ci95=None)


def test_contrasts_and_priority_thresholds():
    values = np.arange(9 * 5, dtype=np.float64).reshape(9, 1, 1, 5)
    scores = exposure.deltas(values).reshape(4, 6)
    np.testing.assert_array_equal(scores[:, 0], [5, -25, 10, 5])
    np.testing.assert_array_equal(scores[:, -1], [15, -75, 30, 15])
    support = [set(range(300)), set(range(300, 600))]
    docs = [np.array([0]), np.array([300])]
    effect = np.full(len(exposure.COLUMNS), -.004)
    cells = [(i, effect, docs) for i in range(100)]
    _, passed = exposure.summarize(cells, support, draws=32)
    assert passed['priority_pass'] is True
    _, small = exposure.summarize(cells[:-1], support, draws=32)
    assert small['priority_pass'] is None
    _, few_docs = exposure.summarize(cells, [set(range(299)), support[1]], draws=32)
    assert few_docs['priority_pass'] is None
    effect[exposure.COLUMNS.index('qf_minus_df_within_frequency')] = 0.
    _, failed = exposure.summarize(cells, support, draws=32)
    assert failed['priority_pass'] is False
