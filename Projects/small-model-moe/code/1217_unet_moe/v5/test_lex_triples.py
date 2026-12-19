import numpy as np
import pytest

import lex_triples as lex
from test_lex_pairs import indexes


def documents(targets):
    words = np.full((3 * len(targets), 257), 9, dtype=np.uint16)
    for group, y in enumerate(targets):
        a, b, c = words[3 * group:3 * group + 3]
        a[2] = b[2] = c[2] = 1
        b[0] = c[3] = y
        for kind, row in enumerate((a, b, c)):
            pos = 16 + kind
            row[pos:pos + 2] = [1, y]
            row[230] = y  # This occurrence is outside the selected prefix.
    groups = np.full(lex.VOCAB, 2, dtype=np.uint8)
    groups[1] = 0
    return words, groups


def test_prefix_boundary_and_exact_predecessor():
    words, groups = documents([30])
    words = np.concatenate((words, words[1:2], words[2:3]))
    words[3, 5] = 30  # This row has two earlier occurrences of y.
    words[4, 5] = 1   # This row has two earlier occurrences of x.
    pos = np.array([16, 17, 18, 17, 18])
    actual = lex.prefix_counts(words, pos, np.ones(5), np.full(5, 30))
    np.testing.assert_array_equal(actual, [[1, 1, 1, 1, 2], [0, 1, 1, 2, 1],
                                          [0, 0, 1, 0, 1], [-1, 0, 3, 5, 3]])
    records = lex.candidate_records(words, np.arange(5), groups, 60)
    cells = lex.candidate_cells(records, np.zeros(lex.VOCAB, dtype=int))
    assert cells['y'].tolist() == [30]
    options = lex.cell_options(records, cells, 0)
    np.testing.assert_array_equal(np.concatenate(options) >> 8, [0, 1, 2])


def test_global_unique_targets_disjoint_splits_and_shortfall():
    words, groups = documents([30, 31, 32, 33])
    index, counts = indexes(len(words)), np.arange(lex.VOCAB)
    assignment = np.zeros(lex.VOCAB, dtype=np.int64)
    lines = np.arange(len(words))
    excluded = np.array([9])
    records = lex.candidate_records(words, lines[~np.isin(lines, excluded)], groups, 60)
    cells = lex.candidate_cells(records, assignment)
    picked, audit = lex.sample_triples(records, cells, 1, 1, len(words), np.random.default_rng(2))
    again, _ = lex.sample_triples(records, cells, 1, 1, len(words), np.random.default_rng(2))
    np.testing.assert_array_equal(picked, again)
    assert audit['candidate_targets'] == audit['selected'] == [3]
    splits = lex.make_splits(picked, words, index, groups, counts, 60)
    args = (words, index, groups, counts, lines, excluded, assignment, 1, 1, 60)
    lex.verify_samples(splits, *args)
    assert {data['target'][0] for data in splits.values()} == {30, 31, 32}
    assert len({line for data in splits.values() for line in data['line']}) == 9
    assert lex.distance_audit(splits, 1, 1)['fit']['mean_B_minus_C'] == [2.0]
    for key, message in [('kind', 'fit.kind'), ('nx', 'fit.nx'), ('ny', 'fit.ny'),
                         ('nxy', 'fit.nxy'), ('previous_y', 'fit.previous_y')]:
        bad = {name: {k: v.copy() for k, v in data.items()} for name, data in splits.items()}
        bad['fit'][key][0] += 1
        with pytest.raises(AssertionError, match=message):
            lex.verify_samples(bad, *args)
    bad = dict(splits, source=splits['fit'])
    with pytest.raises(AssertionError, match='document reused'):
        lex.verify_samples(bad, *args)
    bad = dict(splits, fit=dict(splits['fit'], line=np.array([9, *splits['fit']['line'][1:]])))
    with pytest.raises(AssertionError, match='T2 document reused'):
        lex.verify_samples(bad, *args)
    with pytest.raises(lex.SupportError) as failure:
        lex.sample_triples(records, cells, 1, 2, len(words), np.random.default_rng(2))
    assert failure.value.audit['shortfall'] == [3]


def test_minimum_position_range_uses_all_three_supports():
    options = tuple((np.array(ids) << 8) | positions for ids, positions in
                    (([0, 1], [16, 40]), ([2, 3], [19, 41]), ([4, 5], [22, 39])))
    selected, spread = lex.closest(options, np.random.default_rng(4))
    np.testing.assert_array_equal(selected & 255, [40, 41, 39])
    assert spread == 2


def test_dedup_keeps_the_first_eligible_document_by_all_four_identities():
    words = np.arange(8 * 257, dtype=np.uint16).reshape(8, 257)
    index = indexes(len(words))
    index['text'][1] = index['text'][0]
    index['tokens'][2] = index['tokens'][0]
    index['line'][3] = index['line'][0]
    words[4] = words[0]
    words[6] = words[5]
    lines, audit = lex.deduplicated_lines(words, index, start=1, stop=8)
    np.testing.assert_array_equal(lines, [5, 7])
    assert audit['train_overlap'] == 4 and audit['retained'] == 2
    assert audit['matches'] == dict(text=1, tokens=1, shard_line=1, row=2)
