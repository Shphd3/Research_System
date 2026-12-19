from pathlib import Path

import numpy as np
import pytest

import lex_pairs as lex

INDEX = np.dtype([('shard', 'i8'), ('line', 'i8'), ('text', 'V32'), ('tokens', 'V32')])
SOURCE = Path(lex.__file__).with_name('sae_collect.py')


def indexes(n):
    index = np.empty(n, dtype=INDEX)
    for i in range(n):
        index[i] = (0, i, i.to_bytes(32, 'little'), (i + n).to_bytes(32, 'little'))
    return index


def test_deduplication_checks_training_and_internal_identities():
    train = np.arange(8 * 257, dtype=np.uint16).reshape(8, 257)
    index = indexes(8)
    index[1]['text'] = index[0]['text']
    index[2]['tokens'] = index[0]['tokens']
    index[3]['line'] = index[0]['line']
    train[4] = train[0]
    train[6] = train[5]
    lines, audit = lex.eligible_lines(train, index, SOURCE, start=1, stop=8)
    np.testing.assert_array_equal(lines, [5, 7])
    assert audit['retained'] == 2 and audit['train_overlap'] == 4
    assert audit['matches'] == dict(text=1, tokens=1, shard_line=1, row=2)


def test_prefix_membership_excludes_target_and_future_positions():
    words = np.zeros((3, 257), dtype=np.uint16)
    words[:, 17] = 7
    words[0, 18] = words[1, 15] = words[2, 16] = 7
    np.testing.assert_array_equal(lex._position_seen(words, np.full(3, 16), np.full(3, 7)),
                                  [False, True, True])


def fixture():
    assignment = lex.token_blocks(2, np.random.default_rng(1))
    x0, x1 = [np.flatnonzero(assignment == block)[0] for block in (0, 1)]
    group = np.full(lex.VOCAB, 2, dtype=np.uint8)
    group[[x0, x1]] = [0, 1]
    y0, y1 = [token for token in range(100, 120) if token not in (x0, x1)][:2]
    unused = next(token for token in range(150, 170) if token not in (x0, x1))
    rows = np.full((12, 257), unused, dtype=np.uint16)
    for block, (x, y) in enumerate(((x0, y0), (x1, y1))):
        for rep in (0, 1):
            for k in range(3):
                row = 6 * block + 3 * rep + k
                pos = 16 + 2 * k + rep
                rows[row, pos:pos + 2] = [x, y]
                if rep:
                    rows[row, 0] = y
    return rows, indexes(len(rows)), group, np.arange(lex.VOCAB), assignment


def test_sampling_is_reproducible_and_verify_rejects_leakage_and_forged_fields():
    rows, index, groups, counts, assignment = fixture()
    lines = np.arange(len(rows))
    records = lex.candidate_records(rows, lines, groups, 60, batch=4)
    cells = lex.candidate_cells(records, assignment)
    first, audit = lex.sample_sextuples(records, cells, 2, 1, len(rows), np.random.default_rng(8))
    second, _ = lex.sample_sextuples(records, cells, 2, 1, len(rows), np.random.default_rng(8))
    np.testing.assert_array_equal(first, second)
    assert audit['candidate_cells'] == [1, 1] and audit['selected'] == [1, 1]
    splits = lex.make_splits(first, rows, index, groups, counts, 60)
    args = (rows, index, groups, counts, lines, assignment, 2, 1, 60)
    lex.verify_samples(splits, *args)
    assert set(splits['fit']['token']).isdisjoint(set(splits['fit']['target']))
    assert (assignment[splits['fit']['token']] == splits['fit']['block']).all()
    np.testing.assert_array_equal(splits['target']['repeated'], [False, True, False, True])
    bad = {name: {key: value.copy() for key, value in split.items()} for name, split in splits.items()}
    bad['target']['line'][0] = bad['fit']['line'][0]
    with pytest.raises(AssertionError, match='document reused'):
        lex.verify_samples(bad, *args)
    bad['target']['line'][0] = splits['target']['line'][0]
    bad['target']['target'][0] = bad['target']['token'][0]
    with pytest.raises(AssertionError, match='target.target'):
        lex.verify_samples(bad, *args)
    bad['target']['target'][0] = splits['target']['target'][0]
    bad['target']['block'][0] = 1
    with pytest.raises(AssertionError, match='target.block'):
        lex.verify_samples(bad, *args)
    with pytest.raises(lex.SupportError) as error:
        lex.sample_sextuples(records, cells, 2, 2, len(rows), np.random.default_rng(8))
    assert error.value.audit['shortfall'] == [1, 1]


def test_shared_document_support_is_not_counted_twice():
    first = (np.array([0, 1, 2, 3]) << 8) | 20
    repeat = (np.array([1, 2, 3, 4]) << 8) | 21
    used = np.zeros(6, dtype=bool)
    assert lex._choose_documents(first, repeat, used, np.random.default_rng(1)) is None
    repeat = np.r_[repeat, (5 << 8) | 22]
    picked = lex._choose_documents(first, repeat, used, np.random.default_rng(1))
    assert np.unique(picked >> 8).size == 6


def test_position_bin_can_change_support_without_changing_repeat_definition():
    rows, _, groups, _, assignment = fixture()
    x, y = rows[3, 17:19]
    for k in range(3, 6):
        rows[k, 17 + 2 * (k - 3):19 + 2 * (k - 3)] = 200
        rows[k, 80:82] = [x, y]
    lines = np.arange(len(rows))
    narrow = lex.candidate_cells(lex.candidate_records(rows, lines, groups, 60), assignment)
    wide = lex.candidate_cells(lex.candidate_records(rows, lines, groups, 120), assignment)
    assert len(narrow['x']) == 1 and len(wide['x']) == 2
