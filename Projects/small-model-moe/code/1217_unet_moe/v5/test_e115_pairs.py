import numpy as np
import pytest

import e115_pairs as pairs
from test_e113_pairs import index_for


TOKENS = ('Ġmaple', 'Ġced', 'ar', 'Ġpopl', '.', '!', '?', ':', 'ĠMaple', 'ĠCedar', 'Ġ', 'Ċ', 'Ġoak', 's')
Y, CED, AR, POPL, DOT, BANG, QUERY, COLON, UPPER_Y, UPPER_C, SPACE, NEWLINE, OAK, SUFFIX = range(len(TOKENS))
SPANS = ((0, 2), (2, 4), (4, 5))
WIDTH = 10


def fixture():
    tokenizer = dict(model=dict(type='BPE', vocab={piece: i for i, piece in enumerate(TOKENS)}),
                     decoder=dict(type='ByteLevel'), added_tokens=[])
    groups = np.full(len(TOKENS), 2)
    rows = np.asarray([[fill] * 13 for fill in (DOT, BANG, QUERY, COLON, DOT)], dtype=np.uint16)
    for row, cue in zip(rows[:4], (CED, POPL, CED, POPL), strict=True):
        row[8:11] = cue, AR, Y
    rows[4, :4] = Y, DOT, CED, AR
    parent = np.array([[CED, AR, SPACE, NEWLINE, Y, DOT], [POPL, AR, Y, DOT, DOT, DOT]], dtype=np.uint16)
    return tokenizer, groups, parent, rows, index_for(len(rows))


def test_adjacent_multibpe_panel_and_cross_keep_all_other_sites():
    tokenizer, groups, parent, rows, index = fixture()
    panel, evidence, audit = pairs.build(tokenizer, groups, parent, rows, index, spans=SPANS, width=WIDTH, limit=1)
    np.testing.assert_array_equal(panel['y'], [Y])
    np.testing.assert_array_equal(panel['cues'], [[b'cedar', b'poplar']])
    np.testing.assert_array_equal(panel['source_row'], [[[0, 1], [2, 3]]])
    np.testing.assert_array_equal(panel['target_pos'], np.full((1, 2, 2), 10))
    np.testing.assert_array_equal(panel['cue_bpe'], [[[CED, AR, -1, -1], [POPL, AR, -1, -1]]])
    np.testing.assert_array_equal(panel['cue_bpe_width'], [[2, 2]])
    np.testing.assert_array_equal(panel['parent_adjacent_docs'], [[1, 1]])
    np.testing.assert_array_equal(panel['continuation_adjacent_docs'], [[0, 0]])
    np.testing.assert_array_equal(panel['continuation_together_docs'], [[1, 0]])
    base = panel['prefixes'][:, 1]
    assert panel['prefixes'].shape == (1, 2, 2, WIDTH)
    np.testing.assert_array_equal(panel['prefixes'][0, 0], rows[:2, :WIDTH])
    np.testing.assert_array_equal(panel['b_cross'][..., :-2], base[..., :-2])
    np.testing.assert_array_equal(panel['b_cross'][0, :, -2:], base[0, ::-1, -2:])
    np.testing.assert_array_equal(panel['b_cross_offset'], [[8, 8]])
    assert np.all(panel['prefixes'] != Y) and np.all(panel['b_cross'] != Y)
    np.testing.assert_array_equal(evidence['y'], panel['y'])
    assert audit['parent_documents'] == 2 and audit['continuation_documents'] == 1
    assert audit['last_bpe_equal']['selected'] == dict(same=1, groups=1, fraction=1.)
    flip = np.random.default_rng(1132027).integers(0, 2)
    np.testing.assert_array_equal(panel['arm_context'], [[flip, 1 - flip]])


@pytest.mark.parametrize('mutation', ['prior_y', 'prior_cue', 'upper_target', 'two_spaces', 'y_suffix', 'raw_y_fragment'])
def test_complete_lowercase_adjacent_words_and_no_prior_occurrences(mutation):
    tokenizer, groups, _, rows, _ = fixture()
    row = rows[0].copy()
    lexicon = pairs.Lexicon(tokenizer, groups)
    assert list(pairs.occurrences(row, lexicon, WIDTH)) == [((b'cedar', Y), 10, 8)]
    if mutation == 'prior_y':
        row[0] = UPPER_Y
    elif mutation == 'prior_cue':
        row[0] = UPPER_C
    elif mutation == 'upper_target':
        row[10] = UPPER_Y
    elif mutation == 'two_spaces':
        row[7:10] = CED, AR, SPACE
    elif mutation == 'y_suffix':
        row[11] = SUFFIX
    elif mutation == 'raw_y_fragment':
        row[:2] = Y, SUFFIX
    assert list(pairs.occurrences(row, lexicon, WIDTH)) == []


def test_exposure_counts_document_once_and_respects_order_and_separators():
    tokenizer, groups, _, _, _ = fixture()
    lexicon = pairs.Lexicon(tokenizer, groups)
    rows = np.array([[UPPER_C, NEWLINE, SPACE, UPPER_Y, DOT, CED, AR, Y, DOT],
                     [Y, CED, AR, DOT, DOT, DOT, DOT, DOT, DOT],
                     [CED, AR, DOT, Y, DOT, DOT, DOT, DOT, DOT],
                     [POPL, AR, Y, DOT, DOT, DOT, DOT, DOT, DOT]], dtype=np.uint16)
    keys = [(b'cedar', Y)]
    counts = pairs.exposure(rows, lexicon, keys)
    assert counts['adjacent'] == {(b'cedar', Y): 1}
    assert counts['together'] == {(b'cedar', Y): 3}
    assert counts['documents'] == {b'cedar': 3, b'maple': 4}


def test_first_a_is_fixed_and_b_requires_new_context_and_same_tokenization():
    tokenizer, groups, _, rows, _ = fixture()
    vocab = tokenizer['model']['vocab']
    vocab['Ġce'], vocab['dar'] = len(vocab), len(vocab) + 1
    groups = np.r_[groups, 2, 2]
    wrong_bpe, wrong_previous, shared_gram = (rows[2].copy() for _ in range(3))
    wrong_bpe[8:10] = vocab['Ġce'], vocab['dar']
    wrong_previous[7] = rows[0, 7]
    shared_gram[:5] = rows[0, :5]
    words = np.stack((rows[0], rows[2], wrong_bpe, wrong_previous, shared_gram, rows[2]))
    joined, _ = pairs.witnesses(words, (0, 2), (2, 6), pairs.Lexicon(tokenizer, groups), WIDTH)
    assert joined[b'cedar', Y] == (pairs.Hit(0, 10, 8), pairs.Hit(5, 10, 8))


def test_other_cue_and_c_adjacency_each_block_selection():
    tokenizer, groups, parent, rows, index = fixture()
    rows[2, :2] = POPL, AR
    panel, _, audit = pairs.build(tokenizer, groups, parent, rows, index, spans=SPANS, width=WIDTH, limit=1)
    assert len(panel['y']) == 0 and audit['match']['documents_distinct'] == 1
    rows[2, :2] = QUERY
    rows[4, :4] = CED, AR, Y, DOT
    panel, _, audit = pairs.build(tokenizer, groups, parent, rows, index, spans=SPANS, width=WIDTH, limit=1)
    assert len(panel['y']) == 0 and audit['match']['continuation_eligible_keys'] == 1


def test_greedy_cue_cap_and_document_identity_dedup():
    rows = np.arange(24, dtype=np.uint16).reshape(24, 1)
    index = index_for(24)
    groups = []
    for i in range(6):
        sites = tuple(pairs.Hit(4 * i + j, 0, 0) for j in range(4))
        cue0 = b'cedar' if i < 4 else f'independent{i}'.encode()
        groups.append(pairs.Group(i, (cue0, f'cue{i}'.encode()), sites[:2], sites[2:], 0))
    index['tokens'][20] = index['tokens'][16]
    selected, audit = pairs.select_groups(groups, rows, index, limit=6)
    assert audit['cue_limit'] == 2 and audit['document_conflict'] == 1 and audit['selected'] == 3
    assert sum(b'cedar' in group.cues for group in selected) == 2
    assert sum(group.y >= 4 for group in selected) == 1
