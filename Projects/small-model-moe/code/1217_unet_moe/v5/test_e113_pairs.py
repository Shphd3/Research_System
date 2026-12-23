import numpy as np

import e113_pairs as pairs


TOKENS = ('Ġmaple', 'Ġcedar', 'Ġbirch', 'Ġriver', 'Ġstone', 'Ġmap', 'le', 'Maple',
          'ĠMap', 'Cedar', '.', 's', 'Ġoak', 'Ġapple', '!', '?', ')', '(', ';', ':', 'ĠMaple')
MAPLE, CEDAR, BIRCH, RIVER, STONE = range(5)


def lexicon_inputs():
    tokenizer = dict(model=dict(type='BPE', vocab={word: i for i, word in enumerate(TOKENS)}),
                     decoder=dict(type='ByteLevel'), added_tokens=[])
    groups = np.full(len(TOKENS), 2)
    groups[RIVER] = groups[STONE] = 1
    return tokenizer, groups


def index_for(n):
    index = np.zeros(n, dtype=[('shard', 'i4'), ('line', 'i4'), ('text', 'S8'), ('tokens', 'S8')])
    index['line'] = np.arange(n)
    index['text'] = [f'text{i}'.encode() for i in range(n)]
    index['tokens'] = [f'tokens{i}'.encode() for i in range(n)]
    return index


def fixture():
    tokenizer, groups = lexicon_inputs()
    rows = np.stack([np.full(16, token, dtype=np.uint16) for token in (10, 14, 15, 16, 18)])
    for i, row in enumerate(rows[:4]):
        row[12] = MAPLE
        row[8 + i % 2] = CEDAR if i % 2 == 0 else BIRCH
        row[6] = RIVER if i % 2 == 0 else STONE
    parent = np.array([[7, 10, CEDAR, 10, CEDAR, 10],
                       [8, 6, 10, BIRCH, 10, 10]], dtype=np.uint16)
    return tokenizer, groups, parent, rows, index_for(len(rows))


def test_document_frequency_is_case_folded_subtoken_aware_and_binary():
    lexicon = pairs.Lexicon(*lexicon_inputs())
    rows = np.array([[7, 10, CEDAR, 10, MAPLE, 10],
                     [8, 6, 10, 9, 10, 10],
                     [MAPLE, 11, 10, CEDAR, 10, 10],
                     [5, 6, 10, CEDAR, 10, 10]], dtype=np.uint16)
    counts = pairs.document_cooccurrence(np.tile(rows, (100, 1)), lexicon)
    assert counts.dtype == np.int32
    assert counts[MAPLE, CEDAR] == counts[CEDAR, MAPLE] == 300
    assert counts[MAPLE, MAPLE] == 300 and counts[CEDAR, CEDAR] == 400
    _, _, complete = lexicon.document(rows[2])
    assert MAPLE not in complete.values()
    assert complete[3] == CEDAR


def test_build_matches_contexts_and_changes_only_the_recorded_tokens():
    tokenizer, groups, parent, rows, index = fixture()
    output, evidence, audit = pairs.build(tokenizer, groups, parent, rows, index,
                                         spans=((0, 2), (2, 4), (4, 5)), width=12, distances=(2, 6), limit=1)
    np.testing.assert_array_equal(evidence['y'], [MAPLE])
    np.testing.assert_array_equal(output['cues'], [[CEDAR, BIRCH]])
    np.testing.assert_array_equal(output['source_row'], [[[0, 1], [2, 3]]])
    np.testing.assert_array_equal(output['cue_distance'], [[[4, 3], [4, 3]]])
    np.testing.assert_array_equal(output['parent_pair_docs'], [[1, 1]])
    np.testing.assert_array_equal(output['continuation_pair_docs'], [[0, 0]])
    assert audit['parent_documents'] == 2 and audit['continuation_documents'] == 1
    assert audit['join']['witness_keys'] == 2 and audit['selection']['shortfall'] == 0
    base = output['prefixes'][0, 1]
    np.testing.assert_array_equal(np.nonzero(output['b_target_swap'][0] != base)[1], [8, 9])
    np.testing.assert_array_equal(output['b_target_swap'][0, [0, 1], [8, 9]], [BIRCH, CEDAR])
    assert output['b_unrelated_valid'][0]
    np.testing.assert_array_equal(output['b_unrelated_offset'][0], [6, 6])
    np.testing.assert_array_equal(np.nonzero(output['b_unrelated_swap'][0] != base)[1], [6, 6])
    np.testing.assert_array_equal(output['b_unrelated_swap'][0, :, 6], [STONE, RIVER])
    np.testing.assert_array_equal(base, rows[2:4, :12])


def test_scan_filters_previous_word_repeated_cue_and_c_exposure():
    tokenizer, groups, parent_rows, rows, _ = fixture()
    lexicon = pairs.Lexicon(tokenizer, groups)
    extra = np.stack([rows[0].copy() for _ in range(4)])
    extra[1, 0] = 7
    extra[2, 1:3] = (8, 6)
    extra[3, 3] = CEDAR
    parent = pairs.document_cooccurrence(parent_rows, lexicon)
    empty = pairs.document_cooccurrence(rows[4:], lexicon)
    hits, audit = pairs.scan(extra, (0, 4), lexicon, parent, empty, width=12, distances=(2, 6))
    assert hits[MAPLE, CEDAR] == [pairs.Hit(0, 12, 8)]
    assert audit['complete_target_sites'] == 4 and audit['novel_target_sites'] == 2
    exposed = pairs.document_cooccurrence(extra[:1], lexicon)
    controlled, audit = pairs.scan(extra, (0, 4), lexicon, parent, exposed, width=12, distances=(2, 6))
    assert not controlled and audit['parent_control_sites'] == 1


def test_witness_skips_equal_last_token_and_shared_five_gram():
    _, _, _, rows, _ = fixture()
    base = rows[0].copy()
    same_last = rows[2].copy()
    same_last[11] = base[11]
    shared = rows[2].copy()
    shared[:5] = base[:5]
    panel = np.stack([base, same_last, shared, rows[2]])
    key = MAPLE, CEDAR
    a = {key: [pairs.Hit(0, 12, 8)]}
    b = {key: [pairs.Hit(i, 12, 8) for i in (3, 2, 1)]}
    result, _ = pairs.first_witnesses(panel, a, b, 12)
    assert result[MAPLE][CEDAR][1].row == 3


def test_sampling_deduplicates_each_document_key_and_caps_cues():
    rows = np.arange(24, dtype=np.uint16).reshape(24, 1)
    index = index_for(len(rows))
    candidates = []
    for i in range(6):
        hits = tuple(pairs.Hit(4 * i + j, 0, 0) for j in range(4))
        cues = (CEDAR, BIRCH + 10 * i) if i < 4 else (80 + i, 90 + i)
        candidates.append(pairs.Group(i + 100, cues, hits[:2], hits[2:], 0))
    index['text'][20] = index['text'][16]
    index['tokens'][21] = index['tokens'][17]
    index['line'][22] = index['line'][18]
    first, audit = pairs.select_groups(candidates, rows, index, limit=6)
    second, _ = pairs.select_groups(candidates, rows, index, limit=6)
    assert first == second
    assert sum(CEDAR in group.cues for group in first) == 2
    assert sum(group.y >= 104 for group in first) == 1
    assert audit['cue_limit'] == 2 and audit['document_conflict'] == 1 and audit['shortfall'] == 3
    orientation = pairs.arm_contexts(20)
    np.testing.assert_array_equal(orientation[:, 0], np.random.default_rng(1132027).integers(0, 2, size=20))
    np.testing.assert_array_equal(orientation[:, 0] + orientation[:, 1], np.ones(20))


def test_unrelated_control_retains_groups_without_a_valid_exchange():
    tokenizer, groups, parent, rows, index = fixture()
    rows[2, 6] = rows[2, 0]
    output, _, audit = pairs.build(tokenizer, groups, parent, rows, index,
                                   spans=((0, 2), (2, 4), (4, 5)), width=12, distances=(2, 6), limit=2)
    assert audit['selection']['selected'] == 1 and audit['selection']['shortfall'] == 1
    assert not output['b_unrelated_valid'][0]
    np.testing.assert_array_equal(output['b_unrelated_offset'], [[-1, -1]])
    np.testing.assert_array_equal(output['b_unrelated_swap'], output['prefixes'][:, 1])
