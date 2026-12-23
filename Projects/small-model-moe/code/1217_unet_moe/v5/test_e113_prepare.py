import numpy as np
import pytest

import e113_prepare as prepare
from test_e113_pairs import BIRCH, CEDAR, MAPLE, fixture


SPANS = ((0, 2), (2, 4), (4, 5))
DISTANCES = (2, 6)
OAK, APPLE = 12, 13


def indices():
    values = np.zeros(8, dtype=prepare.INDEX_DTYPE)
    values['line'] = np.arange(8)
    for i in range(len(values)):
        values['text'][i] = np.void(bytes([i]) * 32)
        values['tokens'][i] = np.void(bytes([i + 1]) * 32)
    return values


@pytest.mark.parametrize('key', ['line', 'text', 'tokens'])
def test_split_isolation_rejects_each_identity_independently(key):
    values = indices()
    splits = dict(zip(('parent', 'A', 'B', 'C'), np.split(values, 4), strict=True))
    assert len(prepare.split_isolation(splits)) == 6
    values[key][7] = values[key][0]
    with pytest.raises(AssertionError, match='parent_vs_C'):
        prepare.split_isolation(splits)


def build_panel():
    tokenizer, groups, parent, rows, index = fixture()
    rows[2, 6] = OAK
    rows[3, 7] = APPLE
    panel, evidence, _ = prepare.pairs.build(tokenizer, groups, parent, rows, index,
                                            spans=SPANS, width=12, distances=DISTANCES, limit=1)
    return panel, evidence, rows, prepare.pairs.Lexicon(tokenizer, groups)


def test_matched_control_preserves_training_and_changes_one_b_position():
    panel, _, rows, lexicon = build_panel()
    before = panel['prefixes'].copy()
    partial = prepare.audit_positions(panel, rows, lexicon, spans=SPANS, width=12, distances=DISTANCES)
    assert not partial.any()
    np.testing.assert_array_equal(rows[panel['source_row'], panel['target_pos']], np.full((1, 2, 2), MAPLE))
    panel.update(prepare.matched_controls(panel, rows, lexicon, distances=DISTANCES))
    np.testing.assert_array_equal(panel['b_matched_valid'], [True])
    np.testing.assert_array_equal(panel['b_matched_word_ids'], [[OAK, APPLE]])
    np.testing.assert_array_equal(panel['b_matched_offset'], [[6, 7]])
    np.testing.assert_array_equal(panel['b_matched_distance_delta'], [[2, 2]])
    np.testing.assert_array_equal(panel['b_matched_swap'][0, [0, 1], [6, 7]], [APPLE, OAK])
    assert prepare.control_counts(panel)['matched'] == dict(groups=1, valid_groups=1, changed_positions=2)
    np.testing.assert_array_equal(panel['prefixes'], before)
    wrong = dict(panel, cue_pos=panel['cue_pos'] - 1)
    with pytest.raises(AssertionError):
        prepare.audit_positions(wrong, rows, lexicon, spans=SPANS, width=12, distances=DISTANCES)


def test_matching_excludes_answer_and_both_cues_and_prefers_closest():
    panel, _, rows, lexicon = build_panel()
    rows[2, 7] = MAPLE
    rows[3, 8] = CEDAR
    rows[3, 10] = BIRCH
    result = prepare.matched_controls(panel, rows, lexicon, distances=DISTANCES)
    np.testing.assert_array_equal(result['b_matched_word_ids'], [[OAK, APPLE]])
    rows[2, 10] = APPLE
    rows[3, 10] = OAK
    result = prepare.matched_controls(panel, rows, lexicon, distances=DISTANCES)
    np.testing.assert_array_equal(result['b_matched_offset'], [[10, 10]])
    np.testing.assert_array_equal(result['b_matched_word_ids'], [[APPLE, OAK]])
    rows[2, 6] = rows[2, 10] = MAPLE
    result = prepare.matched_controls(panel, rows, lexicon, distances=DISTANCES)
    assert not result['b_matched_valid'][0]
    np.testing.assert_array_equal(result['b_matched_offset'], [[-1, -1]])
    np.testing.assert_array_equal(result['b_matched_swap'], panel['prefixes'][:, 1])


def test_sealed_tables_round_trip_and_reject_corruption(tmp_path):
    panel, evidence, rows, lexicon = build_panel()
    panel.update(prepare.matched_controls(panel, rows, lexicon, distances=DISTANCES))
    out = tmp_path / 'sealed'
    prepare.write_outputs(out, panel, evidence, dict(sources={}, controls=prepare.control_counts(panel)))
    actual, all_candidates, summary = prepare.open_prepared(out)
    for expected, restored in ((panel, actual), (evidence, all_candidates)):
        assert restored.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(restored[key], expected[key])
    assert summary['controls']['matched']['valid_groups'] == 1
    assert (out / 'src' / 'test_e113_prepare.py').is_file()
    with pytest.raises(FileExistsError):
        prepare.write_outputs(out, panel, evidence, dict(sources={}))
    (out / 'evidence.npz').write_bytes(b'damaged')
    with pytest.raises(AssertionError):
        prepare.open_prepared(out)
