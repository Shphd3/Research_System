import numpy as np
import pytest

import e115_prepare as prepare
from test_e115_pairs import CED, DOT, SPANS, WIDTH, fixture


def sample():
    tokenizer, groups, parent, rows, index = fixture()
    lexicon = prepare.pairs.Lexicon(tokenizer, groups)
    panel, evidence, _ = prepare.pairs.build(tokenizer, groups, parent, rows, index,
                                             spans=SPANS, width=WIDTH, limit=1)
    prefixes, panel['pre_cue_token'] = prepare.audit_sites(panel, rows, index, lexicon, spans=SPANS, width=WIDTH)
    _, evidence['pre_cue_token'] = prepare.audit_sites(evidence, rows, index, lexicon, spans=SPANS, width=WIDTH)
    return panel, evidence, prefixes, parent, rows, index, lexicon


def test_site_and_cross_audit_reject_changed_cue_or_earlier_prefix():
    panel, _, prefixes, _, rows, index, lexicon = sample()
    prepare.audit_cross(panel, prefixes, rows, index)
    changed = dict(panel, b_cross=panel['b_cross'].copy())
    changed['b_cross'][0, 0, 0] = CED
    with pytest.raises(AssertionError):
        prepare.audit_cross(changed, prefixes, rows, index)
    changed_rows = rows.copy()
    changed_rows[2, 9] = DOT
    with pytest.raises(AssertionError):
        prepare.audit_sites(panel, changed_rows, index, lexicon, spans=SPANS, width=WIDTH)
    assert prepare.distributions(panel)['pre_cue_token']['denominator'] == 4
    assert prepare.distributions(panel)['same_last_bpe'] == dict(groups=1, same=1, fraction=1.)


def test_exposure_readback_distinguishes_adjacency_and_document_counts():
    panel, evidence, _, parent, rows, _, lexicon = sample()
    prepare.audit_exposure(panel, evidence, parent, rows[4:5], lexicon)
    np.testing.assert_array_equal(panel['continuation_adjacent_docs'], [[0, 0]])
    np.testing.assert_array_equal(panel['continuation_together_docs'], [[1, 0]])
    altered = dict(evidence, continuation_together_docs=np.zeros((1, 2), dtype=np.int32))
    with pytest.raises(AssertionError):
        prepare.audit_exposure(dict(panel, continuation_together_docs=altered['continuation_together_docs']),
                               altered, parent, rows[4:5], lexicon)


def test_sealed_reader_checks_kind_arrays_and_integrity(tmp_path):
    panel, evidence, _, _, _, _, _ = sample()
    out = tmp_path / 'e115'
    prepare.write_outputs(out, panel, evidence, dict(sources={}, group_count=1))
    read, all_candidates, summary = prepare.open_prepared(out)
    for original, reopened in ((panel, read), (evidence, all_candidates)):
        assert original.keys() == reopened.keys()
        for name in original:
            np.testing.assert_array_equal(original[name], reopened[name])
    assert summary['schema']['pairs']['b_cross']['axes'] == ['group', 'context', 'position']
    assert prepare.u.read(out / 'manifest.json')['kind'] == 'v5_e115_prepare'
    assert (out / 'src' / 'test_e115_prepare.py').is_file()
    with pytest.raises(FileExistsError):
        prepare.write_outputs(out, panel, evidence, dict(sources={}))
    (out / 'pairs.npz').write_bytes(b'changed')
    with pytest.raises(AssertionError):
        prepare.open_prepared(out)
