from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import qk_route_audit as audit


def test_one_to_one_and_independent_assignments_expose_shared_branch():
    losses = np.array([[10., 0., 0., 0.], [0., 1., 2., 4.],
                       [0., 1., 8., 8.], [0., 6., 4., 2.]])
    assert audit.fit_assignment(losses) == ((0, 2, 1, 3), (0, 1, 1, 3))
    assert audit.fit_assignment(np.zeros((4, 4))) == ((0, 1, 2, 3), (0, 1, 1, 1))


def test_frozen_routes_ignore_held_outcomes_and_cycle_keeps_public():
    bijective, independent = audit.fit_assignment(np.eye(4) * -1)
    native = np.arange(4)
    held = np.tile([0., 3., 2., 1.], (4, 1))
    selected = audit.route_policies(native, held, bijective, independent, 1)
    np.testing.assert_array_equal(selected['bijective'], np.ones(4))
    np.testing.assert_array_equal(selected['independent'], np.ones(4))
    np.testing.assert_array_equal(selected['cycle'], [0, 2, 3, 1])
    np.testing.assert_array_equal(selected['clairvoyant'], np.zeros(4))
    changed = audit.route_policies(native, held[:, ::-1], bijective, independent, 1)
    for key in ('native', 'cycle', 'public', 'bijective', 'independent'):
        np.testing.assert_array_equal(changed[key], selected[key])
    np.testing.assert_array_equal(changed['clairvoyant'], np.full(4, 3))
    public = audit.route_policies(native, held, bijective, independent, 0)
    for key in ('bijective', 'independent', 'public'):
        np.testing.assert_array_equal(public[key], np.zeros(4))


def test_accuracy_nll_and_attention_match_archived_coordinate():
    scores = np.zeros((2, 16))
    scores[0, 3] = 2.
    scores[1, 4] = 3.
    clean = np.asarray([3, 5])
    position = np.asarray([2, 1])
    attention = np.asarray([[.1, .1, .7, .1], [.1, .3, .5, .1]])
    result = audit.reduce_metrics(audit.observation(scores, attention, clean, position))
    assert result['accuracy'] == result['attn_acc'] == .5
    assert result['attn_mass'] == (.7 + .3) / 2
    np.testing.assert_allclose(result['nll'], audit.data.expected_nll(scores, clean).mean())
    assert result['risk'] == result['nll'] - audit.report.ENTROPY
    archived = {key: str(value) for key, value in result.items()}
    audit.check_archived(archived, result)
    with pytest.raises(AssertionError):
        audit.check_archived(dict(archived, accuracy='1.0'), result)


def test_argmax_near_ties_and_wrong_branch():
    hard = np.asarray([[1., 1.], [1., 0.]])
    full = np.asarray([[1., 1. + 1e-6], [1., 0.]])
    assert audit.check_selected(full, hard) == 1
    with pytest.raises(AssertionError):
        audit.check_selected(full[:, ::-1], hard)


def test_exact_index_rejects_missing_or_duplicate_primary_rows():
    expected = {(1, 'qonly'), (2, 'qonly')}
    key = lambda row: (row['world'], row['arm'])
    rows = [dict(world=i, arm='qonly') for i in (1, 2)]
    assert audit.index_rows(rows, key, expected).keys() == expected
    with pytest.raises(AssertionError):
        audit.index_rows(rows[:1], key, expected)
    with pytest.raises(AssertionError):
        audit.index_rows([*rows, rows[0]], key, expected)


def test_analysis_archive_accepts_idless_bundle_and_checks_hashes(tmp_path):
    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def check_files(root, files):
        for name, expected in files.items():
            assert sha(root / name) == expected

    u = SimpleNamespace(ROOT=tmp_path, sha=sha, read=lambda path: json.loads(path.read_text()),
                        check_files=check_files, registry_id=lambda name: 'um1217_' + name.replace('/', '_'))
    tag = 'q24dwbase'
    root = tmp_path / 'analysis' / tag
    root.mkdir(parents=True)
    member = root / 'runs.csv'
    member.write_text('world\n173501\n')
    files = {'runs.csv': sha(member)}
    payload = dict(kind='v5_qk_aggregate', config=dict(name=tag), inputs={}, sources={},
                   access_sha256='receipt', worlds=[173501], settings={}, files=files)
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(payload))
    archive = audit.AnalysisArchive(u, tag)
    assert archive.file('runs.csv') == member
    assert archive.finish() == dict(path=str(manifest), sha256=sha(manifest), files=files)

    member.write_text('world\n173502\n')
    with pytest.raises(AssertionError):
        audit.AnalysisArchive(u, tag).file('runs.csv')
    with pytest.raises(AssertionError):
        archive.finish()
    member.write_text('world\n173501\n')
    manifest.write_text(json.dumps(payload) + '\n')
    with pytest.raises(AssertionError):
        archive.finish()

    for bad in (dict(config=dict(name='another_run')), dict(id='wrong_id'), dict(kind='v5_qk_run')):
        manifest.write_text(json.dumps(dict(payload, **bad)))
        with pytest.raises(AssertionError):
            audit.AnalysisArchive(u, tag)
    with pytest.raises(AssertionError):
        audit.AnalysisArchive(u, '../q24dwbase')
    manifest.write_text(json.dumps(dict(payload, id=u.registry_id('analysis/' + tag))))
    assert audit.AnalysisArchive(u, tag).finish()['sha256'] == sha(manifest)
