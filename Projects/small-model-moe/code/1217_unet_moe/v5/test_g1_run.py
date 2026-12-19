import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

import g1_run as run


def config(**overrides):
    return dict(dict(arm='e3a', start=4, episodes=6, batch=2, k=2, layer=1, lr=.006, seed=181201), **overrides)


def test_assignment_uses_one_permutation_per_triplet_and_contiguous_a_c_b():
    cfg = config()
    run.validate(cfg)
    rows, experts = run.assignments(cfg)
    np.testing.assert_array_equal(np.sort(experts.reshape(-1, 3), axis=1), [[1, 2, 3], [1, 2, 3]])
    np.testing.assert_array_equal(rows[0], [[4, 5], [6, 7], [8, 9], [10, 11]])
    np.testing.assert_array_equal(rows.ravel(), np.arange(4, 52))
    np.testing.assert_array_equal(run.assignments(config(start=8))[1], experts)


def test_disjoint_documents_rejects_row_and_identity_overlap(monkeypatch):
    monkeypatch.setattr(run.sae, 'EXTRA_TRAIN', (4, 24))
    words = np.arange(30 * 3, dtype=np.uint16).reshape(30, 3)
    index = np.zeros(30, dtype=[('text', 'i8'), ('tokens', 'i8'), ('shard', 'i8'), ('line', 'i8')])
    for name in ('text', 'tokens', 'line'):
        index[name] = np.arange(30)
    source = dict(train=dict(span=[12, 16]), test=dict(span=[24, 26]))
    rows = np.arange(4, 12).reshape(1, 4, 2)
    assert run.verify_documents(words, index, rows, source)['g1']['retained'] == 8
    with pytest.raises(AssertionError, match='overlap'):
        run.verify_documents(words, index, rows + 1, source)
    for field in ('text', 'tokens', 'line'):
        duplicate = index.copy()
        duplicate[field][5] = duplicate[field][13]
        with pytest.raises(AssertionError):
            run.verify_documents(words, duplicate, rows, source)
    words[11] = words[4]
    with pytest.raises(AssertionError):
        run.verify_documents(words, index, rows, source)


def test_contrast_signs_and_late_reference():
    record = {'empty_a': np.array(False)}
    for stage, values in dict(immediate=(5., 4., 3.), fixed=(4., 3.5, 2.), free=(6., 5., 4.),
                              late=(4., 3., 3.5)).items():
        for key, value in zip(run.STAGES[stage], values, strict=True):
            record[key] = np.array([[value, 100.]])
    row = run.contrasts(record, np.array([[True, False]]))
    assert row['immediate_private_improvement'] == 2. and row['immediate_shared_improvement'] == 1.
    assert row['fixed_G_minus_immediate_G'] == .5 and row['free_G_minus_immediate_G'] == 0.
    assert row['late_private_improvement'] == .5 and row['late_G_minus_immediate_G'] == -1.5
    assert all(value is None for value in run.contrasts(record, np.zeros((1, 2), dtype=bool)).values())


def test_resume_receipt_checks_digest_and_episode_binding(tmp_path):
    u = SimpleNamespace(sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    expected = dict(episode=np.asarray(0), expert=np.asarray(1), b_mask_all=np.ones((1, 2), dtype=bool))
    record = dict(expected, binding=np.asarray('recipe-binding'), wall_seconds=np.asarray(.01),
                  empty_a=np.asarray(True), a_routes=np.zeros((1, 2), dtype=np.int64),
                  a_selected=np.asarray(0), a_share=np.asarray(0.), a_forwards=np.asarray(1), a_backwards=np.asarray(0))
    path, digest = run.commit_episode(tmp_path, u, record)
    restored, restored_digest = run.read_episode(path, u, expected, 'recipe-binding', 8)
    assert restored_digest == digest and bool(restored['empty_a'])
    with pytest.raises(AssertionError):
        run.read_episode(path, u, expected, 'other-recipe', 8)
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(AssertionError):
        run.read_episode(path, u, expected, 'recipe-binding', 8)
