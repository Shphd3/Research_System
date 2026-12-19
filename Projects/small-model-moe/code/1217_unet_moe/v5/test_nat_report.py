from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import nat_report as report


def test_weighted_paired_documents_match_manual_draws():
    counts = np.array([[1, 0], [3, 2], [0, 0]])
    a = np.array([[[0, 0]], [[12, 4]], [[0, 0]]], dtype=np.float64)
    b = np.array([[[-4, 0]], [[-24, -6]], [[0, 0]]], dtype=np.float64)
    actual = list(report.bootstrap(np.stack([a, b]), counts, seed=31, draws=75, batch=7))
    indices = np.random.default_rng(31).integers(3, size=(75, 3))
    for j, row in enumerate(actual):
        doc = (a[:, 0, j] + b[:, 0, j]) / 2
        denom = counts[:, j]
        expected = [doc[i].sum() / denom[i].sum() for i in indices if denom[i].sum()]
        assert row['point'] == doc.sum() / denom.sum()
        np.testing.assert_allclose([row['lower'], row['upper']], np.percentile(expected, (2.5, 97.5)))
        assert row['n_models'] == 2 and row['n_models_negative'] == 1
        assert row['valid_draws'] == len(expected) < 75
    assert actual[0]['point'] == -2.
    assert actual[0]['point'] != np.mean([-2., -2. / 1.5])


def test_degenerate_and_empty_bucket():
    counts = np.array([[2, 0], [4, 0]])
    delta = (-.5 * counts)[None, :, None, :]
    scored, empty = report.bootstrap(delta, counts, draws=11, batch=3)
    assert (scored['point'], scored['lower'], scored['upper'], scored['valid_draws']) == (-.5, -.5, -.5, 11)
    assert empty['n'] == empty['valid_draws'] == 0
    assert empty['point'] is empty['lower'] is empty['upper'] is None


def test_milestone_uses_scheduled_points_and_detects_lapse():
    steps = [0, 16, 32, 64, 96, 128, 192]
    means = [1., .98, None, .98, .98, 1., .97]
    got = report.milestone(steps, means, 128, .005)
    assert got == dict(first_step=64, confirm_step=96, qualifying_points=3, eligible_points=5,
                       all_remaining_pass=False)
    means[5] = .98
    assert report.milestone(steps, means, 128, .005)['all_remaining_pass'] is True
    means[4:6] = [None, None]
    got = report.milestone(steps, means, 128, .005)
    assert got['first_step'] is got['confirm_step'] is got['all_remaining_pass'] is None
    assert got['qualifying_points'] == 2 and got['eligible_points'] == 5
    assert report.milestone(steps, [None] * len(steps), 128, .005)['qualifying_points'] == 0


def test_pairing_uses_matching_models_arms_and_timepoints():
    labels = ['a', 'b', 'c']
    pairs = report.comparison_pairs(labels, ['c:b', 'a:c'])
    with pytest.raises(AssertionError):
        report.comparison_pairs(labels, ['a:missing'])
    counts = np.broadcast_to(np.array([[1], [3]]), (2, len(report.BUCKETS)))
    means = np.array([[[8, 5, 6], [8, 4, 2], [8, 3, 4]],
                      [[6, 4, 3], [6, 2, 4], [6, 4, 2]]], dtype=np.float64)
    sums = means[..., None, None] * counts
    rows = report.paired_rows(sums, counts, labels, pairs, [0, 128, 192], 128)
    selected = [row for row in rows if row['bucket'] == 'all']
    assert [(r['treated'], r['base'], r['stage']) for r in selected] == [
        (a, b, stage) for a, b in pairs for stage in report.STAGES]
    assert [r['point'] for r in selected] == [.5, 0., -.5, 1., 1.5, .5]
    assert [r['n_models_negative'] for r in selected] == [1, 1, 1, 0, 0, 0]
    for row in selected:
        np.testing.assert_allclose([row['lower'], row['upper']], row['point'])


def test_recount_rejects_wrong_summary_numerator_and_keeps_empty_bucket():
    loss = np.array([[[1., 4.], [2., 3.]], [[2., 6.], [1., 2.]]], dtype=np.float32)
    mask = np.array([[True, False], [True, True]])
    masks = dict.fromkeys(report.BUCKETS, mask)
    masks['tail_linked'] = np.zeros_like(mask)
    counts = np.stack([m.sum(axis=1) for m in masks.values()], axis=-1)
    sums = report.document_sums(loss, masks)
    steps = [0, 1]
    identity = dict(model='toy', lm='toy_lm', arm='a')
    exposures = np.zeros((2, len(report.EXPOSURES)), dtype=int)
    clocks = np.zeros((2, 2))
    records = {}
    for step, numerator in enumerate((6., 5.)):
        for bucket in report.BUCKETS:
            empty = bucket == 'tail_linked'
            records['a', step, bucket] = dict(n='0' if empty else '3', nll_sum='0' if empty else str(numerator),
                                             nll='' if empty else str(numerator / 3), optimizer_seconds='0',
                                             wall_seconds='0', **{key + '_total': '0' for key in report.EXPOSURES})
    rows = list(report.arm_metrics(identity, steps, 1, sums, counts, dict(records), exposures, clocks))
    assert next(row for row in rows if row['bucket'] == 'tail_linked')['nll'] is None
    point, = (row for row in rows if row['bucket'] == 'all' and row['step'] == 1)
    assert point['n'] == 3 and point['nll_sum'] == 5.
    assert point['delta_from_step0'] == -1. / 3 and point['delta_from_mix'] == 0.
    records['a', 0, 'all']['nll_sum'] = '7'
    with pytest.raises(AssertionError):
        list(report.arm_metrics(identity, steps, 1, sums, counts, records, exposures, clocks))


def test_verify_upstream_unions_model_files_under_one_manifest(tmp_path):
    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    checked_batches = []

    def check_files(root, records):
        checked_batches.append(dict(records))
        for name, digest in records.items():
            assert sha(root / name) == digest, 'disk hash differs'

    u = SimpleNamespace(sha=sha, read=lambda path: json.loads(path.read_text()), check_files=check_files)
    files = {}
    for name in ('first.pt', 'second.pt', 'third.pt'):
        path = tmp_path / name
        path.write_text(name)
        files[name] = sha(path)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(files=files)))
    location = str(tmp_path)
    first = dict(manifest_sha256=sha(manifest), files={'first.pt': files['first.pt']})
    second = dict(first, files={'second.pt': files['second.pt']})
    checked = {}
    report.verify_upstream(u, {location: first}, checked)
    report.verify_upstream(u, {location: second}, checked)
    union = {'first.pt': files['first.pt'], 'second.pt': files['second.pt']}
    assert checked[location] == dict(first, files=union)
    assert checked_batches == [first['files'], second['files']]
    assert first['files'] == {'first.pt': files['first.pt']}
    assert second['files'] == {'second.pt': files['second.pt']}

    for invalid, error in (
        (dict(second, files={'first.pt': files['second.pt']}), 'conflicting file hashes'),
        (dict(second, manifest_sha256=files['third.pt']), 'manifest identity or schema differs'),
        (dict(second, version=2), 'manifest identity or schema differs'),
        (dict(second, files={'third.pt': files['second.pt']}), 'file hash differs from manifest'),
    ):
        with pytest.raises(AssertionError, match=error):
            report.verify_upstream(u, {location: invalid}, checked)
    (tmp_path / 'third.pt').write_text('changed after sealing')
    with pytest.raises(AssertionError, match='disk hash differs'):
        report.verify_upstream(u, {location: dict(second, files={'third.pt': files['third.pt']})}, checked)
    assert checked[location] == dict(first, files=union)
