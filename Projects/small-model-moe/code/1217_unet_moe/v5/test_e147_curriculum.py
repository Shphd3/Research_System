from pathlib import Path

import numpy as np
import pytest

import e147_curriculum as curriculum
import e147_prior as prior


SEED = 14701
ORDER_SEED = SEED + 147000


@pytest.mark.parametrize('epochs', curriculum.EPOCHS)
def test_ordered_exposure_segments_rotation_and_original_suffix(epochs):
    original = prior.batch_order(ORDER_SEED, epochs, False)
    data = prior.relations.build(SEED, 0)
    coordinates = {key: data[key][:, :3] for key in ('base', 'audit')}
    ordered, lengths = curriculum._ordered_batches(coordinates, original, ORDER_SEED, epochs)
    assert ordered.shape == original.shape
    anchors = (np.concatenate(tuple(coordinates.values())) < 2).sum(axis=1)
    n = prior.EPOCH_ROWS
    a = (anchors >= 2) * (epochs // 2)
    b = (anchors == 1) * (epochs // 4)
    expected = (a, b, 3 * epochs // 4 - a - b, np.full(n, epochs // 4))
    assert lengths == [int(counts.sum()) for counts in expected]
    segments = np.split(ordered.ravel(), np.cumsum(lengths)[:-1])
    for segment, counts in zip(segments, expected, strict=True):
        np.testing.assert_array_equal(np.bincount(segment, minlength=n), counts)
    np.testing.assert_array_equal(np.bincount(ordered.ravel()), np.bincount(original.ravel()))
    np.testing.assert_array_equal(segments[-1], original.ravel()[-lengths[-1]:])

    # Check which occurrences were selected and reproduce the three shuffles.
    prefix = original.reshape(epochs, n)[:3 * epochs // 4]
    single = prefix[:epochs // 2][anchors[prefix[:epochs // 2]] >= 2]
    double = prefix[:epochs // 4][anchors[prefix[:epochs // 4]] == 1]
    remainder = np.concatenate([row[(anchors[row] < 2 if i < epochs // 2 else np.ones(n, dtype=bool)) &
                                    (anchors[row] != 1 if i < epochs // 4 else np.ones(n, dtype=bool))]
                                for i, row in enumerate(prefix)])
    rng = np.random.default_rng(ORDER_SEED + 915)
    for actual, rows in zip(segments[:3], (single, double, remainder), strict=True):
        np.testing.assert_array_equal(actual, rng.permutation(rows))

    for rotation in range(3):
        rotated = prior.relations.build(SEED, rotation)
        for key in ('base', 'audit'):
            rotated[key][:, 3:] = -999
        batches, sizes = curriculum._ordered_batches(rotated, original, ORDER_SEED, epochs)
        np.testing.assert_array_equal(batches, ordered)
        assert sizes == lengths


@pytest.mark.parametrize('epochs', curriculum.EPOCHS)
@pytest.mark.parametrize('plan', curriculum.PLANS)
def test_run_reuses_prior_and_pilot_prefix(tmp_path, monkeypatch, epochs, plan):
    observed = []
    original = prior.batch_order

    def snapshot(out):
        (out / 'src').mkdir()
        path = Path(prior.__file__).resolve()
        (out / 'src' / path.name).write_bytes(path.read_bytes())
        return {str(path): prior.u.sha(path)}

    monkeypatch.setattr(prior, 'snapshot_code', snapshot)
    seal = prior.u.seal

    def run(tag, **kwargs):
        pilot = kwargs['pilot']
        assert kwargs == dict(seed=SEED, rotation=2, parent=prior.PARENT, epochs=epochs,
                              lr=.0004, pilot=pilot, order='acb', neutral='coin')
        out = tmp_path / tag
        out.mkdir()
        indices = prior.batch_order(ORDER_SEED, epochs, pilot)
        assert len(indices) == prior.schedule(epochs, pilot)[-1]
        observed.append(indices)
        code = prior.snapshot_code(out)
        assert {Path(path).name for path in code} == {
            'e147_prior.py', 'e147_curriculum.py', 'test_e147_curriculum.py'}
        for path, digest in code.items():
            assert prior.u.sha(out / 'src' / Path(path).name) == digest
        prior.u.seal(out, dict(kind=prior.KIND + ('_pilot' if pilot else ''), code=code))
        return out

    monkeypatch.setattr(prior, 'run', run)
    manifests = []
    for pilot in (False, True):
        out = curriculum.run(f'run_{pilot}', seed=SEED, rotation=2, epochs=epochs, pilot=pilot,
                             plan=plan, order='acb', neutral='coin')
        assert (prior.batch_order, prior.snapshot_code, prior.u.seal) == (original, snapshot, seal)
        assert curriculum.load_prior is prior.load_prior
        manifest = prior.u.read(out / 'manifest.json')
        assert manifest['kind'] == f'{curriculum.KIND}_{plan}' + ('_pilot' if pilot else '')
        settings = prior.u.read(out / 'curriculum.json')
        assert manifest['curriculum'] == settings and settings['plan'] == plan
        assert sum(settings['segment_rows']) == epochs * prior.EPOCH_ROWS
        assert sum(settings['executed_segment_rows']) == observed[-1].size
        command = curriculum.parse_args(settings['command'][2:])
        assert (command.tag, command.plan, command.epochs, command.pilot) == (out.name, plan, epochs, pilot)
        prior.u.check_files(out, manifest['files'])
        manifests.append(settings)
    np.testing.assert_array_equal(observed[1], observed[0][:prior.PILOT_STEPS])
    assert manifests[0]['segment_rows'] == manifests[1]['segment_rows']
    assert manifests[0]['executed_segment_rows'] == manifests[0]['segment_rows']
    pilot_rows = prior.PILOT_STEPS * prior.BATCH
    if plan == 'shuffled':
        for pilot, actual in zip((False, True), observed, strict=True):
            np.testing.assert_array_equal(actual, original(ORDER_SEED, epochs, pilot))
        assert manifests[1]['executed_segment_rows'] == [0, 0, pilot_rows, 0]
    else:
        expected, lengths = curriculum._ordered_batches(prior.relations.build(SEED, 2),
                                                         original(ORDER_SEED, epochs, False), ORDER_SEED, epochs)
        np.testing.assert_array_equal(observed[0], expected)
        assert manifests[0]['segment_rows'] == lengths
        assert manifests[1]['executed_segment_rows'] == [pilot_rows, 0, 0, 0]


def test_scope_restores_on_error(monkeypatch):
    original = prior.batch_order, prior.snapshot_code, prior.u.seal

    def fail(*args, **kwargs):
        assert all(now is not before for now, before in zip(
            (prior.batch_order, prior.snapshot_code, prior.u.seal), original, strict=True))
        raise RuntimeError('fixture failure')

    monkeypatch.setattr(prior, 'run', fail)
    with pytest.raises(RuntimeError, match='fixture failure'):
        curriculum.run('demo', seed=SEED, rotation=0)
    assert (prior.batch_order, prior.snapshot_code, prior.u.seal) == original


def test_cli_defaults_and_invalid_choices():
    argv = ['demo', '--seed', str(SEED), '--rotation', '0']
    assert vars(curriculum.parse_args(argv)) == dict(vars(prior.parse_args(argv)), plan='ordered')
    for extra in (['--epochs', '32'], ['--plan', 'other'], ['--rotation', '3'], ['--parent', 'e70b']):
        with pytest.raises(SystemExit):
            curriculum.parse_args([*argv, *extra])
