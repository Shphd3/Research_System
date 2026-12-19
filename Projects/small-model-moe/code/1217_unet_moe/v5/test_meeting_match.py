import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import meeting_match as match


def test_paired_bootstrap_preserves_zero_extremes_and_effect_direction():
    base = pd.DataFrame(dict(world=[10, 20], restricted_k=[0, 384], accuracy=[1., 0.]))
    switched = pd.DataFrame(dict(world=[20, 10], restricted_k=[0, 384], accuracy=[1., .5]))
    fields = ('restricted_k', 'accuracy')
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    identical = match.paired_values(base, base, fields)
    assert match.estimate(identical['restricted_k'], draws)['point'] == 0
    assert match.estimate(identical['restricted_k'], draws)['upper'] == 0
    delta = match.paired_values(switched, base, fields)
    np.testing.assert_array_equal(delta['restricted_k'], [384, -384])
    np.testing.assert_array_equal(delta['accuracy'], [-.5, 1.])
    steps = match.estimate(delta['restricted_k'], draws)
    assert steps['point'] == 0 and steps['lower'] == pytest.approx(-364.8)
    assert steps['upper'] == pytest.approx(364.8)
    accuracy = match.estimate(delta['accuracy'], draws)
    assert accuracy['point'] == .25
    assert match.estimate(-delta['accuracy'], draws)['point'] == -.25
    with pytest.raises(AssertionError, match='Incomplete world pairs'):
        match.paired_values(switched.iloc[:1], base, fields)
    with pytest.raises(ValueError):
        match.paired_values(pd.concat([switched, switched.iloc[:1]]), base, fields)


@pytest.fixture
def tables():
    world, arm = match.WORLDS[0], 'qonly'
    shared = dict(world=world, arm=arm)
    row = dict.fromkeys((*match.MEANS, *match.SUMS[2:]), 1.)
    row.update(dict.fromkeys(match.IDENTITY, 'stamp'))
    row.update(dict.fromkeys(match.FLAGS, True))
    row.update(shared, strict=True, joint_ok=True, w_initial_routes_verified=True, w_seed=123,
               w_private_norm=2., w_public_norm=2., restricted_k=36, tail_joint_worst_risk=.09,
               tail_joint_worst_accuracy=.96, tail_joint_risk=.07, tail_post_risk=.07)
    runs = pd.DataFrame([dict(row, inference=mode, primary=mode == 'hard') for mode in match.READS])
    curves = pd.DataFrame([dict(**shared, inference=mode, panel=panel, step=step, e=e, n=384,
                                accuracy=.96, risk=.05 + .01 * e, attn_mass=.7)
                           for mode in match.READS for panel in match.PANELS
                           for step in (match.OLD_STEPS if panel == 'old_seen' else match.BOUNDARIES)
                           for e in range(4)])
    return runs, curves, (world,), (arm,)


def test_sealed_csv_hashes_cover_bytes_parsed(tmp_path, tables):
    runs, curves, worlds, arms = tables
    name = 'q23awblank'
    config = dict(name=name, source='q20a', label='afree', operation='train', write='both', init='wblank',
                  lr=.08, free_lr=.08, worlds=list(worlds), arms=list(arms))
    files = {}
    for filename, frame in (('runs.csv', runs), ('curves.csv', curves)):
        path = tmp_path / filename
        frame.to_csv(path, index=False)
        files[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(config=config, files=files)))
    _, _, hashes = match.read_tables(tmp_path, name, 'wblank', .08, worlds, arms)
    assert {entry['sha256'] for entry in hashes} == set(files.values())
    with (tmp_path / 'curves.csv').open('ab') as handle:
        handle.write(b'\n')
    with pytest.raises(AssertionError, match='curves.csv'):
        match.read_tables(tmp_path, name, 'wblank', .08, worlds, arms)


def test_validates_primary_grid_warm_curves_tail_joins_and_strict(tables):
    runs, curves, worlds, arms = tables
    primary, indexed = match.validate_tables(runs, curves, worlds, arms, 'wbase')
    assert len(primary) == 1
    warm = indexed.xs(match.WARM, level='step')
    match.check_curves(warm.assign(risk=warm['risk'] + 1e-7), warm)
    with pytest.raises(AssertionError):
        match.check_curves(warm.assign(attn_mass=warm['attn_mass'] + 1e-4), warm)
    with pytest.raises(AssertionError, match='Unpaired curves'):
        match.check_curves(warm.iloc[1:], warm)
    with pytest.raises(AssertionError, match='curve grid mismatch'):
        match.validate_tables(runs, curves.iloc[1:], worlds, arms, 'wbase')
    for broken in (runs.assign(strict=False), runs.assign(primary=True), runs.assign(w_private_norm=np.nan)):
        with pytest.raises(AssertionError):
            match.validate_tables(broken, curves, worlds, arms, 'wbase')
    for field in ('tail_joint_risk', 'tail_post_risk'):
        with pytest.raises(AssertionError, match=field):
            match.validate_tables(runs.assign(**{field: .20}), curves, worlds, arms, 'wbase')


def test_render_rejects_figure_collisions_and_experiment_output(tmp_path):
    root = tmp_path / 'inputs'
    out = tmp_path / 'figures'
    out.mkdir()
    existing = out / '09_free_paired.csv'
    existing.write_text('prior export')
    with pytest.raises(FileExistsError, match='09_free_paired.csv'):
        match.render(root, out)
    assert existing.read_text() == 'prior export'
    with pytest.raises(AssertionError, match='outside'):
        match.render(root, root / 'figures')
