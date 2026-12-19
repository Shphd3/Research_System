from hashlib import sha256
from itertools import product
import json

import pandas as pd
import pytest

import meeting_keep as plot
from meeting_evidence import SealedInputs


def seal(root, tag, metadata, tables, *, config=None):
    folder = root / 'analysis' / tag
    folder.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    if config is not None:
        (folder / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    files = {path.name: sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    if config is not None:
        metadata = dict(metadata, config_sha256=files['config.json'])
    (folder / 'manifest.json').write_text(json.dumps(dict(metadata, files=files)), encoding='utf-8')
    return folder


@pytest.fixture
def keep_data(monkeypatch):
    worlds = range(1, 3)
    n = plot.report.EVAL_ROWS
    monkeypatch.setattr(plot, 'KEEP_WORLDS', worlds)
    monkeypatch.setattr(plot, 'SWAP_DENOMINATOR', len(worlds) * 3 * n)
    joint, final = plot.ENDPOINTS
    assignments, crossed = [], []
    for world, (label, mode) in product(worlds, plot.KEEP_MODES.items()):
        identity = dict(world=world, label=label, mode=mode, archive='fixture')
        for step, e in product(plot.ENDPOINTS, plot.RULES):
            place, item = plot.SIGNS[e]
            seen_miss = int(world == 2 and label == 'oldzsingle' and e == 2)
            assignments.append(dict(**identity, step=step, e=e, route=e, seen_correct=24 - seen_miss, seen_n=24,
                                    held_correct=12, held_n=12, place_gain_mean=place, item_gain_mean=item,
                                    expected_place_sign=place, expected_item_sign=item, place_sign_correct=True,
                                    item_sign_correct=True, signs_correct=True))
        for g, k, v, e in product(*([plot.ENDPOINTS] * 3), plot.RULES):
            lost = int(e == 1) * (2 * (k == final) + (v == final))
            crossed.append(dict(**identity, gate_step=g, k_step=k, v_step=v, e=e, n=n, native_joint_correct=n,
                                changed_route_n=0, lost_same_route_n=lost, correct_to_wrong=lost,
                                wrong_to_correct=0, accuracy=(n - lost) / n, all_3_pass=k == joint or world == 1))
    manifest = dict(kind='v5_qk_keep', settings=dict(worlds=list(worlds), modes=plot.KEEP_MODES,
                                                    archive='fixture', endpoints=dict(joint=joint, final=final)))
    return pd.DataFrame(assignments), pd.DataFrame(crossed), manifest


def test_keep_counts_and_export(keep_data, tmp_path, monkeypatch):
    assignment, cross, manifest = keep_data
    tables = plot.audit_keep(assignment, cross, manifest)
    assert tables['assignment_counts'][list(plot.CHECKS)].values.tolist() == [[2, 2, 2], [2, 1, 1]]
    assert tables['swap_counts']['correct_to_wrong'].tolist() == [0, 2, 4, 6]
    assert tables['swap_counts']['worlds_passing'].tolist() == [2, 2, 1, 1]
    root, out = tmp_path / 'exec', tmp_path / 'out'
    folder = seal(root, plot.KEEP_RUN, manifest, {'assignment.csv': assignment, 'cross.csv': cross})
    plot.main(['--root', str(root), '--out', str(out), '--only', 'keep'])
    assert all((out / f'66_keep.{ext}').stat().st_size > 0 for ext in ('svg', 'pdf', 'png'))
    assert (out / '66_keep_source.py').read_bytes() == plot.Path(plot.__file__).read_bytes()
    hashes = pd.read_csv(out / '66_keep_hashes.csv').set_index('file')
    member = f'analysis/{plot.KEEP_RUN}/cross.csv'
    assert hashes.loc[member, 'sha256'] == sha256((folder / 'cross.csv').read_bytes()).hexdigest()
    target = out / '66_keep.svg'
    before = target.read_bytes()
    monkeypatch.setattr(plot.mf, 'export', lambda fig, stage, stem, **tables: (
        plot.mf.plt.close(fig), (stage / f'{stem}.svg').write_text('replacement', encoding='utf-8')))
    with pytest.raises(FileExistsError):
        plot.render(root, out, 'keep')
    assert target.read_bytes() == before
    with (folder / 'cross.csv').open('a', encoding='utf-8') as handle:
        handle.write('\n')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        plot.build(SealedInputs(root), 'keep')


@pytest.mark.parametrize('defect', ('missing', 'duplicate', 'denominator', 'flag'))
def test_keep_rejects_invalid_cross(keep_data, defect):
    assignment, cross, manifest = keep_data
    if defect == 'missing':
        cross = cross.iloc[1:]
    elif defect == 'duplicate':
        cross = pd.concat([cross, cross.iloc[:1]])
    elif defect == 'denominator':
        cross.loc[0, 'n'] -= 1
    else:
        cross.loc[0, 'all_3_pass'] = not cross.loc[0, 'all_3_pass']
    with pytest.raises(ValueError if defect == 'duplicate' else AssertionError):
        plot.audit_keep(assignment, cross, manifest)


def oracle_fixture(root, defect=None):
    report = plot.report
    for tag, init in plot.ORACLE_RUNS.items():
        arm = dict(label=plot.ORACLE_LABEL, table='public_attention', read='oracle', lr=.09, router_lr=0.,
                   init=init, guard=False, prior='causal', site='all')
        config = dict(worlds=list(plot.ORACLE_WORLDS), warm_run='warm', warm_label='rows', prior_run='prior', arms=[arm])
        meta = dict(kind='v5_qk_factor_run', inputs={'data': {'sha256': 'dataset'}}, data_asset='input',
                    data_manifest_sha256='dataset', steps=report.END, tokens_per_arm=report.END * report.BATCH,
                    panel_order=list(report.PANELS), old_seen_steps=list(report.OLD_STEPS),
                    other_panel_steps=list(report.BOUNDARIES),
                    settings=dict(architecture={'span': 5}, bf16_native=True, fp32_adapter=True,
                                  graph=False, deterministic=True, tf32=False))
        identities, curves = [], []
        for i, world in enumerate(plot.ORACLE_WORLDS):
            stream = 'changed' if init == 'neutral' and defect == 'stream' else f'stream{i}'
            identity = dict(world=world, stream_sha256=stream, warm_sha256=f'warm{i}')
            identities.append(dict(**identity, **arm))
            for step, e in product(report.OLD_STEPS, plot.RULES):
                correct = 300 + i if e == 0 else 100 + i + (init == 'neutral') * e
                curves.append(dict(**identity, label=arm['label'], inference='oracle', panel='old_seen',
                                   step=step, e=e, tokens=step * report.BATCH, n=report.EVAL_ROWS,
                                   accuracy=correct / report.EVAL_ROWS))
        if init == 'neutral' and defect == 'setup':
            config['warm_label'] = 'different'
        if init == 'neutral' and defect == 'duplicate':
            curves.append(curves[0])
        seal(root, tag, meta, {'runs.csv': pd.DataFrame(identities), 'curves.csv': pd.DataFrame(curves)}, config=config)


def test_oracle_means_and_render(tmp_path):
    oracle_fixture(tmp_path)
    figure, tables = plot.build(SealedInputs(tmp_path), 'oracle')
    try:
        points = tables['points'].set_index(['init', 'updates', 'e'])
        assert points.loc[('identity', 0, 2), 'mean_accuracy'] == pytest.approx(101 / plot.report.EVAL_ROWS)
        assert points.loc[('neutral', 512, 2), 'mean_accuracy'] == pytest.approx(103 / plot.report.EVAL_ROWS)
        assert points['n_worlds'].eq(3).all()
        assert points['n_examples'].eq(3 * plot.report.EVAL_ROWS).all()
        assert len(figure.axes) == 3
        assert all(ax.get_ylim() == (0, 100) for ax in figure.axes)
        figure.canvas.draw()
    finally:
        plot.mf.plt.close(figure)


@pytest.mark.parametrize('defect', ('stream', 'setup', 'duplicate'))
def test_oracle_rejects_unpaired_or_duplicate_data(tmp_path, defect):
    oracle_fixture(tmp_path, defect)
    with pytest.raises(ValueError if defect == 'duplicate' else AssertionError):
        plot.load_oracle(SealedInputs(tmp_path))
