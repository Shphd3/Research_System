from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

import meeting_repair as mr


def seal(root, bundle, filename, frame, **metadata):
    folder = root / bundle
    folder.mkdir(parents=True)
    path = folder / filename
    frame.to_csv(path, index=False)
    files = {filename: sha256(path.read_bytes()).hexdigest()}
    (folder / 'manifest.json').write_text(json.dumps(dict(files=files, **metadata)), encoding='utf-8')
    return path


def curves(worlds, arms):
    return pd.DataFrame([dict(world=world, arm=arm, update=update, panel=panel, rule=rule,
                              accuracy=.99 if panel != 'new_rare' else .25,
                              inference='channels', n=384, input_run='fixture')
                         for world, arm, update in product(worlds, arms, mr.MARKS)
                         for panel, rules in mr.RULES.items() for rule in rules])


def test_strict_retention_and_continued_onset():
    worlds, arms = (1, 2), ('freeze', 'recur_ab')
    rows = curves(worlds, arms)
    active = rows['arm'].eq('recur_ab')
    rows.loc[active & rows['panel'].eq('new_rare') & rows['update'].ge(8), 'accuracy'] = .96
    rows.loc[active & rows['panel'].eq('held_common'), 'accuracy'] = .98
    rows.loc[active & rows['panel'].eq('old_rare') & rows['update'].eq(16), 'accuracy'] = .97
    rows.loc[active & rows['world'].eq(2) & rows['panel'].eq('old_common') & rows['update'].eq(128), 'accuracy'] = .97
    # Step zero stays identical to the frozen reader.
    rows.loc[rows['update'].eq(0) & rows['panel'].eq('held_common'), 'accuracy'] = .99
    tables = mr.accuracy_tables(rows, worlds, arms, 121836)
    active = tables['endpoints'].set_index(['arm', 'world']).loc['recur_ab']
    assert active['strict'].tolist() == [True, False]
    assert active.loc[1, 'continued_pass_onset'] == 32
    assert np.isnan(active.loc[2, 'continued_pass_onset'])
    assert tables['strict_summary'].set_index('arm').loc['recur_ab', 'strict_passes'] == 1
    assert tables['curve_estimates']['bootstrap_seed'].eq(121836).all()
    with pytest.raises(AssertionError):
        mr.accuracy_tables(rows.loc[~(rows['update'].eq(4) & rows['panel'].eq('old_common'))], worlds, arms, 121836)


def test_channel_grid_checks_rules_and_input_integrity(tmp_path):
    rows = curves((1,), ('freeze',))
    config = dict(kind='v5_qk_new_pairs', settings=dict(worlds=[1], arms=['freeze'], updates=mr.MARKS))
    path = seal(tmp_path, 'analysis/good', 'curves.csv', rows, **config)
    inputs = mr.mc.SealedCSVs(tmp_path)
    assert len(mr.mv.channel_rows(inputs, 'good', (1,), ('freeze',))) == len(rows)
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(AssertionError):
        mr.mv.channel_rows(inputs, 'good', (1,), ('freeze',))
    seal(tmp_path, 'analysis/missing', 'curves.csv', rows.iloc[:-1], **config)
    with pytest.raises(AssertionError):
        mr.mv.channel_rows(inputs, 'missing', (1,), ('freeze',))


def test_write_counts_join_exact_world_update_and_slot():
    steps = range(1, 129)
    updates = pd.DataFrame([dict(world=1, arm=arm, update=step, admitted=2 if arm == 'repair_ab' else 0,
                                 admitted_positions='[0, 63]' if arm == 'repair_ab' else '[]')
                            for arm, step in product(mr.WRITE_ARMS, steps)])
    replacements = pd.DataFrame([dict(world=1, update=step, slot=slot + step % 2)
                                 for step, slot in product(steps, range(6))])
    counts, slots = mr.write_counts(updates, replacements, (1,))
    counts = counts.set_index('arm')[['new_writes', 'old_writes']]
    assert counts.loc['repair_ab'].tolist() == [64, 192]
    assert counts.loc['recur_ab'].tolist() == [0, 0]
    assert len(slots) == 256
    updates.loc[0, 'admitted_positions'] = '[0, 0]'
    with pytest.raises(AssertionError):
        mr.write_counts(updates, replacements, (1,))


def test_timing_sources_keep_schedules_and_check_labels(monkeypatch):
    monkeypatch.setattr(mr.mc, 'DEV', (1, 2))
    monkeypatch.setattr(mr.mv, 'channel_rows', lambda inputs, tag, worlds, arms: curves(worlds, arms))
    labels = {'q37r': 'regular', 'q37s0': 'shuffle', 'q37s1': 'shuffle', 'q37g': 'gapped'}

    class Inputs:
        def manifest(self, path):
            return dict(settings=dict(study='timing', timing=labels[path.split('/')[-1]]))

    fig, tables = mr.timing(Inputs())
    try:
        assert list(tables['endpoints']['schedule'].unique()) == list(mr.SCHEDULES)
        for schedule, group in tables['endpoints'].groupby('schedule'):
            assert group['schedule_label'].eq(mr.SCHEDULES[schedule]).all()
            assert set(group['arm']) == set(mr.TIMING_ARMS)
            assert len(group) == 2 * len(mr.TIMING_ARMS)
    finally:
        mr.plt.close(fig)
    labels['q37s1'] = 'gapped'
    with pytest.raises(AssertionError):
        list(mr.timing_sources(Inputs()))


def cost_fixture(worlds):
    return pd.DataFrame([dict(world=world, arm=arm, restricted_k=48, hit=True, strict=world % 2 == 0,
                              rare_examples_at_k=576, examples_with_warm_at_k=27648, aux_targets=24576,
                              train_matmul_mac_at_k=1e6 * i, train_matmul_mac_full=2e6 * i,
                              seconds_at_k=i, seconds_full=3 * i, **dict.fromkeys(mr.PARAMETERS, 100))
                         for i, world in enumerate(worlds, 1) for arm in mr.COST_ARMS])


def test_cost_bootstrap_preserves_charged_totals_and_endpoints():
    worlds = (1, 2, 3, 4)
    tables = mr.cost_tables(cost_fixture(worlds), worlds)
    estimates = tables['estimates'].set_index(['arm', 'metric'])
    draws = np.random.default_rng(121830).integers(4, size=(20_000, 4))
    expected = np.percentile(np.arange(1, 5)[draws].mean(axis=1), [2.5, 97.5])
    cell = estimates.loc['kinit', 'train_matmul_mac_at_k']
    np.testing.assert_allclose(cell[['lower', 'upper']].to_numpy(dtype=float) / 1e6, expected)
    assert estimates.loc[('kinit', 'train_matmul_mac_full'), 'point'] == 5e6
    assert estimates.loc[('kinit', 'seconds_at_k'), 'point'] == 2.5
    assert estimates.loc[('kinit', 'seconds_full'), 'point'] == 7.5
    assert estimates.loc[('kinit', 'aux_targets'), 'point'] == 24576
    assert tables['summary']['strict_sum'].eq(2).all()
    bad = cost_fixture(worlds)
    bad.loc[0, 'seconds_full'] = 0
    with pytest.raises(AssertionError):
        mr.cost_tables(bad, worlds)


def test_export_hashes_and_checked_bundle(tmp_path):
    root, out = tmp_path / 'source', tmp_path / 'output'
    seal(root, mr.COST_BUNDLE, 'world.csv', cost_fixture(mr.WORLDS))
    mr.render(root, out, ('23_cost',))
    manifest = json.loads((out / '23_cost_manifest.json').read_text(encoding='utf-8'))
    assert set(manifest['files']) == {'23_cost.svg', '23_cost.pdf', '23_cost.png', '23_cost_worlds.csv',
                                      '23_cost_summary.csv', '23_cost_estimates.csv', '23_cost_hashes.csv',
                                      '23_cost_q30cost_input_manifest.json'}
    for name, digest in manifest['files'].items():
        assert sha256((out / name).read_bytes()).hexdigest() == digest
    provenance = pd.read_csv(out / '23_cost_hashes.csv')
    assert provenance.loc[provenance['kind'].eq('input_csv'), 'file'].tolist() == ['analysis/q30cost/world.csv']
