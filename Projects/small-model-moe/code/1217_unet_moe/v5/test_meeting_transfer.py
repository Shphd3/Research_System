from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

import meeting_transfer as mt
from meeting_core import SealedCSVs
from meeting_figures import plt


def seal(root, tag, member, rows, **metadata):
    bundle = root / 'analysis' / tag
    bundle.mkdir(parents=True)
    path = bundle / member
    pd.DataFrame(rows).to_csv(path, index=False)
    manifest = bundle / 'manifest.json'
    manifest.write_text(json.dumps(dict(**metadata, files={member: sha256(path.read_bytes()).hexdigest()})))
    return manifest


def test_lexical_transfer_orientation_subsets_and_export(tmp_path):
    root, out = tmp_path / 'raw', tmp_path / 'figures'
    effects = [dict(tag='pooled', subset=subset, eta=.03, scope='different', group=group, models=4, support='ok',
                    **{cell: (i - 4) / 1000 for i, cell in enumerate(mt.CELLS)})
               for subset in mt.SUBSETS for group in mt.GROUPS]
    t3 = seal(root, 't3res', 'effects.csv', effects, kind='v5_lexical_triple_report')
    paired = [dict(subset=subset, group='qk', eta=.03, policy=policy, base_policy=base,
                   n=864 if subset == 'all' else 120, positive_models=3,
                   gain_difference=.001, lower=-.001, upper=.003)
              for subset in mt.SUBSETS for policy, base in mt.CONTRASTS]
    t6 = seal(root, 't6real', 'paired.csv', paired, kind='v5_lexical_policy')
    seal(root, 't7real', 'paired.csv', paired, kind='v5_lexical_policy_recheck',
         inputs={'t6': {'sha256': sha256(t6.read_bytes()).hexdigest()}})
    fig, tables = mt.transfer(SealedCSVs(root))
    assert len(fig.axes) == 6
    for ax in fig.axes[:3]:
        assert ax.yaxis_inverted()
        np.testing.assert_array_equal(np.asarray(ax.collections[0].get_array()).reshape(3, 3),
                                      np.arange(-4, 5).reshape(3, 3))
        assert ax.collections[0].get_clim() == (-12., 12.)
    assert set(tables['effects']['group']) == set(mt.GROUPS)
    assert len(tables['paired']) == 12 and set(tables['paired']['n']) == {120, 864}
    fig.canvas.draw()
    plt.close(fig)
    mt.render(root, out, ('15_transfer',))
    assert all((out / f'15_transfer.{extension}').is_file() for extension in ('pdf', 'svg', 'png'))
    assert (out / '15_transfer_t3res_manifest.json').read_bytes() == t3.read_bytes()
    hashes = pd.read_csv(out / '15_transfer_hashes.csv')
    assert hashes['kind'].eq('input_csv').sum() == 3
    with pytest.raises(FileExistsError):
        mt.render(root, out, ('15_transfer',))
    (t3.parent / 'effects.csv').write_text('tampered\n')
    with pytest.raises(AssertionError):
        mt.transfer_tables(SealedCSVs(root))


def credit_rows(worlds):
    return pd.DataFrame([
        dict(world=world, arm=arm, update=step, inference='channels', panel=panel, rule=rule, n=384,
             accuracy=(rule + world) / 16 + (step / 1024 if arm == 'likelihood' else 0),
             any_expert_accuracy=(11 + rule + world) / 16)
        for world in worlds for arm in mt.METHODS for step in mt.MARKS
        for panel, rules in mt.RULES.items() for rule in rules
    ])


def test_credit_grid_rule_weighting_and_world_pairing():
    worlds = (1, 2)
    raw = credit_rows(worlds)
    rows = mt.validate_credit(raw.sample(frac=1, random_state=4), worlds)
    for invalid in (raw.iloc[1:], pd.concat([raw, raw.iloc[:1]]), raw.assign(n=383)):
        with pytest.raises((AssertionError, ValueError)):
            mt.validate_credit(invalid, worlds)
    tables = mt.credit_tables(rows, worlds)
    means = tables['curve_means'].set_index(['arm', 'panel', 'update'])
    point = means.loc['likelihood', 'new_rare', 16]
    assert point['accuracy'] == 3.5 / 16 + 16 / 1024
    assert point['examples_per_new_pair'] == 16 and point['plot_x'] == np.log2(17)
    assert tables['oracle']['point'].iloc[0] == 14.5 / 16
    paired = tables['paired'].set_index(['panel', 'window', 'arm', 'base_arm'])
    early = paired.loc['new_rare', 'early_mean', 'likelihood', 'freeze']
    expected = np.mean([8, 16, 32]) / 1024
    np.testing.assert_allclose([early['point'], early['lower'], early['upper']], expected, rtol=0, atol=1e-16)
    assert early['n_worlds'] == 2 and early['bootstrap_seed'] == 121831 and early['bootstrap_draws'] == 20_000
    fig = mt.plot_credit(tables)
    fig.canvas.draw()
    upper, lower = fig.axes[:2], fig.axes[2:]
    assert [len(ax.lines) for ax in upper] == [7, 6]
    assert all(len(ax.lines) == len(mt.METHODS) for ax in lower)
    renderer = fig.canvas.get_renderer()
    assert min(ax.get_tightbbox(renderer).y0 for ax in upper) > max(ax.get_tightbbox(renderer).y1 for ax in lower)
    plt.close(fig)


@pytest.fixture
def real_curves():
    spec = mt.REAL_FIGURES['26_context']
    arms = tuple(dict.fromkeys(arm for a, b, _ in spec['pairs'] for arm in (a, b)))
    rows = [dict(model='pooled', lm='pooled', arm=arm, step=step, inputs=4096 * step,
                 answers=4096 * step - max(0, step - 128), bucket=bucket, n=count, documents=10 + i,
                 top1_nll=2. + j / 10 - (i + 1) * step / 100_000, top1_step0_nll=2. + j / 10,
                 native_nll=2. + j / 10)
            for i, arm in enumerate(arms) for step in mt.REAL_STEPS
            for j, (bucket, count) in enumerate(zip(mt.REAL_BUCKETS, spec['counts'], strict=True))]
    return spec, pd.DataFrame(rows).sample(frac=1, random_state=8).reset_index(drop=True)


def test_real_curves_reject_bad_grid_denominator_and_initial_loss(real_curves):
    spec, frame = real_curves
    with pytest.raises(AssertionError, match='grid'):
        mt.real_tables(frame.iloc[1:], spec)
    with pytest.raises(ValueError):
        mt.real_tables(pd.concat([frame, frame.iloc[:1]]), spec)
    denominator = frame.copy()
    denominator.loc[0, 'n'] += 1
    with pytest.raises(AssertionError, match='denominator'):
        mt.real_tables(denominator, spec)
    baseline = frame.copy()
    at_start = baseline['arm'].eq('lx0s7') & baseline['bucket'].eq('all') & baseline['step'].eq(0)
    baseline.loc[at_start, 'top1_nll'] += 2e-6
    with pytest.raises(AssertionError, match='step zero'):
        mt.real_tables(baseline, spec)


def test_real_pairs_use_raw_losses_and_measured_input_positions(real_curves):
    spec, frame = real_curves
    curves, pairs = mt.real_tables(frame, spec)
    row, = pairs.loc[pairs['arm_a'].eq('lx0s7') & pairs['arm_b'].eq('jfs7')
                     & pairs['bucket'].eq('all') & pairs['step'].eq(192)].itertuples(index=False)
    np.testing.assert_allclose([row.difference_millinats, row.change_a_millinats, row.change_b_millinats],
                               [1.92, -1.92, -3.84])
    assert row.inputs == 786432 and row.n == 524288
    assert (row.documents_a, row.documents_b) == (10, 11)
    assert curves.loc[curves['step'].eq(0), 'change_from_start_millinats'].eq(0).all()
    fig = mt.plot_real(pairs, spec)
    assert [ax.get_title(loc='left') for ax in fig.axes] == list(mt.REAL_PANELS.values())
    for ax in fig.axes:
        for line in ax.lines[1:]:
            np.testing.assert_array_equal(line.get_xdata(), 4096 * np.asarray(mt.REAL_STEPS))
    plt.close(fig)


def test_real_export_respects_hash_and_refuses_overwrite(tmp_path, real_curves):
    spec, frame = real_curves
    root, out = tmp_path / 'raw', tmp_path / 'figures'
    manifest = seal(root, spec['run'], 'curves.csv', frame, kind='v5_v06_report')
    mt.render(root, out, ('26_context',))
    assert {path.name for path in out.iterdir()} == set(mt.real_targets('26_context'))
    svg = (out / '26_context.svg').read_text()
    assert '<text' in svg and 'Context matching helps repeated pairs' in svg
    hashes = pd.read_csv(out / '26_context_hashes.csv').set_index('kind')
    assert hashes.loc['manifest', 'sha256'] == sha256(manifest.read_bytes()).hexdigest()
    curves_path = manifest.parent / 'curves.csv'
    assert hashes.loc['input_csv', 'sha256'] == sha256(curves_path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        mt.render(root, out, ('26_context',))
    curves_path.write_bytes(curves_path.read_bytes() + b'\n')
    with pytest.raises(AssertionError, match='curves.csv'):
        mt.read_real_curves(root, spec['run'])
