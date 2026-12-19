from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

import meeting_validation as mv


def seal(root, bundle, tables, **metadata):
    folder = root / bundle
    folder.mkdir(parents=True)
    files = {}
    for member, frame in tables.items():
        path = folder / member
        frame.to_csv(path, index=False)
        files[member] = sha256(path.read_bytes()).hexdigest()
    manifest = dict(files=files, **metadata)
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


def test_keep_weights_rules_within_each_world_and_checks_input_hash(tmp_path):
    rows = [dict(world=world, arm=arm, update=step, panel=panel, rule=rule, n=384,
                 inference='channels', accuracy=.2 * rule + .2 * (world - mv.KEEP_WORLDS[0]) / 39)
            for world, arm, step in product(mv.KEEP_WORLDS, mv.KEEP, mv.MARKS)
            for panel, rules in mv.RULES.items() for rule in rules]
    frame = pd.DataFrame(rows)
    folder = seal(tmp_path, 'analysis/q33a', {'curves.csv': frame}, kind='v5_qk_new_pairs',
                  settings=dict(worlds=mv.KEEP_WORLDS, arms=list(mv.KEEP), updates=mv.MARKS))
    path = folder / 'curves.csv'
    inputs = mv.mc.SealedCSVs(tmp_path)
    raw = mv.channel_rows(inputs, 'q33a', mv.KEEP_WORLDS, mv.KEEP)
    world_rows = mv.world_accuracy(raw)
    sample = world_rows.loc[world_rows['panel'].eq('new_rare') & world_rows['update'].eq(8)]
    points = mv.estimates(sample, ['panel', 'arm', 'update'], mv.KEEP_WORLDS, 121833)
    np.testing.assert_allclose(points['point'], 50.)
    assert points['lower'].lt(50.).all() and points['upper'].gt(50.).all()
    assert points['lower'].nunique() == points['upper'].nunique() == 1
    frame.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(AssertionError):
        mv.channel_rows(inputs, 'q33a', mv.KEEP_WORLDS, mv.KEEP)


def test_probe_audit_counts_both_endpoints_and_rejects_held_second_partner():
    mappings = pd.DataFrame(dict(world=1, pair=range(12), rule=[0] * 6 + [1, 1, 2, 2, 3, 3],
                                 input_csv='analysis/q34a/mappings.csv'))
    probes = pd.DataFrame(dict(world=1, arm='soft_past', update=range(1, 129), probe_count=2,
                               pair_ids='[20, 20]', second_pair_ids='[30, 40]',
                               input_csv='analysis/q34a/probes.csv'))
    counts = mv.exposure_counts(probes, mappings, (1,), ('soft_past',)).iloc[0]
    assert counts['probe_count'] == counts['second_partner_count'] == 256
    assert counts['endpoint_count'] == 512
    assert counts['held_common_count'] == counts['new_rare_count'] == 0
    for pair in (0, 6):
        probes.loc[0, 'second_pair_ids'] = json.dumps([30, pair])
        with pytest.raises(AssertionError):
            mv.exposure_counts(probes, mappings, (1,), ('soft_past',))


def real_fixture():
    rows = []
    for arm, bucket, step in product(mv.REAL_ARMS, mv.BUCKETS, (0, 64, 128, 192)):
        gap = .002 * (step / 64)
        for model, offset in zip(('a', 'b', 'c', 'd', 'pooled'), (-.003, -.001, .001, .003, 0.), strict=True):
            rows.append(dict(arm=arm, bucket=bucket, step=step, model=model,
                             top1_minus_native_nll=gap + offset, top1_nll=2. + gap + offset))
    return pd.DataFrame(rows)


def test_real_uses_four_model_mean_and_exports_absolute_nll():
    frame = real_fixture()
    tables = mv.real_tables(frame)
    curves = tables['curves']
    boundary = curves.loc[curves['step'].eq(128)]
    assert boundary['input_tokens'].eq(524288).all()
    np.testing.assert_allclose(boundary['top1_minus_native_millinats'], 4.)
    np.testing.assert_allclose(boundary['top1_nll'], 2.004)
    assert len(tables['source']) == len(frame)
    corrupt = frame.index[frame['model'].eq('pooled')][0]
    frame.loc[corrupt, 'top1_minus_native_nll'] += .001
    with pytest.raises(AssertionError):
        mv.real_tables(frame)
    with pytest.raises(AssertionError):
        mv.real_tables(frame.drop(frame.index[0]))


def test_render_writes_checked_manifest_for_shared_export(tmp_path, monkeypatch):
    root, out = tmp_path / 'input', tmp_path / 'output'
    frame = real_fixture()
    pooled = frame['model'].eq('pooled')
    seal(root, mv.DCLM, {'curves.csv': frame.loc[pooled], 'model_summary.csv': frame.loc[~pooled]})
    monkeypatch.setattr(mv, 'FIGURES', {'20_real': mv.real})
    mv.render(root, out)
    hashes = pd.read_csv(out / '20_real_hashes.csv')
    assert set(hashes.loc[hashes['kind'].eq('input_csv'), 'file']) == {
        f'{mv.DCLM}/curves.csv', f'{mv.DCLM}/model_summary.csv',
    }
    manifest = json.loads((out / '20_real_manifest.json').read_text(encoding='utf-8'))
    assert {'20_real.svg', '20_real.pdf', '20_real.png', '20_real_source.csv', '20_real_curves.csv',
            '20_real_hashes.csv', '20_real_v09heldrep_input_manifest.json'} == set(manifest['files'])
    for member, digest in manifest['files'].items():
        assert sha256((out / member).read_bytes()).hexdigest() == digest


def learning_fixture():
    import qk_report as qr

    rows = []
    for policy, world, step, e in product(mv.LEARNING_METHODS, range(174001, 174041), qr.OLD_STEPS, range(4)):
        common = e == 0
        risk = .05 if common else .02 * e
        accuracy = 1.
        if not common and (step <= qr.WARM or (policy == 'shared' and step <= qr.JOINT)):
            accuracy = .5
        if e == 3 and policy == 'tiedEqual' and step == qr.JOINT:
            risk = .11
        if e == 1 and policy == 'safe' and world == 174001 and step == qr.END:
            accuracy = .5
        rows.append(dict(policy=policy, world=world, step=step, tokens=step * qr.BATCH,
                         panel='old_seen', e=e, n=384, accuracy=accuracy, risk=risk))
    return pd.DataFrame(rows)


def test_learning_distinguishes_misses_hits_and_strict_passes():
    tables = mv.learning_tables(learning_fixture())
    outcomes = tables['outcomes'].set_index(['policy', 'world'])
    columns = ['hit', 'restricted_k', 'strict']
    assert outcomes.loc[('shared', 174001), columns].tolist() == [False, 384, False]
    assert outcomes.loc[('tiedEqual', 174001), columns].tolist() == [True, 36, False]
    assert outcomes.loc[('safe', 174001), columns].tolist() == [True, 36, False]
    assert outcomes.loc[('safe', 174002), columns].tolist() == [True, 36, True]
    mark = tables['points'].set_index(['policy', 'step']).loc[('tiedEqual', 768)]
    assert mark['rare_risk'] == pytest.approx((.02 + .04 + .11) / 3)
    assert mark['common_risk'] == pytest.approx(.05) and mark['worlds'] == 40
    end = tables['points'].set_index(['policy', 'step']).loc[('safe', 896)]
    assert end['rare_accuracy_pct'] == pytest.approx(100 * (1 - .5 / 120))
    confirmed = tables['confirmed'].set_index(['policy', 'updates'])
    assert confirmed.loc[('safe', 24), 'confirmed'] == 0
    assert confirmed.loc[('safe', 36), 'confirmed'] == 40
    assert confirmed.loc[('shared', 384), 'confirmed'] == 0
    assert confirmed.index.get_level_values('updates').max() == 384


def test_learning_rejects_missing_cell_and_unmatched_start():
    frame = learning_fixture()
    with pytest.raises(AssertionError, match='grid'):
        mv.learning_tables(frame.iloc[1:])
    warm = frame.index[frame['step'].eq(384) & frame['e'].eq(0)][0]
    frame.loc[warm, 'risk'] += 3e-6
    with pytest.raises(AssertionError, match='warm risks'):
        mv.learning_tables(frame)


def test_review_preserves_signed_estimates_and_checks_shapley_closure():
    values = dict(zip(mv.REVIEW_COMPARISONS, (.04, -.03, .02, -.01), strict=True))
    values.update(zip(mv.REVIEW_COMPONENTS, (.035, .02, -.01, .005), strict=True))
    values['final_minus_mix'] = .05
    frame = pd.DataFrame([dict(arm=arm, contrast=contrast, bucket='tail', point=point,
                               lower=point - .003, upper=point + .003, n=630, n_models_negative=4 if point < 0 else 0)
                          for arm in mv.REVIEW_METHODS for contrast, point in values.items()])
    rows = mv.review_estimates(frame).set_index(['arm', 'contrast'])
    contrast = rows.loc[('vps7', 'final_no_D')]
    np.testing.assert_allclose(contrast[['point_millinats', 'lower_millinats', 'upper_millinats']].astype(float),
                               [-30., -33., -27.])
    assert contrast['n_models_negative'] == 4
    assert rows.loc[('vds7', 'mix_wrong_word'), 'point_millinats'] == 20.
    assert not rows.loc[('vps7', 'final_minus_mix'), 'plotted']
    with pytest.raises(KeyError):
        mv.review_estimates(frame.iloc[1:])
    frame.loc[frame['contrast'].eq('shapley_gate'), 'point'] *= -1
    with pytest.raises(AssertionError, match='Shapley closure'):
        mv.review_estimates(frame)
