from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

import meeting_profile as study


WORLDS = (173701, 173702)


def fixture_records():
    records, mappings = [], []
    for world, rules in zip(WORLDS, ((1, 2), (2, 3)), strict=True):
        taught = {rules[0]: 0, rules[1]: 39}
        novel = {rules[0]: [13, 14, 25, 26], rules[1]: [52, 53, 64, 65]}
        overlap = {rules[0]: [1, 2, 12, 24], rules[1]: [40, 41, 51, 63]}
        counts = [128 if pair in taught.values() else 0 for pair in range(144)]
        record = dict(world=world, rules=list(rules), taught_pairs=list(taught.values()),
                      review_pair_counts=counts, historical_pair_counts=[1] * 144,
                      training_sha256=f'train-{world}', past_inputs_sha256=f'past-{world}',
                      joint_file_sha256=f'joint-{world}', table_disjoint=True, exact_initial_gate=True,
                      evaluation={})
        records.append(record)
        for panel, rule in sorted(study.panel_keys(record)):
            pairs = {'taught': [taught[rule]] if rule in taught else [], 'novel': novel.get(rule),
                     'novel_local': novel.get(rule), 'overlap': overlap.get(rule),
                     'stable': [95], 'old_tail': [95 + rule]}[panel]
            repeat = study.N // len(pairs)
            record['evaluation'][f'{panel}/{rule}'] = dict(pair_order=pairs * repeat, sha256=f'{panel}-{rule}')
            for pair in pairs:
                a, b = divmod(pair, study.WORDS)
                mappings.append(dict(world=world, panel=panel, rule=rule, pair=pair, cue_a=a + 71, cue_b=b + 83,
                                     target_rule=study.target_rule(panel, rule), historical_held=False,
                                     past_count=1, new_training_count=counts[pair], evaluation_count=repeat))
    return records, pd.DataFrame(mappings)


def fixture_curves(records, conditions):
    rows = []
    for record in records:
        world = record['world']
        terminal = .98 if world == WORLDS[0] else .92
        for arm, rate in (study.REFERENCE, *conditions):
            for update in study.MARKS:
                for panel, rule in sorted(study.panel_keys(record)):
                    accuracy, nll = .10, 2.
                    if panel in ('stable', 'old_tail'):
                        accuracy, nll = .99, .3
                    if arm != 'freeze' and update:
                        if panel == 'taught':
                            accuracy = .98
                        if panel == 'novel':
                            accuracy = terminal if arm == 'function__blend' else .20
                            nll = .4 if rule == record['rules'][0] else .6
                        if panel == 'novel_local':
                            accuracy = .01
                    rows.append(dict(world=world, arm=arm, rate=rate, update=update, panel=panel, rule=rule,
                                     target_rule=study.target_rule(panel, rule), inference='hard', n=study.N,
                                     accuracy=accuracy, nll=nll, risk=nll - .1, old_accuracy=.1))
    return pd.DataFrame(rows)


def seal_bundle(root, tag, curves, mappings, records):
    bundle = root / 'analysis' / tag
    bundle.mkdir(parents=True, exist_ok=True)
    curves.to_csv(bundle / 'curves.csv', index=False)
    mappings.to_csv(bundle / 'mappings.csv', index=False)
    (bundle / 'world_audit.json').write_text(json.dumps(records), encoding='utf-8')
    hashes = {name: sha256((bundle / name).read_bytes()).hexdigest() for name in study.FILES}
    (bundle / 'manifest.json').write_text(json.dumps(dict(kind='v5_qk_profile', files=hashes)), encoding='utf-8')


@pytest.fixture
def archives(tmp_path):
    records, mappings = fixture_records()
    for tag, conditions in study.SOURCES.items():
        curves = fixture_curves(records, conditions).sample(frac=1, random_state=4)
        seal_bundle(tmp_path, tag, curves, mappings.iloc[::-1], records[::-1])
    return tmp_path, records, mappings


def test_equal_rule_and_world_means_and_paired_intervals(archives):
    root, _, _ = archives
    curves, hashes = study.load_sources(root, WORLDS)
    worlds, summary = study.aggregate(curves)
    end = summary.set_index(['arm', 'update']).loc['function__blend', 128]
    assert end['rate'] == .3 and end['n_worlds'] == 2 and end['n_pass'] == 1
    assert end['novel_accuracy'] == pytest.approx(.95)
    assert end['novel_nll'] == pytest.approx(.5)
    assert end['novel_local_accuracy'] == pytest.approx(.01)
    assert len(worlds.loc[worlds['arm'].eq('freeze')]) == 2 * len(study.MARKS)
    assert len(hashes) == 17 and hashes['sha256'].str.len().eq(64).all()
    paired = study.paired_intervals(worlds, WORLDS)
    assert set(paired['period']) == {'mean_8_16_32', 'update_128'} and len(paired) == 8
    np.testing.assert_allclose(paired['point'], .75)
    np.testing.assert_allclose(paired['lower'], .72)
    np.testing.assert_allclose(paired['upper'], .78)
    pd.testing.assert_frame_equal(paired, study.paired_intervals(worlds.iloc[::-1], WORLDS))


def test_pass_uses_each_worlds_frozen_start_and_both_retention_panels(archives):
    root, _, _ = archives
    curves, _ = study.load_sources(root, WORLDS)
    world, arm = WORLDS[0], 'function__blend'
    ids = curves.index
    for panel in ('stable', 'old_tail'):
        modified = curves.copy()
        drop = ((ids.get_level_values('world') == world) & (ids.get_level_values('arm') == arm)
                & (ids.get_level_values('update') == 128) & (ids.get_level_values('panel') == panel))
        modified.loc[drop, 'accuracy'] = .979
        _, summary = study.aggregate(modified)
        assert summary.set_index(['arm', 'update']).loc[(arm, 128), 'n_pass'] == 0


@pytest.mark.parametrize('fault', ['mark', 'rule', 'target_rule', 'duplicate'])
def test_reject_missing_or_wrong_curve_cells(fault):
    records, _ = fixture_records()
    arms = study.SOURCES['q41a']
    curves = fixture_curves(records, arms)
    if fault == 'mark':
        curves = curves.loc[curves['update'].ne(8)]
    elif fault == 'rule':
        curves = curves.drop(curves.index[(curves['panel'] == 'novel') & (curves['rule'] == 1)][0])
    elif fault == 'target_rule':
        curves.loc[curves['panel'].eq('novel_local'), 'target_rule'] = 1
    else:
        curves = pd.concat([curves, curves.iloc[:1]])
    with pytest.raises(ValueError if fault == 'duplicate' else AssertionError):
        study.select_curves(curves, arms, {row['world']: row for row in records})


@pytest.mark.parametrize('fault', ['order', 'overlap', 'same_digest'])
def test_paired_inputs_require_same_order_and_novel_cues(fault):
    records, mappings = fixture_records()
    evaluation = records[0]['evaluation']
    novel, local = evaluation['novel/1'], evaluation['novel_local/1']
    if fault == 'order':
        local['pair_order'] = local['pair_order'][1:] + local['pair_order'][:1]
    elif fault == 'same_digest':
        local['sha256'] = novel['sha256']
    else:
        a_taught = records[0]['taught_pairs'][0] // study.WORDS
        for panel, entry in (('novel', novel), ('novel_local', local)):
            entry['pair_order'] = [a_taught * study.WORDS + pair % study.WORDS if pair == 13 else pair
                                   for pair in entry['pair_order']]
            change = mappings['world'].eq(WORLDS[0]) & mappings['panel'].eq(panel) & mappings['pair'].eq(13)
            mappings.loc[change, ['pair', 'cue_a']] = [a_taught * study.WORDS + 1, a_taught + 71]
    with pytest.raises(AssertionError):
        study.verify_mappings(mappings, {row['world']: row for row in records})


@pytest.mark.parametrize('field', [*study.AUDIT_FIELDS, 'freeze'])
def test_reject_resealed_archive_disagreement(archives, field):
    root, original, mappings = archives
    records = deepcopy(original)
    curves = fixture_curves(records, study.SOURCES['q41c'])
    if field == 'evaluation':
        records[0]['evaluation']['novel/1']['sha256'] = 'different'
    elif field == 'freeze':
        curves.loc[curves['arm'].eq('freeze'), 'accuracy'] = .2
    else:
        records[0][field] = 'different'
    seal_bundle(root, 'q41c', curves, mappings, records)
    with pytest.raises(AssertionError):
        study.load_sources(root, WORLDS)


def test_reject_unsealed_edit_and_existing_target(archives, tmp_path):
    root, _, _ = archives
    path = root / 'analysis/q41a/mappings.csv'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(AssertionError, match='mappings.csv'):
        study.load_sources(root, WORLDS)
    out = tmp_path.parent / f'{tmp_path.name}-figures'
    out.mkdir()
    existing = out / '24_scope_summary.csv'
    other = out / '23_cost.svg'
    existing.write_bytes(b'earlier export')
    other.write_bytes(b'earlier figure')
    with pytest.raises(FileExistsError, match=existing.name):
        study.render(root, out)
    assert existing.read_bytes() == b'earlier export' and other.read_bytes() == b'earlier figure'
    assert set(out.iterdir()) == {existing, other}
