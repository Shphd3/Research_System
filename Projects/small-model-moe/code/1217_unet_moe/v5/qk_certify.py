"""Certify held-world stability and costs from sealed CPU evidence."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_evidence import SealedInputs


SEED, DRAWS = 121869, 20_000
LEVELS = (('95', .95), ('975', .975), ('bonferroni3', 1 - .05 / 3))
KINDS = {'v5_qk_direct': 'direct', 'v5_qk_tournament': 'tournament'}
PANELS = ('old_seen', 'old_held', 'tail_seen', 'tail_held')
IDENTITY = ('stream_sha256', 'data_manifest_sha256', 'data_sha256', 'warm_sha256',
            'warm_file_sha256', 'prior_sha256', 'condition_sha256')
BINARY = ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok', 'strict',
          'stable_mid', 'stable_first', 'stable_last3', 'terminal_mix', 'terminal_review')
SAVED_STABILITY = ('stable_mid', 'stable_first', 'terminal_mix', 'terminal_mix_k',
                   'terminal_review', 'terminal_review_k')
MEASURES = ('nll', 'accuracy', 'risk')
Q76_GUARDS = {'postpost', 'priorpost', 'postexpect', 'priorexpect', 'kprotect', 'gprotect'}
PROFILE_GUARDS = {'kguard', 'knear', 'kclean'} | Q76_GUARDS
OPTIONAL_REVIEW_METRICS = ('tail_review_correct_to_wrong', 'tail_review_before_correct',
                           'tail_review_correct_to_wrong_rate', 'tail_joint_risk', 'tail_post_risk', 'review_dr')
CHANNEL_GUARDS = {'single', 'recent', 'zsingle'}


class AuditInputs(SealedInputs):
    """Record actual reads and verify each upstream binding against its manifest."""

    def __init__(self, root):
        super().__init__(root.resolve())
        self.documents = {}

    def document(self, path, kind, expected=None):
        path = (self.root / path).resolve().relative_to(self.root)
        if path not in self.documents:
            value = json.loads(self.read(path, kind, expected))
            self.documents[path] = value, self.hashes[-1]['sha256']
        value, digest = self.documents[path]
        if expected is not None:
            assert digest == expected, path
        return value

    def parent(self, tag):
        return self.document(Path('analysis') / tag / 'manifest.json', 'manifest')

    def member(self, tag, parent, name):
        return self.read(Path('analysis') / tag / name, 'member', parent['files'][name])

    def upstream(self, parent, role, kind):
        binding = parent['inputs'][role]
        path = (self.root / binding['path']).resolve().relative_to(self.root)
        manifest = self.document(path, 'upstream_manifest', binding['sha256'])
        assert manifest['kind'] == kind
        assert all(manifest['files'][name] == digest for name, digest in binding['files'].items())
        return path.parent, manifest, binding


def csv_frame(raw, **options):
    return pd.read_csv(BytesIO(raw), float_precision='round_trip', **options)


def cohort(worlds, expected):
    assert len(worlds) == len(set(worlds)) and set(worlds) == set(expected), (worlds, expected)


def validate_spec(spec):
    seed = spec.get('bootstrap_seed', SEED)
    assert type(seed) is int and seed >= 0
    worlds, arms = spec['worlds'], spec['arms']
    assert worlds and len(worlds) == len(set(worlds))
    assert arms and len(arms) == len(set(arms))
    for arm in arms:
        label, policy = arm.split('/')
        assert label.isidentifier() and policy in ('live', 'event', 'slow')
    pairs = [tuple(pair) for pair in spec['pairs']]
    assert pairs and len(pairs) == len(set(pairs))
    for a, b in pairs:
        assert a != b and a in arms and b in arms


class Origins:
    def __init__(self, inputs, parent):
        self.inputs = inputs
        self.source_dir, self.source, self.source_binding = inputs.upstream(parent, 'source', 'v5_qk_run')
        self.data_dir, self.data, self.data_binding = inputs.upstream(parent, 'dataset', 'v5_qk_evidence')
        assert self.source['data_manifest_sha256'] == self.data_binding['sha256']
        assert self.source['data_asset'] == self.data['id']
        self.source_rows = {(r['world'], r['label']): r for r in self.source['records']}
        self.data_rows = {r['world']: r for r in self.data['records']}
        assert len(self.source_rows) == len(self.source['records'])
        assert len(self.data_rows) == len(self.data['records'])

    def check(self, row):
        world = int(row['world'])
        record = self.source_rows[world, row['source_label']]
        item = self.data_rows[world]
        member = f"train/{record['dir']}/config.json"
        cfg = self.inputs.document(self.source_dir / member, 'upstream_config', self.source_binding['files'][member])
        assert (cfg['world'], cfg['arm']['label']) == (world, row['source_label'])
        assert (row['source'], row['data']) == (self.source_dir.name, self.data_dir.name)
        assert row['source_manifest_sha256'] == self.source_binding['sha256']
        assert row['data_manifest_sha256'] == cfg['data_manifest_sha256'] == self.data_binding['sha256']
        assert item['file'] == f'w{world}.npz'
        assert row['data_sha256'] == cfg['data_file_sha256'] == item['sha'] == self.data_binding['files'][item['file']]
        assert row['stream_sha256'] == cfg['stream_sha256'] == record['stream_sha256']
        assert row['warm_sha256'] == cfg['warm_sha256'] == record['warm_sha256']
        assert row['warm_file_sha256'] == self.source_binding['files'][cfg['warm_checkpoint']]
        assert row['prior_sha256'] == cfg['prior_checkpoint_sha256'] == self.source_binding['files'][cfg['prior_checkpoint']]
        assert row['condition_sha256'] == cfg['condition_init_sha256']


def admission_case(mode, admitted, batch):
    if mode in PROFILE_GUARDS:
        if admitted == 0:
            return 'none'
        return 'all' if admitted == batch else 'mixed'
    if mode in CHANNEL_GUARDS and admitted == 0:
        return 'none'
    return 'active'


def remember(table, key, value):
    assert table.setdefault(key, value) == value, key


def zero_admission_mac(mode, zero, forward, first_update_mac, saved_mac):
    mac = zero['mac']
    assert zero['admitted'] == 0 and zero['forced_public'] is True
    assert mac == saved_mac == sum(zero['mac_by_operator'].values())
    assert zero['delta_vs_real_update_mac'] == mac - first_update_mac
    fields = {'forward', 'backward_mac'}
    present = fields & zero.keys()
    if mode in PROFILE_GUARDS or present:
        assert present == fields
        assert zero['forward']['mac'] == forward and mac == forward + zero['backward_mac']
    return mac


def partial_admission_mac(partial, forward, first_update_mac, batch):
    mac = partial['mac']
    assert 0 < partial['admitted'] < batch
    assert partial['forward']['mac'] == forward and mac == forward + partial['backward_mac']
    assert mac == sum(partial['mac_by_operator'].values())
    assert partial['delta_vs_real_update_mac'] == mac - first_update_mac
    return mac


class Profiles:
    def __init__(self):
        self.warm = {}
        self.forward = {}
        self.selected = {}
        self.update = {}
        self.probe = {}
        self.identities = {}

    def load(self, inputs, tag, report):
        parent = inputs.parent(tag)
        assert parent['kind'] == 'v5_qk_traces'
        origins = Origins(inputs, parent)
        summary = csv_frame(inputs.member(tag, parent, 'summary.csv')).set_index(['world', 'label'], verify_integrity=True)
        onset = csv_frame(inputs.member(tag, parent, 'onset.csv')).set_index(['world', 'label', 'k'], verify_integrity=True)
        profiles = json.loads(inputs.member(tag, parent, 'profiles.json'))
        settings = parent['settings']
        worlds = settings['options']['worlds']
        labels = [arm['label'] for arm in settings['recipe']]
        count = settings['mix_updates']
        assert set(summary.index) == {(w, label) for w in worlds for label in labels}
        assert set(onset.index) == {(w, label, k) for w, label in summary.index for k in range(count + 1)}
        cohort([int(world) for world in profiles], worlds)
        for (world, label), row in summary.iterrows():
            mode = row['mode']
            world_profile = profiles[str(world)]
            profile = world_profile['arms'][label]
            identity = profile['identity']
            assert (identity['world'], identity['label'], identity['mode']) == (world, label, mode)
            assert all(identity[key] == row[key] for key in (*IDENTITY, 'fork_sha256', 'recipe_sha256'))
            origins.check(identity)
            remember(self.identities, world, tuple(row[key] for key in IDENTITY))
            warm = world_profile['warm']['warmed']['update']['mac']
            assert warm == row['warm_train_matmul_mac_per_batch']
            remember(self.warm, 'update', warm)
            selected = profile['t0']['selected']['mac']
            assert selected == profile['last_hard']['selected']['mac'] == row['selected_hard_mac_per_batch']
            assert selected == report.BATCH * row['infer_mac_per_example']
            remember(self.selected, mode, selected // report.BATCH)
            forward = row['train_forward_mac_per_example'] * report.BATCH
            remember(self.forward, mode, forward)
            assert len(profile['steps']) == row['replayed_updates'] == count
            measured = onset.loc[world, label].sort_index()
            assert measured.iloc[0]['step'] == report.WARM
            deltas = []
            previous = measured.iloc[0]
            for k, block in enumerate(profile['steps'], 1):
                check = measured.loc[k]
                op = block['update']
                assert (block['k'], block['step'], check['step']) == (k, report.WARM + k, report.WARM + k)
                assert block['forward']['mac'] == check['batch_forward_mac'] == forward
                assert op['mac'] == check['batch_update_mac'] == forward + block['backward_mac']
                assert block['backward_mac'] == check['batch_backward_mac']
                for key in ('model_sha256', 'adam_sha256'):
                    assert op['before'][key] == check[f'{key}_before'] == previous[f'{key}_after']
                    assert op['after'][key] == check[f'{key}_after']
                assert check['extra_forward_mac'] == check['probed'] == 0
                case = admission_case(mode, check['admitted'], report.BATCH)
                remember(self.update, (mode, case), op['mac'])
                deltas.append(op['mac'])
                previous = check
            assert (row['first_update_mac'], row['fourth_update_mac'], row['prefix_update_mac']) == (
                deltas[0], deltas[3], sum(deltas))
            if mode in PROFILE_GUARDS | CHANNEL_GUARDS:
                zero = profile['zero_admitted']
                assert zero['step'] == report.WARM + 1
                zero_mac = zero_admission_mac(mode, zero, forward, deltas[0], row['zero_admit_update_mac'])
                remember(self.update, (mode, 'none'), zero_mac)
            if mode in PROFILE_GUARDS:
                partial = profile['partial_admitted']
                assert partial['step'] == report.WARM + 1
                partial_mac = partial_admission_mac(partial, forward, deltas[0], report.BATCH)
                remember(self.update, (mode, 'mixed'), partial_mac)
            if mode == 'recent':
                probe = profile['feedback_probes']
                per_example = probe['probe_mac_per_example']
                assert per_example == row['probe_forward_mac_per_example']
                cases = {case['probed']: case for case in probe['cases']}
                assert set(cases) == {0, 1, 2, 12, report.BATCH} and len(cases) == len(probe['cases'])
                baseline = cases[0]['mac']
                for n, case in cases.items():
                    assert case['recoverable'] == n
                    assert case['mac'] - baseline == case['extra_mac'] == n * per_example
                remember(self.update, (mode, 'active'), baseline)
                remember(self.probe, mode, per_example)


def curve_audit(curves, saved, stability):
    report = stability.report
    rows = curves.set_index(['step', 'panel', 'e'], verify_integrity=True).sort_index()
    expected = {(step, panel, e) for step in report.OLD_STEPS
                for panel in (PANELS if step in report.BOUNDARIES else ('old_seen',)) for e in range(4)}
    actual = set(rows.index)
    assert expected <= actual
    extra = actual - expected
    assert all(report.WARM < step <= report.REVIEW_GRID[-1] and step not in report.OLD_STEPS
               and panel == 'old_seen' and e in range(4) for step, panel, e in extra)
    assert rows['n'].eq(report.EVAL_ROWS).all()
    assert rows['tokens'].eq(rows.index.get_level_values('step') * report.BATCH).all()
    assert np.isfinite(rows[list(MEASURES)].to_numpy()).all()
    outcome, scheduled = stability.recount(curves)
    stability.check_saved(outcome, saved, strict_saved=True)
    for key in SAVED_STABILITY:
        assert saved[key] == outcome[key], key
    review_risk = ('review_dr', 'tail_joint_risk', 'tail_post_risk')
    if all(key in saved and np.isfinite(saved[key]) for key in review_risk):
        delta, joint_risk, post_risk = (saved[key] for key in review_risk)
        np.testing.assert_allclose(delta, post_risk - joint_risk, atol=1e-12, rtol=0., err_msg='review_dr')
    joint = report.WARM + stability.LIMIT
    final = report.REVIEW_GRID[-1]
    tail = scheduled.loc[scheduled['e'].ne(0)]
    result = dict(**outcome, hit_miss=not outcome['hit'], strict_miss=not outcome['strict'],
                  terminal_mix_miss=not outcome['terminal_mix'], terminal_review_miss=not outcome['terminal_review'])
    for name, mask in (('joint', tail['step'].eq(joint)), ('post', tail['step'].eq(final)),
                       ('review_grid', tail['step'].isin(report.REVIEW_GRID))):
        for metric in MEASURES:
            result[f'old_seen_tail_{name}_mean_{metric}'] = tail.loc[mask, metric].mean()
    for panel in ('old_held', 'tail_held'):
        for name, step in (('joint', joint), ('post', final)):
            group = rows.loc[(step, panel), :].loc[1:3]
            for metric in MEASURES:
                result[f'{panel}_rare_{name}_mean_{metric}'] = group[metric].mean()
    mix = tail.loc[tail['step'].between(report.WARM + 1, joint)]
    result['old_seen_tail_mix_peak_worst_accuracy'] = mix.groupby('step')['accuracy'].min().max()
    extra_common = [key for key in sorted(extra) if key[2] == 0]
    return result, rows.loc[sorted(expected)].reset_index(), rows.loc[extra_common].reset_index()


def rates_from(row):
    q = row['q']
    return dict(q=json.loads(q) if isinstance(q, str) else q, a=row['a'], v=row['v'])


def check_state(inputs, tag, parent, group, prefix):
    evidence = json.loads(inputs.member(tag, parent, prefix + '/evidence.json'))
    assert set(group['policy']) == {'live', 'event', 'slow'} and len(group) == 3
    assert group['inference'].eq('hard').all()
    identity = evidence['identity']
    recipe = evidence['recipe']
    for row in group.to_dict('records'):
        assert all(row[key] == identity[key] for key in identity)
        assert recipe == dict(label=row['label'], mode=row['mode'], **rates_from(row))
        assert row['recipe_sha256'] == parent['recipe_sha256']
        for end, stamp in evidence['endpoints'].items():
            for key in ('live_sha256', 'live_file_sha256', 'adam_sha256', 'shadow_file_sha256'):
                assert row[f'{end}_{key}'] == stamp[key]
            assert stamp['live_file_sha256'] == parent['files'][f'{prefix}/{end}.pt']
            assert stamp['shadow_file_sha256'] == parent['files'][f'{prefix}/{end}_shadow.pt']
            policy = stamp['policies'][row['policy']]
            assert policy['weights_sha256'] == row[f'{end}_weights_sha256']
            overlay = row[f'{end}_overlay_sha256']
            assert pd.isna(overlay) if policy['overlay_sha256'] is None else overlay == policy['overlay_sha256']
        assert evidence['endpoints'].keys() == {'joint', 'final'}
    return evidence


def load_updates(inputs, tag, parent, prefix, kind, mode):
    if kind == 'direct':
        return csv_frame(inputs.member(tag, parent, prefix + '/updates.csv'))
    raw = inputs.member(tag, parent, prefix + '/updates.npz')
    keys = ('step', 'tokens', 'admitted', 'probed', 'recoverable', 'extra_forward_mac',
            'gate_write', 'condition_steps', 'value_steps', 'replay_seconds', 'event_ema_seconds', 'slow_ema_seconds')
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        fields = {key: archive[key] for key in keys}
        if mode in Q76_GUARDS:
            fields.update(lr_c=archive['lr_c'], lr_v=archive['lr_v'],
                          lr_q=archive['lr_q'].tolist(), qk_steps=archive['qk_steps'].tolist())
    return pd.DataFrame(fields)


def check_q76_clocks(updates, mode, admitted, writes):
    gate_enabled = updates['lr_c'].to_numpy() != 0.
    np.testing.assert_array_equal(writes, gate_enabled & ((admitted > 0) | (mode == 'kprotect')))
    value_enabled = updates['lr_v'].to_numpy() != 0.
    np.testing.assert_array_equal(updates['value_steps'], value_enabled.cumsum())
    advancing = np.asarray(updates['lr_q'].tolist()) != 0.
    advancing[:, 0] = False
    # Each private route has positive posterior load on these synthetic batches.
    # Gate-only protection bases K eligibility on the full batch.
    if mode != 'gprotect':
        advancing &= admitted[:, None] > 0
    np.testing.assert_array_equal(updates['qk_steps'].tolist(), advancing.cumsum(axis=0))


def cost_trace(updates, mode, kind, profiles, report):
    batch = report.BATCH
    steps = np.arange(report.WARM + 1, report.REVIEW_GRID[-1] + 1)
    np.testing.assert_array_equal(updates['step'], steps)
    np.testing.assert_array_equal(updates['tokens'], steps * batch)
    clock = 'condition_write' if kind == 'direct' else 'gate_write'
    writes = updates[clock].to_numpy()
    assert np.isin(writes, (0, 1)).all()
    np.testing.assert_array_equal(updates['condition_steps'], writes.cumsum())
    for policy in ('event', 'slow'):
        ema = updates[f'{policy}_ema_seconds'].to_numpy()
        assert np.isfinite(ema).all() and (ema >= 0).all() and (ema[writes == 0] == 0).all()
    elapsed = updates['step_seconds' if kind == 'direct' else 'replay_seconds'].to_numpy()
    assert np.isfinite(elapsed).all() and (elapsed >= 0).all()
    if kind == 'direct':
        matrix = np.full(len(steps), profiles.update[mode, 'active'], dtype=np.int64)
        return pd.DataFrame(dict(update_seconds=elapsed, writes=writes, matrix=matrix)).cumsum()
    admitted, probes, credits, extra = (updates[key].to_numpy() for key in
                                        ('admitted', 'probed', 'recoverable', 'extra_forward_mac'))
    assert ((0 <= admitted) & (admitted <= batch)).all()
    assert ((0 <= credits) & (credits <= probes) & (probes <= batch)).all()
    if mode == 'recent':
        assert not probes[:96].any() and not probes[report.MIX_GRID[-1]:].any()
        np.testing.assert_array_equal(extra, probes * profiles.probe[mode])
    else:
        assert not probes.any() and not extra.any()
    if mode in Q76_GUARDS:
        check_q76_clocks(updates, mode, admitted, writes)
    matrix = np.array([profiles.update[mode, admission_case(mode, n, batch)] for n in admitted], dtype=np.int64)
    return pd.DataFrame(dict(update_seconds=elapsed, writes=writes, matrix=matrix + extra,
                             probes=probes, credits=credits, extra=extra)).cumsum()


def costs(saved, updates, trace, evidence, profiles, report, kind):
    mode, policy = saved['mode'], saved['policy']
    assert profiles.selected[mode] == saved['forward_mac_per_example']
    train_forward = profiles.forward[mode]
    forward_per_example = saved['forward_mac_per_example' if kind == 'direct' else 'train_forward_mac_per_example']
    assert train_forward == forward_per_example * report.BATCH
    warm_matrix = report.WARM * profiles.warm['update']
    aux_matrix = saved['aux_train_matmul_mac']
    combined = warm_matrix + aux_matrix
    warm_seconds, prior_seconds = saved['warm_seconds'], saved['prior_seconds']
    starts = evidence['ema_init_seconds']
    result = dict(warm_train_matmul_mac=warm_matrix, selected_mac_per_query=profiles.selected[mode],
                  train_forward_mac_per_update=train_forward,
                  condition_updates=int(trace.iloc[-1]['writes']), value_updates=int(updates.iloc[-1]['value_steps']))
    if kind == 'direct':
        result['nominal_active_train_params'] = saved['nominal_active_params']
    for (profile_mode, case), mac in profiles.update.items():
        if profile_mode == mode:
            result[f'train_matmul_mac_per_update_{case}'] = mac
    cuts = (('at_k', int(saved['restricted_k'])), ('at_terminal_review_k', int(saved['terminal_review_k'])),
            ('mix', report.MIX_GRID[-1]), ('full', len(trace)))
    for suffix, stop in cuts:
        row = trace.iloc[stop - 1]
        ema = 0. if policy == 'live' else starts[policy] + math.fsum(updates[f'{policy}_ema_seconds'].iloc[:stop])
        seconds = warm_seconds + prior_seconds + row['update_seconds'] + ema
        observed = (report.WARM + stop) * report.BATCH
        probes, credits, extra = (0, 0, 0) if kind == 'direct' else (int(row['probes']), int(row['credits']), int(row['extra']))
        events = observed + saved['aux_targets'] + credits
        forward = saved['warm_forward_mac'] + saved['aux_forward_mac'] + stop * train_forward + extra
        if kind == 'tournament' or suffix != 'at_terminal_review_k':
            np.testing.assert_allclose([seconds, row['update_seconds'], ema],
                                       [saved[f'{x}_{suffix}'] for x in ('seconds', 'update_seconds', 'ema_seconds')],
                                       rtol=1e-10, atol=1e-10)
            assert (observed, events, forward) == tuple(saved[f'{x}_{suffix}'] for x in
                                                       ('observed_examples', 'total_supervision_events', 'forward_mac'))
            if kind == 'tournament':
                assert (probes, credits, extra, row['writes']) == tuple(saved[f'{x}_{suffix}'] for x in
                                                                      ('probes', 'credits', 'probe_forward_mac', 'gate_writes'))
                assert saved[f'ema_updates_{suffix}'] == (0 if policy == 'live' else row['writes'])
        result.update({f'{key}_{suffix}': value for key, value in dict(
            train_matmul_mac=combined + int(row['matrix']), main_train_matmul_mac=int(row['matrix']),
            mean_main_train_matmul_mac_per_update=row['matrix'] / stop, seconds=seconds,
            update_seconds=row['update_seconds'], ema_seconds=ema, observed_examples=observed,
            total_supervision_events=events, forward_mac=forward, probes=probes, credits=credits,
            probe_forward_mac=extra, gate_writes=int(row['writes']),
            ema_updates=0 if policy == 'live' else int(row['writes'])).items()})
    return result


def collect(inputs, tags, profiles, spec, stability):
    wanted = {tuple(arm.split('/')) for arm in spec['arms']}
    worlds = spec['worlds']
    rows, learning, extras = [], [], []
    selected = set()
    data_identity = {}
    for tag in tags:
        parent = inputs.parent(tag)
        kind = KINDS[parent['kind']]
        origins = Origins(inputs, parent)
        cohort(parent['settings']['options']['worlds'], worlds)
        runs = csv_frame(inputs.member(tag, parent, 'runs.csv'))
        assert set(runs['world']) == set(worlds)
        runs.set_index(['world', 'label', 'policy'], verify_integrity=True)
        recipes = {arm['label']: arm for arm in parent['settings']['recipe']}
        assert len(recipes) == len(parent['settings']['recipe'])
        recipes_sha = parent['recipe_sha256']
        recipe_bytes = inputs.member(tag, parent, 'src/recipe.json')
        assert inputs.hashes[-1]['sha256'] == recipes_sha
        assert json.loads(recipe_bytes) == parent['settings']['recipe']
        columns = ['world', 'label', 'policy', 'inference', 'step', 'tokens', 'panel', 'e', 'n', *MEASURES]
        curves = csv_frame(inputs.member(tag, parent, 'curves.csv'), usecols=columns)
        assert set(curves['world']) == set(worlds)
        labels = {label for label, policy in wanted if label in recipes}
        curves = curves.loc[curves['label'].isin(labels)]
        blocks = curves.groupby(['world', 'label', 'policy'], sort=False)
        for (world, label), group in runs.loc[runs['label'].isin(labels)].groupby(['world', 'label'], sort=False):
            prefix = f'w{world}/{label}'
            evidence = check_state(inputs, tag, parent, group, prefix)
            assert evidence['recipe'] == recipes[label]
            identity = evidence['identity']
            mode = recipes[label]['mode']
            origins.check(identity)
            hashes = tuple(identity[key] for key in IDENTITY)
            remember(data_identity, world, hashes)
            if world in profiles.identities:
                assert hashes == profiles.identities[world], world
            updates = load_updates(inputs, tag, parent, prefix, kind, mode)
            trace = cost_trace(updates, mode, kind, profiles, stability.report)
            for saved in group.to_dict('records'):
                policy = saved['policy']
                if (label, policy) not in wanted:
                    continue
                arm = f'{label}/{policy}'
                assert (arm, world) not in selected
                selected.add((arm, world))
                curve = blocks.get_group((world, label, policy))
                assert curve['inference'].eq('hard').all()
                outcome, scheduled, extra = curve_audit(curve, saved, stability)
                budget = costs(saved, updates, trace, evidence, profiles, stability.report, kind)
                rows.append(dict(saved, **dict(outcome, **budget), arm=arm, archive=tag))
                learning.append(scheduled.assign(arm=arm, world=world))
                if not extra.empty:
                    extras.append(extra.assign(arm=arm, world=world))
    assert selected == {(arm, world) for arm in spec['arms'] for world in worlds}
    index = pd.MultiIndex.from_product((spec['arms'], worlds), names=['arm', 'world'])
    frame = pd.DataFrame(rows).set_index(['arm', 'world'], verify_integrity=True).loc[index].reset_index()
    return frame, learning_table(learning), learning_table(extras) if extras else None


def learning_table(blocks):
    rows = pd.concat(blocks, ignore_index=True)
    return rows.groupby(['arm', 'step', 'tokens', 'panel', 'e'], sort=True).agg(
        worlds=('world', 'size'), eval_examples_per_world=('n', 'first'),
        **{key: (key, 'mean') for key in MEASURES}).reset_index().rename(columns={'tokens': 'elapsed_examples'})


def mcnemar(a_only, b_only):
    n = a_only + b_only
    if a_only == b_only:
        return 1.
    low = min(a_only, b_only)
    if 2 * low + 1 == n:
        return 1.
    return 2 * sum(math.comb(n, k) for k in range(low + 1)) / (2 ** n)


def intervals(draws):
    fields = dict(valid_draws=len(draws))
    for name, level in LEVELS:
        bounds = np.percentile(draws, [50 * (1 - level), 50 * (1 + level)]) if len(draws) else (None, None)
        fields.update({f'lower_{name}': bounds[0], f'upper_{name}': bounds[1]})
    return fields


def resample_counts(samples):
    """Count each world's multiplicity in each paired draw."""
    counts = np.zeros(samples.shape, dtype=np.float64)
    np.add.at(counts, (np.arange(len(samples))[:, None], samples), 1)
    return counts


def estimate(values, weights):
    means = (weights @ values) / len(values)
    return dict(estimate=values.mean(), n=len(values), **intervals(means))


def terminal_subset(a, b, weights):
    mask_a, mask_b = (arm['terminal_review'].to_numpy(dtype=bool) for arm in (a, b))
    delta = (a['terminal_review_k'] - b['terminal_review_k']).to_numpy()
    strata = {'both': mask_a & mask_b, 'a_only': mask_a & ~mask_b,
              'b_only': ~mask_a & mask_b, 'neither': ~mask_a & ~mask_b}
    fields = {f'{name}_n': int(mask.sum()) for name, mask in strata.items()}
    fields.update({f'{name}_delta_sum': int(delta[mask].sum()) for name, mask in strata.items()})
    both = strata['both']
    counts = weights @ both
    present = counts > 0
    totals = weights @ np.where(both, delta, 0)
    return dict(metric='terminal_review_k', statistic='both_successful_delta', n=int(both.sum()),
                estimate=delta[both].mean() if both.any() else None,
                **intervals(totals[present] / counts[present]), **fields)


def arm_table(frame):
    rows = []
    for arm, block in frame.groupby('arm', sort=False):
        row = dict(arm=arm, worlds=len(block))
        for key, values in block.drop(columns=['world']).items():
            if pd.api.types.is_numeric_dtype(values):
                row[f'{key}_mean'] = values.mean()
                row[f'{key}_n'] = values.count()
                if key in BINARY or key.endswith('_miss'):
                    row[f'{key}_count'] = int(values.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(frame, spec, draws=DRAWS):
    worlds = spec['worlds']
    seed = spec.get('bootstrap_seed', SEED)
    weights = resample_counts(np.random.default_rng(seed).integers(len(worlds), size=(draws, len(worlds))))
    indexed = frame.set_index(['arm', 'world'], verify_integrity=True)
    rows = []
    for a_name, b_name in spec['pairs']:
        a, b = (indexed.loc[name].loc[worlds] for name in (a_name, b_name))
        for field in IDENTITY:
            assert a[field].equals(b[field]), (a_name, b_name, field)
        key = dict(a=a_name, b=b_name, seed=seed, draws=draws)
        for metric in BINARY:
            lhs, rhs = (arm[metric].to_numpy(dtype=bool) for arm in (a, b))
            a_only, b_only = int((lhs & ~rhs).sum()), int((rhs & ~lhs).sum())
            rows.append(dict(**key, metric=metric, statistic='delta',
                             **estimate(lhs.astype(float) - rhs, weights),
                             a_only_n=a_only, b_only_n=b_only, both_n=int((lhs & rhs).sum()),
                             neither_n=int((~lhs & ~rhs).sum()), mcnemar_p=mcnemar(a_only, b_only)))
        timing = ('restricted_k', 'terminal_mix_k', 'terminal_review_k')
        quality = [name for name in a if (name.startswith(('old_seen_tail_', 'old_held_rare_', 'tail_held_rare_'))
                   or name.startswith('tail_joint_worst_') or name.startswith('tail_post_worst_'))]
        accounting = [f'{metric}_{cut}' for metric in ('observed_examples', 'total_supervision_events',
                      'train_matmul_mac', 'forward_mac', 'seconds', 'update_seconds')
                      for cut in ('at_k', 'at_terminal_review_k', 'full')]
        for metric in (*timing, *quality, *accounting, 'selected_mac_per_query'):
            lhs, rhs = (arm[metric].to_numpy(dtype=float) for arm in (a, b))
            assert np.isfinite(lhs).all() and np.isfinite(rhs).all(), metric
            rows.append(dict(**key, metric=metric, statistic='delta', **estimate(lhs - rhs, weights)))
            zeros = int((rhs == 0).sum())
            ratio = (dict(n=len(rhs), estimate=None, **intervals([])) if zeros else estimate(lhs / rhs, weights))
            rows.append(dict(**key, metric=metric, statistic='mean_paired_ratio', zero_denominators=zeros, **ratio))
        for metric in OPTIONAL_REVIEW_METRICS:
            if metric in a and metric in b:
                lhs, rhs = (arm[metric].to_numpy(dtype=float) for arm in (a, b))
                if np.isfinite(lhs).all() and np.isfinite(rhs).all():
                    rows.append(dict(**key, metric=metric, statistic='delta', **estimate(lhs - rhs, weights)))
        rows.append(dict(**key, **terminal_subset(a, b, weights)))
    return pd.DataFrame(rows)


def run(args):
    import meeting_stability as stability
    import universal as u

    tags = [args.tag, *args.inputs, *args.profiles]
    assert all(tag.isidentifier() for tag in tags) and len(tags) == len(set(tags))
    out = u.ROOT / 'analysis' / args.tag
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    inputs = AuditInputs(u.ROOT)
    spec_path = args.spec.resolve()
    spec_bytes = inputs.read(spec_path, 'spec')
    spec = json.loads(spec_bytes)
    validate_spec(spec)
    profiles = Profiles()
    for tag in args.profiles:
        profiles.load(inputs, tag, stability.report)
    frame, learning, extras = collect(inputs, args.inputs, profiles, spec, stability)
    tables = dict(world=frame, arms=arm_table(frame), pairs=paired_table(frame, spec), learning=learning)
    if extras is not None:
        tables['unscheduled_common'] = extras
    script_dir = Path(__file__).resolve().parent
    source_paths = (Path(__file__).resolve(), script_dir / 'test_qk_certify.py', Path(stability.__file__).resolve(),
                    Path(stability.report.__file__).resolve(), script_dir / 'meeting_evidence.py', Path(u.__file__).resolve())
    source_bytes = {path.name: inputs.read(path, 'source') for path in source_paths}
    source_hashes = {Path(row['file']).name: row['sha256'] for row in inputs.hashes if row['kind'] == 'source'}
    settings = dict(spec=spec, input_tags=args.inputs, profile_tags=args.profiles,
                    seed=spec.get('bootstrap_seed', SEED), draws=DRAWS,
                    intervals=dict(LEVELS), stability=stability.DEFINITIONS,
                    matrix_cost='Warm update MAC times warm steps plus auxiliary training matrix MAC and post-fork matrix updates. Use measured base MAC by mode and admission branch, plus actual paid probe forward MAC. Selected inference MAC uses the measured one-route path.',
                    clocks='Inclusive cutoffs use warm and prior seconds plus the observed update seconds and selected EMA initialization and writes.',
                    parameters='Direct modes use the same nominal active parameter count for training and deployment. Tied counts one logical Q/K bank. A training batch can address multiple stored Q/K banks.',
                    ratios='Mean of paired A/B ratios across the full cohort. Report undefined if any B is zero.',
                    both_successful='Terminal review delta conditional on both succeeding. Resample full paired worlds and retain jointly successful entries within each draw. Empty draws have no conditional estimate.',
                    learning='Equal weight per world for each recorded panel, function and scheduled step. Unscheduled common points have a separate table with the number of recorded worlds.')
    out.mkdir(parents=True, exist_ok=False)
    source = out / 'src'
    source.mkdir()
    for name, raw in source_bytes.items():
        (source / name).write_bytes(raw)
    (source / 'spec.json').write_bytes(spec_bytes)
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    u.save(out / 'settings.json', settings)
    u.save(out / 'inputs.json', inputs.hashes)
    u.seal(out, dict(kind='v5_qk_certify', settings=settings, inputs=inputs.hashes, sources=source_hashes,
                     spec_sha256=next(row['sha256'] for row in inputs.hashes if row['kind'] == 'spec')))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--profiles', nargs='+', required=True)
    parser.add_argument('--spec', type=Path, required=True)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
