"""Audit the locked Q16 cohort and recombine frozen review endpoints on CPU."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import qk_aggregate as agg
import qk_aggregate_run as ar
import qk_confirmation as c1
import qk_data as data
import qk_recombine as rec
import qk_report as report
import qk_run as qr
import syn_confirm as sc
import syn_transfer as st


SOURCE, DATA, REPORT = 'q16a', 'v5c3', 'p16a'
SOURCE_REL, DATA_REL = 'v5/' + SOURCE, 'inputs/' + DATA
DATA_SHA = 'ccf7dd37a8b23141b822924d80bd12ee19d5979df190bab7b042dbd15f477adc'
WORLDS = tuple(range(173301, 173341))
RAW = tuple('shared tied tiedEqual fullOracle single full random isomorphic permuted ideal03 safe afree'.split())
DESIGNS = {
    'q16bk': ('afree', .08, '08'),
    'q16bk3': ('afree', .03, '03'),
    'q16bperm': ('permuted', .08, 'perm'),
    'q16biso': ('isomorphic', .08, 'iso'),
    'q16bran': ('random', .08, 'random'),
}
METHODS = {'qonly': 'q', 'kinit': 'k'}
REPLAY = ('q16bk', 'q16bk3')
PANELS = ('old_seen', 'tail_held')
SEED, DRAWS = 121816, 20000
RISK_ATOL = 1e-7
FLAGS = (*c1.FLAGS, 'miss', 'start_pass', 'start_warm_sha_equal')
RATIOS = ('answer_count_at_k', 'restricted_k', 'step_seconds_at_k', 'step_seconds_full',
          'forward_mac_at_k', 'forward_mac_full')
COMPARISONS = (
    ('q08', 'k08'),
    *((side + '08', base) for side in METHODS.values()
      for base in ('safe', 'afree', 'shared', 'full', 'ideal03', 'q03', 'k03',
                   side + 'perm', side + 'iso', side + 'random')),
)
RECOMBINE_METRICS = ('e0_risk', 'e0_accuracy', 'tail_risk', 'tail_accuracy',
                     'tail_worst_risk', 'tail_worst_accuracy', 'tail_ok', 'e0_protected',
                     *(f'tail_{key}' for key in rec.COUNTS), 'tail_lost_switch_fraction')


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def indexed(rows, key, expected):
    result = {key(row): row for row in rows}
    assert len(result) == len(rows) and result.keys() == expected, 'archive row identities'
    return result


def check_fields(saved, measured, *, risk_atol=0.):
    for key, value in measured.items():
        actual = saved[key]
        if isinstance(value, float):
            atol = risk_atol if key.endswith(('risk', 'nll', '_over_warm')) else 0.
            np.testing.assert_allclose(float(actual), value, atol=atol, rtol=0, err_msg=key)
        else:
            assert actual == ('' if value is None else str(value)), (key, actual, value)


def detail_row(row):
    values = {key: int(row[key]) for key in ('n', 'before_correct', 'stayed_correct',
                                             'correct_to_wrong', 'wrong_to_correct')}
    for mark in report.MARKS:
        values.update({f'{mark}_{key}': float(row[f'{mark}_{key}']) for key in report.STAT_FIELDS})
    assert values['n'] == data.EVAL_ROWS
    assert values['before_correct'] == values['stayed_correct'] + values['correct_to_wrong']
    assert values['before_correct'] == round(values['joint_accuracy'] * data.EVAL_ROWS)
    assert values['stayed_correct'] + values['wrong_to_correct'] == round(values['post_accuracy'] * data.EVAL_ROWS)
    return values


def panel_fields(details):
    """Equal function weights for scores, actual example counts for transitions."""
    result = {}
    for panel in qr.PANELS:
        for group, functions in (('e0', (0,)), ('tail', (1, 2, 3))):
            rows = [details[panel, e] for e in functions]
            prefix = f'{panel}_{group}'
            for mark in report.MARKS:
                for field in report.STAT_FIELDS:
                    key = f'{mark}_{field}'
                    result[f'{prefix}_{key}'] = float(np.mean([row[key] for row in rows]))
            for field in ('n', 'before_correct', 'stayed_correct', 'correct_to_wrong', 'wrong_to_correct'):
                result[f'{prefix}_review_{field}'] = sum(row[field] for row in rows)
    return result


def read_side_points(rows):
    expected = {(step, panel, e) for step in qr.OLD_STEPS for panel in ar.evaluation_panels(step) for e in range(4)}
    points = indexed(rows, lambda r: (int(r['step']), r['panel'], int(r['e'])), expected)
    for (step, _, _), row in points.items():
        assert int(row['tokens']) == step * data.BATCH and int(row['n']) == data.EVAL_ROWS
    return {key: dict(n=int(row['n']), **{field: float(row[field]) for field in report.STAT_FIELDS})
            for key, row in points.items()}


def review_summary(details):
    rows = [details['old_seen', e] for e in (1, 2, 3)]
    counts = {key: sum(row[key] for row in rows) for key in
              ('n', 'before_correct', 'stayed_correct', 'correct_to_wrong', 'wrong_to_correct')}
    n, before = counts['n'], counts['before_correct']
    assert n == 3 * data.EVAL_ROWS
    return dict(**counts, retained_rate=counts['stayed_correct'] / before if before else None,
                correct_to_wrong_rate=counts['correct_to_wrong'] / n, wrong_to_correct_rate=counts['wrong_to_correct'] / n)


def side_metrics(points, details, saved, metric_keys):
    """Recheck the curve and endpoint counts without reconstructing example masks from counts."""
    result = report.thresholds(points)
    for panel, e in details:
        for mark, step in zip(report.MARKS, qr.BOUNDARIES, strict=True):
            for field in report.STAT_FIELDS:
                assert details[panel, e][f'{mark}_{field}'] == points[step, panel, e][field]
    for mark, step in zip(report.MARKS, qr.BOUNDARIES, strict=True):
        result.update({f'e0_{mark}_{key}': points[step, 'old_seen', 0][key] for key in report.STAT_FIELDS})
        if mark == 'warm':
            continue
        for panel in qr.PANELS:
            prefix = 'tail' if panel == 'old_seen' else panel
            fields = ('risk', 'accuracy', 'attn_acc', 'attn_mass') if panel == 'old_seen' else ('risk', 'accuracy', 'attn_acc')
            for field in fields:
                result[f'{prefix}_{mark}_{field}'] = float(np.mean([points[step, panel, e][field] for e in (1, 2, 3)]))
        result[f'tail_{mark}_worst_risk'] = max(points[step, 'old_seen', e]['risk'] for e in (1, 2, 3))
        result[f'tail_{mark}_worst_accuracy'] = min(points[step, 'old_seen', e]['accuracy'] for e in (1, 2, 3))
    result['review_dr'] = result['tail_post_risk'] - result['tail_joint_risk']
    grid = [data.WARM + k for k in report.MIX_GRID]
    for field in ('accuracy', 'risk'):
        result[f'tail_mix_auc_{field}'] = float(np.mean([points[s, 'old_seen', e][field] for s in grid for e in (1, 2, 3)]))
    for name, steps in (('mix_peak', [data.WARM, *grid]), ('peak', qr.OLD_STEPS)):
        peak = max(points[s, 'old_seen', 0]['risk'] for s in steps)
        result[f'e0_{name}_risk'] = peak
        result[f'e0_{name}_risk_over_warm'] = peak - result['e0_warm_risk']
    result.update({f'tail_review_{k}': v for k, v in review_summary(details).items()})
    assert result.keys() == metric_keys
    check_fields(saved, result)
    derived = c1.confirmation(result)
    check_fields(saved, dict(joint_ok=derived['joint'], strict=derived['strict'], miss=not result['hit'],
                             answer_count_at_k=derived['answer_count_at_k']))
    return result


def rate_fields(q, gate, value):
    result = {}
    for phase, offset in (('ramp', 0), ('mix', 96), ('review', data.MIX)):
        result.update({f'{phase}_lr_q{i}': float(rate) for i, rate in enumerate(q[offset])})
        result.update({f'{phase}_lr_gate': float(gate[offset]), f'{phase}_lr_v': float(value[offset])})
    return result


def side_trace(path, cfg, options):
    trace = csv_rows(path)
    np.testing.assert_array_equal([int(row['step']) for row in trace], np.arange(data.WARM + 1, data.STEPS + 1))
    q = np.asarray([json.loads(row['lr_q']) for row in trace])
    gate = np.asarray([float(row['lr_c']) for row in trace])
    value = np.asarray([float(row['lr_v']) for row in trace])
    schedule = ar.update_schedule(cfg, options['lr'], options['gate_lr'], options['v_lr'])
    np.testing.assert_array_equal(q, [np.broadcast_to(item['lr_q'], (4,)) for item in schedule])
    np.testing.assert_array_equal(gate, [item['lr_c'] for item in schedule])
    np.testing.assert_array_equal(value, [item['lr_v'] for item in schedule])
    np.testing.assert_array_equal([float(row['lr_private_v']) for row in trace], 0.)
    return np.asarray([float(row['seconds']) for row in trace]), rate_fields(q, gate, value)


def side_costs(row, saved, raw, seconds):
    k = row['restricted_k']
    warm_seconds, prior_seconds = (float(saved[field]) for field in ('warm_seconds', 'prior_seconds'))
    np.testing.assert_allclose([warm_seconds, prior_seconds], [raw['warm_seconds'], raw['prior_step_seconds']], rtol=0, atol=1e-10)
    mix, review = seconds[:data.MIX].sum(), seconds[data.MIX:].sum()
    np.testing.assert_allclose([mix, review, mix + review, warm_seconds + prior_seconds + mix + review],
                               [float(saved[key]) for key in ('mix_seconds', 'review_seconds', 'main_seconds', 'logical_seconds_with_prior')],
                               rtol=0, atol=1e-10)
    mac = int(saved['train_forward_mac_per_example'])
    assert int(saved['mix_forward_mac']) == mac * data.MIX * data.BATCH
    assert int(saved['main_forward_mac']) == mac * (data.MIX + data.REVIEW) * data.BATCH
    effective, stored = int(saved['params']), int(saved['stored_params'])
    assert (effective, stored) == (3172, 3940)
    active = effective - 3 * 56
    prior_mac = raw['prior_forward_mac']
    return dict(eff=effective, stored=stored, nominal_active=active,
                reduced_active=active - {'q': 24, 'k': 32}[row['parts']],
                nominal_infer_mac=int(saved['forward_mac']), train_forward_mac_per_example=mac,
                warm_forward_mac_per_example=c1.WARM_MAC, prior_targets=raw['prior_targets'],
                prior_forward_mac=prior_mac, prior_step_seconds=prior_seconds,
                forward_mac_at_k=data.BATCH * (data.WARM * c1.WARM_MAC + k * mac) + prior_mac,
                forward_mac_full=data.BATCH * data.WARM * c1.WARM_MAC + int(saved['main_forward_mac']) + prior_mac,
                step_seconds_at_k=float(warm_seconds + prior_seconds + seconds[:k].sum()),
                step_seconds_full=float(warm_seconds + prior_seconds + seconds.sum()), timing_device='cpu',
                warm_seconds=warm_seconds, mix_seconds=float(mix), review_seconds=float(review),
                main_seconds=float(mix + review), main_tokens_per_second=float(saved['main_tokens_per_second']),
                **{key: int(saved[key]) for key in ('trainable_params', 'trainable_qk_params',
                                                    'trainable_value_params', 'trainable_condition_params')})


def raw_world(u, source, record, saved, source_cfg, dataset_sha, item, stream, warm_cache):
    root, manifest = source.root, source.manifest
    row, detail = report.read_run(root, SOURCE, manifest, record, u)
    check_fields(saved, row)
    folder = root / 'train' / record['dir']
    metrics = u.read(folder / 'metrics.json')
    cfg, budget = metrics['config'], metrics['budget']
    arm, world = cfg['arm'], cfg['world']
    recipe, = (a for a in source_cfg['arms'] if a['label'] == row['label'])
    assert arm == recipe and cfg['seed'] == world + source_cfg['seed_offset'] and cfg['warm'] == source_cfg['warm']
    assert cfg['data'] == DATA and cfg['data_manifest_sha256'] == dataset_sha
    assert cfg['data_file_sha256'] == item['sha'] and row['stream'] == stream
    warm_name = cfg['warm_checkpoint']
    assert metrics['warm']['file'] == warm_name
    if warm_name not in warm_cache:
        source.file(warm_name)
        warm = torch.load(root / warm_name, map_location='cpu', weights_only=True)
        model = st.core.Head(arm['d'], arm['c'], dtype=torch.float32, device='cpu')
        model.load_state_dict(warm['model'], strict=True)
        warm_cfg = dict(world=world, seed=cfg['seed'], mode='shared', d=arm['d'], c=arm['c'], warm=cfg['warm'], stream_sha256=stream)
        assert warm['config'] == warm_cfg and warm['step'] == warm['data_cursor'] == data.WARM
        assert warm['tokens'] == data.WARM * data.BATCH
        assert qr.weights_hash(model) == warm['weights_sha256']
        assert qr.weights_hash(model, canonical=True) == warm['canonical_sha256']
        warm_cache[warm_name] = warm
    warm = warm_cache[warm_name]
    assert warm['canonical_sha256'] == row['warm_sha'] and warm['config']['world'] == world
    assert warm['config']['stream_sha256'] == stream
    assert warm['weights_sha256'] == metrics['warm']['warm_weight_file_sha256']
    prior = None
    if 'prior' in arm:
        prior = metrics['prior']
        prior_file = cfg['prior_checkpoint']
        source.file(prior_file)
        assert source.used[prior_file] == cfg['prior_checkpoint_sha256'] == prior['file_sha256']
        assert prior['file'] == prior_file and prior['prior'] == arm['prior']
    with np.load(folder / 'updates.npz', allow_pickle=False) as updates:
        np.testing.assert_array_equal(updates['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(updates['tokens'], updates['step'] * data.BATCH)
        seconds = updates['step_seconds']
        q, gate, value = (updates[key][data.WARM:] for key in ('lr_q', 'lr_c', 'lr_v'))
    row.update(c1.confirmation(row))
    row.update(c1.costs(row, budget, prior, seconds))
    q_slots = int(np.count_nonzero((q != 0).any(axis=0)))
    if arm['mode'] == 'tied':
        q_slots = int(q_slots > 0)
    q_count = q_slots * (56 if arm['mode'] in qr.GAIN_MODES else 56 * arm['d'])
    condition = budget['condition_parameters'] if gate.any() else 0
    value_count = budget['value_parameters'] if value.any() else 0
    # Gain-oracle has no condition block and its gate rate is zero.
    row.update(rate_fields(q, gate, value), archive=SOURCE, source_label=row['label'], parts='qk',
               reduced_active=row['nominal_active'], miss=not row['hit'],
               warm_seconds=float(seconds[:data.WARM].sum()), mix_seconds=float(seconds[data.WARM:qr.JOINT].sum()),
               review_seconds=float(seconds[qr.JOINT:].sum()), main_seconds=float(seconds[data.WARM:].sum()),
               trainable_params=q_count + condition + value_count, trainable_qk_params=q_count,
               trainable_value_params=value_count, trainable_condition_params=condition,
               final_sha=record['final']['weights_sha256'], prior_sha256=cfg['prior_checkpoint_sha256'] if prior is not None else None,
               data_file_sha256=item['sha'], data_manifest_sha256=dataset_sha)
    row.update(panel_fields({(r['panel'], r['e']): r for r in detail}))
    return row, cfg


def read_analysis(u, tag, source_cfg, source, dataset):
    root = u.ROOT / 'analysis' / tag
    manifest, identity = sc.read_sealed(root, 'v5_qk_aggregate', u)
    options = manifest['config']
    label, lr, _ = DESIGNS[tag]
    assert (options['name'], options['source'], options['label'], options['operation'], options['init'], options['lr']) == (
        tag, SOURCE, label, 'train', 'native', lr)
    assert len(options['arms']) == len(METHODS) and set(options['arms']) == METHODS.keys()
    assert set(options['worlds']) == set(manifest['worlds']) == set(WORLDS)
    assert len(options['worlds']) == len(manifest['worlds']) == len(WORLDS)
    assert manifest['settings']['options'] == options and manifest['settings']['source_config'] == source_cfg
    assert u.read(root / 'settings.json') == manifest['settings'] and u.read(root / 'inputs.json') == manifest['inputs']
    assert manifest['access_sha256'] == manifest['files']['access.json']
    for key, archive in (('source', source), ('dataset', dataset)):
        inp = manifest['inputs'][key]
        assert Path(inp['path']).resolve() == archive.path.resolve() and inp['sha256'] == archive.sha
        assert all(archive.manifest['files'][name] == sha for name, sha in inp['files'].items())
    for name, sha in manifest['sources'].items():
        assert manifest['files']['src/' + name] == sha
    expected = set(product(WORLDS, METHODS))
    tables = {name: {key: [] for key in expected} for name in ('runs', 'curves', 'retention')}
    for name, table in tables.items():
        for row in csv_rows(root / f'{name}.csv'):
            table[int(row['world']), row['arm']].append(row)
    return root, options, tables, identity


def side_world(archive, tag, world, method, raw, cfg, forked, warm, metric_keys, u):
    root, options, tables, _ = archive
    part = METHODS[method]
    source_label, _, suffix = DESIGNS[tag]
    key = world, method
    saved, = tables['runs'][key]
    identity = dict(source=SOURCE, label=source_label, data=DATA, world=world, stream_sha256=raw['stream'],
                    data_sha256=raw['data_file_sha256'], warm_sha256=raw['warm_sha'], prior_sha256=raw['prior_sha256'])
    for rows in tables.values():
        for entry in rows[key]:
            check_fields(entry, dict(**identity, arm=method, init='native', train_read='probability', inference='hard'))
    check_fields(saved, dict(parts=part, value='shared', primary=True, exact_source_replay=False))
    folder = root / f'w{world}' / method
    settings = u.read(folder / 'config.json')
    assert settings == dict(identity=identity, source_config=cfg, arm=method, training_read='probability',
                            parts=part, value='shared', init='native', evaluation_reads=['hard'], primary_read='hard',
                            seed=cfg['seed'] + 700000, fork_sha256=saved['fork_sha256'],
                            source_fork_sha256=cfg['fork_weight_sha256'], exact_replay_required=False)
    model, _ = ar.new_arm(warm, forked, settings['seed'], method, init='native')
    assert qr.weights_hash(model) == settings['fork_sha256']
    check_fields(saved, ar.parameter_counts(model, part, 'shared', 'probability'))
    check_fields(saved, dict(forward_mac=ar.forward_mac(model, 'hard', diagnostic=True),
                             train_forward_mac_per_example=ar.forward_mac(model, 'probability', diagnostic=False)))
    points = read_side_points(tables['curves'][key])
    details = indexed(tables['retention'][key], lambda r: (r['panel'], int(r['e'])), set(product(qr.PANELS, range(4))))
    for entry in details.values():
        check_fields(entry, dict(parts=part, value='shared', primary=True))
    details = {key: detail_row(value) for key, value in details.items()}
    row = side_metrics(points, details, saved, metric_keys)
    row.update(c1.confirmation(row))
    row.update(source=SOURCE, label=part + suffix, world=world, data=DATA, mode='gain', d=raw['d'], c=raw['c'],
               archive=tag, source_label=source_label, parts=part, stream=raw['stream'], warm_sha=raw['warm_sha'],
               warm_reused=raw['warm_reused'], joint_sha=saved['joint_sha256'], joint_canonical_sha=saved['joint_sha256'],
               final_sha=saved['final_sha256'], miss=not row['hit'], prior_sha256=raw['prior_sha256'],
               data_file_sha256=raw['data_file_sha256'], data_manifest_sha256=DATA_SHA)
    seconds, rates = side_trace(folder / 'updates.csv', cfg, options)
    row.update(side_costs(row, saved, raw, seconds), **rates)
    row['params'], row['stored_params'], row['forward_mac'] = row['eff'], row['stored'], row['nominal_infer_mac']
    row.update(panel_fields(details))
    return row, model, settings, points, details


def endpoint(path, step, settings, model, stamp):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == settings and saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == step * data.BATCH
    state = saved['model']
    model.load_state_dict(state, strict=True)
    assert qr.weights_hash(model) == saved['weights_sha256'] == stamp
    assert qr.weights_hash(model, canonical=True) == saved['canonical_sha256']
    return state


def check_point(actual, expected):
    assert actual['n'] == expected['n']
    for field in ('accuracy', 'attn_acc'):
        assert actual[field] == expected[field]
    for field in ('risk', 'nll', 'attn_mass'):
        np.testing.assert_allclose(actual[field], expected[field], atol=RISK_ATOL, rtol=0, err_msg=field)


def lost_switch_fraction(lost, switched_lost):
    return switched_lost / lost if lost else None


@torch.no_grad()
def recombine_world(folder, row, model, settings, points, details, panels):
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    joint = endpoint(folder / 'joint.pt', qr.JOINT, settings, model, row['joint_sha'])
    final = endpoint(folder / 'final.pt', data.STEPS, settings, model, row['final_sha'])
    unused = 'K' if row['parts'] == 'q' else 'Q'
    for state in (joint, final):
        for name in (*rec.FROZEN, unused):
            torch.testing.assert_close(state[name], initial[name], atol=0, rtol=0)
        for name in ('Q', 'K'):
            torch.testing.assert_close(state[name][0], initial[name][0], atol=0, rtol=0)
    rows, baseline, correctness = [], {}, {}
    checked_points = dict(points)
    for mask in rec.MASKS:
        model.load_state_dict(rec.combine(joint, final, mask), strict=True)
        code = rec.mask_label(mask)
        is_endpoint = mask in (rec.MASKS[0], rec.MASKS[-1])
        for panel in qr.PANELS if is_endpoint else PANELS:
            metrics, hits = ar.score_panel(model, panels[panel], 'hard', row['parts'])
            if is_endpoint:
                step = data.STEPS if mask[0] else qr.JOINT
                correctness[step, panel] = hits
                for e, metric in enumerate(metrics):
                    key = step, panel, e
                    check_point(metric, points[key])
                    checked_points[key] = metric
            if panel not in PANELS:
                continue
            routes = rec.hard_routes(model, panels[panel]['x'])
            if mask == rec.MASKS[0]:
                baseline[panel] = hits, routes
            before, before_routes = baseline[panel]
            # mask_metrics uses only equality to the clean labels. With binary
            # correctness as the observation, True is the common reference.
            values = rec.mask_metrics(metrics, hits, np.ones_like(hits), routes, before, before_routes,
                                      points[data.WARM, panel, 0]['risk'])
            rows.append(dict(world=row['world'], arm=row['label'], archive=row['archive'], parts=row['parts'],
                             panel=panel, mask=code, gate=mask[0], qk=mask[1], v=mask[2],
                             strict=row['strict'], hit=row['hit'], joint=row['joint'], **values,
                             tail_lost_switch_fraction=lost_switch_fraction(values['tail_correct_to_wrong'],
                                                                            values['tail_switches_correct_to_wrong'])))
    actual = ar.acceptance(checked_points, correctness)
    assert actual['joint_ok'] == row['joint']
    for key in ('warm_ok', 'gate_mix', 'hit', 'gate_post', 'tail_post_ok', 'strict', 'restricted_k', 'first_k',
                'confirm_k', 'confirm_tokens', 'tail_only_confirm_k', 'answer_count_at_k', 'tail_review_n',
                'tail_review_before_correct', 'tail_review_stayed_correct', 'tail_review_correct_to_wrong',
                'tail_review_wrong_to_correct'):
        assert actual[key] == row[key], key
    np.testing.assert_allclose(actual['review_dr'], row['review_dr'], atol=RISK_ATOL, rtol=0)
    for panel, e in product(qr.PANELS, range(4)):
        counts = report.transition_counts(correctness[qr.JOINT, panel][e], correctness[data.STEPS, panel][e])
        for key in ('n', 'before_correct', 'stayed_correct', 'correct_to_wrong', 'wrong_to_correct'):
            assert counts[key] == details[panel, e][key], (panel, e, key)
    return rows


def bootstrap(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n))


def paired(left, right, metric, draws_by_size, *, ratio=False):
    pairs = [(a[metric], b[metric]) for a, b in zip(left, right, strict=True)
             if a[metric] is not None and b[metric] is not None]
    assert [row['world'] for row in left] == [row['world'] for row in right]
    n = len(pairs)
    if n and n not in draws_by_size:
        draws_by_size[n] = bootstrap(n)
    x, y = zip(*pairs) if n else ((), ())
    result = c1.paired_stat(x, y, draws_by_size[n] if n else None, favor=1, ratio=ratio)
    return {key: result[key] for key in ('estimate', 'lo', 'hi', 'n')}


def mean_fields(rows, fields):
    result = {}
    for key in fields:
        values = [row[key] for row in rows if row[key] is not None]
        result[key + '_mean'] = float(np.mean(values)) if values else None
        result[key + '_worlds'] = len(values)
    return result


def summarize_arms(arms, draws_by_size):
    first = arms['shared'][0]
    numeric = [key for key, value in first.items() if key != 'world' and (isinstance(value, (int, float)) or key in (
        'first_k', 'confirm_k', 'confirm_tokens', 'tail_only_confirm_k', 'tail_review_retained_rate'))]
    means = []
    for label, rows in arms.items():
        means.append(dict(label=label, worlds=len(rows), archive=rows[0]['archive'], parts=rows[0]['parts'],
                          **{f'{key}_n': sum(row[key] for row in rows) for key in FLAGS},
                          **{f'{key}_sum': sum(row[key] for row in rows) for key in numeric if key.endswith(
                              ('_correct_to_wrong', '_wrong_to_correct', '_before_correct', '_stayed_correct'))},
                          restricted_k_median=float(np.median([row['restricted_k'] for row in rows])),
                          **mean_fields(rows, numeric)))
    contrasts = []
    for label, base in COMPARISONS:
        left, right = arms[label], arms[base]
        assert all(a['stream'] == b['stream'] for a, b in zip(left, right, strict=True))
        for metric in numeric:
            contrasts.append(dict(treated=label, base=base, metric=metric, statistic='difference',
                                  **paired(left, right, metric, draws_by_size)))
        for metric in RATIOS:
            contrasts.append(dict(treated=label, base=base, metric=metric, statistic='ratio_of_means',
                                  **paired(left, right, metric, draws_by_size, ratio=True)))
    return means, contrasts


def summarize_recombinations(rows, draws_by_size):
    labels = [side + DESIGNS[tag][2] for tag in REPLAY for side in METHODS.values()]
    codes = tuple(map(rec.mask_label, rec.MASKS))
    index = indexed(rows, lambda r: (r['arm'], r['panel'], r['mask'], r['world']),
                    set(product(labels, PANELS, codes, WORLDS)))
    means, contrasts = [], []
    for label, panel, code in product(labels, PANELS, codes):
        selected = [index[label, panel, code, world] for world in WORLDS]
        lost = sum(row['tail_correct_to_wrong'] for row in selected)
        switched = sum(row['tail_switches_correct_to_wrong'] for row in selected)
        means.append(dict(arm=label, panel=panel, mask=code, worlds=len(selected), tail_correct_to_wrong_sum=lost,
                          tail_switches_correct_to_wrong_sum=switched,
                          pooled_tail_lost_switch_fraction=lost_switch_fraction(lost, switched),
                          **mean_fields(selected, RECOMBINE_METRICS)))
        for reference in ('m000', 'm111'):
            base = [index[label, panel, reference, world] for world in WORLDS]
            for metric in RECOMBINE_METRICS:
                contrasts.append(dict(arm=label, panel=panel, mask=code, reference=reference, metric=metric,
                                      **paired(selected, base, metric, draws_by_size)))
    return means, contrasts


def run(tag, u):
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [arg for rel in (DATA_REL, SOURCE_REL) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    qr.cpu_setup()
    source = st.Archive(u, SOURCE_REL, 'v5_qk_run')
    dataset = st.Archive(u, DATA_REL, 'v5_qk_evidence')
    assert dataset.sha == source.manifest['data_manifest_sha256'] == DATA_SHA
    assert dataset.manifest['id'] == source.manifest['data_asset']
    assert source.manifest['steps'] == data.STEPS and source.manifest['tokens_per_arm'] == data.BATCH * data.STEPS
    assert source.manifest['panel_order'] == list(qr.PANELS)
    assert source.manifest['old_seen_steps'] == list(qr.OLD_STEPS) and source.manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    for archive in (source, dataset):
        u.check_files(archive.root, archive.manifest['files'])
    source_cfg = u.read(source.file('config.json'))
    assert source_cfg['data'] == DATA and sorted(source_cfg['worlds']) == list(WORLDS)
    assert sorted(arm['label'] for arm in source_cfg['arms']) == sorted(RAW)
    assert sorted(dataset.manifest['worlds']) == list(WORLDS)
    items = indexed(dataset.manifest['records'], lambda r: r['world'], set(WORLDS))
    raw_keys = set(product(WORLDS, RAW))
    records = indexed(source.manifest['records'], lambda r: (r['world'], r['label']), raw_keys)
    report_root = u.ROOT / 'v5_reports' / REPORT
    archived_report, report_identity = sc.read_sealed(report_root, 'v5_qk_report', u)
    assert archived_report['sources'].keys() == {SOURCE}
    origin = archived_report['sources'][SOURCE]
    assert Path(origin['manifest']).resolve() == source.path.resolve()
    assert origin['sha256'] == source.sha and origin['asset'] == source.manifest['id']
    saved_rows = indexed(csv_rows(report_root / 'runs.csv'), lambda r: (int(r['world']), r['label']), raw_keys)
    assert archived_report['runs'] == len(saved_rows)
    analyses = {name: read_analysis(u, name, source_cfg, source, dataset) for name in DESIGNS}
    arms = {label: [] for label in RAW}
    arms.update({side + suffix: [] for _, _, suffix in DESIGNS.values() for side in METHODS.values()})
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    import util
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], ar, agg, c1, rec, report, qr, data, st,
                                            st.core, st.gain, st.latent, st.prior, prefix_bank, prefix_bank.learn,
                                            sys.modules[st.TopKSAE.__module__], u, util))
    recombinations, world_rows = [], []
    for world in WORLDS:
        item = items[world]
        assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']]
        training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
        assert (training[2][data.WARM:qr.JOINT] != 0).sum(1).eq(12).all()
        assert not training[2][qr.JOINT:].any()
        rows, configs, warm_cache, forks = {}, {}, {}, {}
        for label in RAW:
            key = world, label
            rows[label], configs[label] = raw_world(u, source, records[key], saved_rows[key], source_cfg,
                                                     dataset.sha, item, stream, warm_cache)
        metric_keys = saved_rows[world, 'shared'].keys() - {
            'source', 'data', 'world', 'label', 'mode', 'd', 'c', 'stream', 'warm_sha', 'warm_reused',
            'joint_sha', 'joint_canonical_sha', 'params', 'stored_params', 'forward_mac', 'main_tokens_per_second',
        }
        for name, archive in analyses.items():
            source_label, _, suffix = DESIGNS[name]
            raw, cfg = rows[source_label], configs[source_label]
            if source_label not in forks:
                forks[source_label], _ = st.load_fork(source, cfg, training)
            forked = forks[source_label]
            assert {key: value for key, value in forked.spec.items() if key != 'write'} == agg.SPEC
            warm = st.core.Head(cfg['arm']['d'], cfg['arm']['c'], dtype=torch.float32, device='cpu')
            warm.load_state_dict(warm_cache[cfg['warm_checkpoint']]['model'], strict=True)
            for method, part in METHODS.items():
                label = part + suffix
                row, model, settings, points, details = side_world(archive, name, world, method, raw, cfg,
                                                                    forked, warm, metric_keys, u)
                for panel in qr.PANELS:
                    start, _ = ar.score_panel(model, panels[panel], 'hard', part)
                    check_point(start[0], points[data.WARM, panel, 0])
                    assert start[0]['accuracy'] == raw[f'{panel}_e0_warm_accuracy']
                    np.testing.assert_allclose(start[0]['risk'], raw[f'{panel}_e0_warm_risk'], atol=RISK_ATOL, rtol=0)
                if name in REPLAY:
                    recombinations.extend(recombine_world(archive[0] / f'w{world}' / method, row, model, settings,
                                                          points, details, panels))
                rows[label] = row
        for label in arms:
            row = rows[label]
            row.update(c1.paired_start(row, rows['shared']))
            if label not in RAW:
                assert row['start_pass'], (world, label)
            arms[label].append(row)
            world_rows.append(row)
    draws = {len(WORLDS): bootstrap(len(WORLDS))}
    means, paired_rows = summarize_arms(arms, draws)
    replay_mean, replay_paired = summarize_recombinations(recombinations, draws)
    for name, rows in (('world', world_rows), ('mean', means), ('paired', paired_rows), ('recombine', recombinations),
                       ('recombine_mean', replay_mean), ('recombine_paired', replay_paired)):
        report.write_csv(out / f'{name}.csv', rows)
    inputs = dict(source=source.finish(), dataset=dataset.finish(), report=report_identity,
                  analyses={name: archive[3] for name, archive in analyses.items()})
    for identity in (report_identity, *inputs['analyses'].values()):
        assert u.sha(identity['path']) == identity['sha256']
    sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    settings = dict(worlds=WORLDS, command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS, checkpoint_risk_atol=RISK_ATOL,
                    interval='Paired 95% percentile intervals over ascending world IDs. Nullable metrics use jointly defined worlds.',
                    confirmation='Original QK thresholds. Censor misses at 384, include warm answers, and count 12 tail answers per mixed update.',
                    start='Recheck side E0 against the matching source arm. Report all arms against shared using the C1 warm-start rule.',
                    costs='CPU update seconds and nominal forward MAC including warm and prior. Trainable counts report main-stage LR-enabled parameters. Reduced active removes the fixed 24 K or 32 Q scalars from the nominal active total.',
                    masks='Bits select final gate, gains and V. Zero selects joint. Compare per-example transitions and hard gate switches to joint.',
                    lost_switch_fraction='Switches among correct-to-wrong examples, blank when no example was lost. Report both equal-world and pooled fractions.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_side_report', inputs=inputs, sources=hashes, access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    args = parser.parse_args()
    import universal as u

    run(args.tag, u)


if __name__ == '__main__':
    main()
