"""Recount sealed V5 snapshots under fixed learning and retention criteria."""
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np

from qk_data import BATCH, COLORS, EVAL_ROWS, NOISE
from qk_run import BOUNDARIES, OLD_STEPS, PANELS

WARM, JOINT, END = BOUNDARIES
MIX_GRID = tuple(range(12, JOINT - WARM + 1, 12))
REVIEW_GRID = tuple(JOINT + k for k in (1, 4, 12, 32, 64, 128))
BASE_ACC, WARM_R, PROTECTION_MARGIN = .98, .08, .02
TAIL_ACC, TAIL_R, STREAK = .95, .10, 3
STAT_FIELDS = ('accuracy', 'attn_acc', 'attn_mass', 'nll', 'risk')
MARKS = ('warm', 'joint', 'post')
_GOLD = 1. - NOISE + NOISE / COLORS
_OTHER = NOISE / COLORS
ENTROPY = -_GOLD * math.log(_GOLD) - (COLORS - 1) * _OTHER * math.log(_OTHER)


def recount_point(pred, attn_pred, hit, nll, mass, clean, pos):
    """Recompute one panel × function point from the saved per-example values."""
    assert pred.shape == attn_pred.shape == hit.shape == nll.shape == mass.shape == clean.shape == pos.shape == (EVAL_ROWS,)
    assert ((0 <= pred) & (pred < COLORS) & (0 <= clean) & (clean < COLORS)).all()
    assert ((0 <= attn_pred) & (attn_pred < 4) & (0 <= pos) & (pos < 4)).all()
    np.testing.assert_array_equal(hit, attn_pred == pos)
    assert np.isfinite(nll).all() and (nll >= 0).all()
    assert np.isfinite(mass).all() and ((0 <= mass) & (mass <= 1)).all()
    mean_nll = float(nll.mean(dtype=np.float64))
    return dict(n=len(clean), accuracy=float((pred == clean).mean()), attn_acc=float(hit.mean()),
                attn_mass=float(mass.mean(dtype=np.float64)), nll=mean_nll, risk=mean_nll - ENTROPY)


def read_metrics(path):
    rows = {}
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            key = int(row['step']), row['panel'], int(row['e'])
            assert key not in rows, ('duplicate metrics point', key)
            assert int(row['tokens']) == key[0] * BATCH, key
            rows[key] = dict(n=int(row['n']), **{name: float(row[name]) for name in STAT_FIELDS})
    return rows


def recount(snapshots, recorded):
    """Return keyed point metrics and correctness at each of the three milestones."""
    np.testing.assert_array_equal(snapshots['panels'], PANELS)
    np.testing.assert_array_equal(snapshots['functions'], np.arange(4))
    points, correctness = {}, {}
    for panel in PANELS:
        expected = OLD_STEPS if panel == 'old_seen' else BOUNDARIES
        steps = snapshots[panel + '_steps']
        np.testing.assert_array_equal(steps, expected, err_msg=panel + ' evaluation steps')
        clean, pos = (snapshots[panel + '_' + key] for key in ('y', 'pos'))
        assert clean.shape == pos.shape == (4, EVAL_ROWS), panel
        values = [snapshots[panel + '_' + key] for key in ('pred', 'attn_pred', 'attn_hit', 'nll', 'attn_mass')]
        assert all(value.shape == (len(expected), 4, EVAL_ROWS) for value in values), panel
        for i, step in enumerate(expected):
            for e in range(4):
                key = step, panel, e
                point = recount_point(*(value[i, e] for value in values), clean[e], pos[e])
                original = recorded[key]
                assert point['n'] == original['n'], ('metrics denominator', key)
                np.testing.assert_allclose([point[k] for k in STAT_FIELDS], [original[k] for k in STAT_FIELDS],
                                           atol=1e-12, rtol=0, err_msg=str(key))
                points[key] = point
            if step in BOUNDARIES:
                correctness[step, panel] = values[0][i] == clean
    assert points.keys() == recorded.keys(), 'unexpected or missing metrics points'
    return points, correctness


def thresholds(points):
    def row(step, e):
        return points[step, 'old_seen', e]

    def passes_tail(step):
        return all(row(step, e)['accuracy'] >= TAIL_ACC and row(step, e)['risk'] <= TAIL_R for e in (1, 2, 3))

    warm = row(WARM, 0)
    warm_ok = warm['accuracy'] >= BASE_ACC and warm['risk'] <= WARM_R

    def protects(step):
        base = row(step, 0)
        return base['accuracy'] >= BASE_ACC and base['risk'] <= warm['risk'] + PROTECTION_MARGIN

    intact = warm_ok
    streak = 0
    first_k = confirm_k = tail_only = None
    for k in MIX_GRID:
        step = WARM + k
        intact = intact and protects(step)
        streak = streak + 1 if passes_tail(step) else 0
        if streak >= STREAK:
            if tail_only is None:
                tail_only = k
            if intact and confirm_k is None:
                first_k, confirm_k = k - 12 * (STREAK - 1), k
    hit = confirm_k is not None
    return dict(warm_ok=warm_ok, gate_mix=intact, gate_post=warm_ok and all(protects(s) for s in REVIEW_GRID),
                tail_post_ok=passes_tail(END), hit=hit, first_k=first_k, confirm_k=confirm_k,
                confirm_tokens=confirm_k * BATCH if hit else None, tail_only_confirm_k=tail_only,
                restricted_k=confirm_k if hit else JOINT - WARM)


def transition_counts(before, after):
    assert before.shape == after.shape
    n = before.size
    before_correct = int(before.sum())
    stayed_correct = int((before & after).sum())
    lost = before_correct - stayed_correct
    gained = int((~before & after).sum())
    return dict(n=n, before_correct=before_correct, stayed_correct=stayed_correct,
                retained_rate=stayed_correct / before_correct if before_correct else None,
                correct_to_wrong=lost, wrong_to_correct=gained,
                correct_to_wrong_rate=lost / n, wrong_to_correct_rate=gained / n)


def detail_rows(identity, points, correctness):
    result = []
    for panel in PANELS:
        for e in range(4):
            before, after = (correctness[s, panel][e] for s in (JOINT, END))
            row = dict(**identity, panel=panel, e=e, **transition_counts(before, after))
            for mark, step in zip(MARKS, BOUNDARIES, strict=True):
                point = points[step, panel, e]
                assert point['n'] == row['n']
                row.update({f'{mark}_{key}': point[key] for key in STAT_FIELDS})
            row['review_dr'] = row['post_risk'] - row['joint_risk']
            row['review_delta_accuracy'] = row['post_accuracy'] - row['joint_accuracy']
            result.append(row)
    return result


def run_metrics(points, correctness):
    result = thresholds(points)

    def mean_tail(steps, panel, field):
        return float(np.mean([points[step, panel, e][field] for step in steps for e in (1, 2, 3)]))

    for mark, step in zip(MARKS, BOUNDARIES, strict=True):
        base = points[step, 'old_seen', 0]
        result.update({f'e0_{mark}_{key}': base[key] for key in STAT_FIELDS})
        if mark != 'warm':
            for key in ('risk', 'accuracy', 'attn_acc', 'attn_mass'):
                result[f'tail_{mark}_{key}'] = mean_tail((step,), 'old_seen', key)
            result[f'tail_{mark}_worst_risk'] = max(points[step, 'old_seen', e]['risk'] for e in (1, 2, 3))
            result[f'tail_{mark}_worst_accuracy'] = min(points[step, 'old_seen', e]['accuracy'] for e in (1, 2, 3))
            for panel in PANELS[1:]:
                for key in ('risk', 'accuracy', 'attn_acc'):
                    result[f'{panel}_{mark}_{key}'] = mean_tail((step,), panel, key)
    result['review_dr'] = result['tail_post_risk'] - result['tail_joint_risk']
    mix_steps = tuple(WARM + k for k in MIX_GRID)
    for key in ('accuracy', 'risk'):
        result[f'tail_mix_auc_{key}'] = mean_tail(mix_steps, 'old_seen', key)
    result['e0_mix_peak_risk'] = max(points[s, 'old_seen', 0]['risk'] for s in (WARM, *mix_steps))
    result['e0_peak_risk'] = max(points[s, 'old_seen', 0]['risk'] for s in OLD_STEPS)
    for key in ('e0_mix_peak_risk', 'e0_peak_risk'):
        result[key + '_over_warm'] = result[key] - result['e0_warm_risk']
    before, after = (correctness[s, 'old_seen'][1:] for s in (JOINT, END))
    review = transition_counts(before, after)
    assert review['n'] == 3 * EVAL_ROWS == 1152
    result.update({'tail_review_' + key: value for key, value in review.items()})
    return result


def summarize(runs):
    groups = {}
    for row in runs:
        groups.setdefault((row['source'], row['label']), []).append(row)
    flags = ('hit', 'warm_ok', 'gate_mix', 'gate_post', 'tail_post_ok')
    result = []
    for (source, label), rows in groups.items():
        assert len({row['world'] for row in rows}) == len(rows)
        assert len({(row['data'], row['mode'], row['d'], row['c']) for row in rows}) == 1
        first = rows[0]
        summary = dict(source=source, label=label, data=first['data'], mode=first['mode'],
                       d=first['d'], c=first['c'], worlds=len(rows))
        summary.update({key + '_n': sum(row[key] for row in rows) for key in flags})
        restricted = [row['restricted_k'] for row in rows]
        summary.update(restricted_k_mean=float(np.mean(restricted)), restricted_k_median=float(np.median(restricted)))
        keys = ['params', 'stored_params', 'forward_mac', 'main_tokens_per_second', 'review_dr']
        keys += [key for key in first if key.startswith(('e0_', 'tail_', 'old_held_'))
                 and key != 'tail_only_confirm_k' and key != 'tail_post_ok']
        for key in keys:
            values = [row[key] for row in rows if row[key] is not None]
            summary[key + '_mean'] = float(np.mean(values)) if values else None
        summary['tail_review_retained_rate_worlds'] = sum(row['tail_review_retained_rate'] is not None for row in rows)
        result.append(summary)
    return result


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_run(root, tag, manifest, record, u):
    name = record['dir']
    world, label = record['world'], record['label']
    assert name == f'w{world}_{label}' and label.isidentifier()
    folder = root / 'train' / name
    report = u.read(folder / 'metrics.json')
    cfg = report['config']
    assert cfg == u.read(folder / 'config.json')
    arm = cfg['arm']
    assert cfg['world'] == world and arm['label'] == label
    assert report['step'] == END and report['tokens'] == END * BATCH
    assert cfg['data_manifest_sha256'] == manifest['data_manifest_sha256']
    assert cfg['stream_sha256'] == record['stream_sha256']
    assert cfg['warm_sha256'] == record['warm_sha256'] == report['warm']['warm_sha256']
    for key in ('joint', 'final'):
        assert report['checkpoints'][key] == record[key]
        assert manifest['files'][f'train/{name}/{key}.pt'] == record[key]['file_sha256']
    budget = report['budget']
    identity = dict(source=tag, data=cfg['data'], world=world, label=label)
    with np.load(folder / 'snapshots.npz', allow_pickle=False) as snapshots:
        points, correctness = recount(snapshots, read_metrics(folder / 'metrics.csv'))
    row = dict(**identity, mode=arm['mode'], d=arm['d'], c=arm['c'],
               stream=record['stream_sha256'], warm_sha=record['warm_sha256'], warm_reused=report['warm_reused'],
               joint_sha=record['joint']['weights_sha256'], joint_canonical_sha=record['joint']['canonical_sha256'],
               params=budget['effective_parameters'], stored_params=budget['stored_parameters'],
               forward_mac=budget['forward_mac_per_example'], main_tokens_per_second=report['main_tokens_per_second'],
               **run_metrics(points, correctness))
    return row, detail_rows(identity, points, correctness)


def main(report_tag, tags):
    import universal as u

    assert report_tag.isidentifier() and all(tag.isidentifier() for tag in tags)
    assert len(tags) == len(set(tags)) > 0
    out = u.ROOT / 'v5_reports' / report_tag
    out.mkdir(parents=True)
    assets = [u.registry_id('v5/' + tag) for tag in tags]
    flags = [value for asset in assets for value in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    runs, details, sources, streams = [], [], {}, {}
    for tag, asset in zip(tags, assets, strict=True):
        root = u.ROOT / 'v5' / tag
        path = root / 'manifest.json'
        manifest_sha = u.sha(path)
        manifest = u.read(path)
        assert manifest['id'] == asset
        assert manifest['steps'] == END and manifest['tokens_per_arm'] == END * BATCH
        assert manifest['panel_order'] == list(PANELS)
        assert manifest['old_seen_steps'] == list(OLD_STEPS) and manifest['other_panel_steps'] == list(BOUNDARIES)
        u.check_files(root, manifest['files'])
        config = u.read(root / 'config.json')
        wanted = {(world, arm['label']) for world in config['worlds'] for arm in config['arms']}
        seen = {(r['world'], r['label']) for r in manifest['records']}
        assert seen == wanted and len(seen) == len(manifest['records']), ('incomplete source design', tag)
        for record in manifest['records']:
            row, detail = read_run(root, tag, manifest, record, u)
            assert row['data'] == config['data']
            key = row['data'], row['world']
            assert streams.setdefault(key, row['stream']) == row['stream'], ('training stream differs', key)
            runs.append(row)
            details.extend(detail)
        assert u.sha(path) == manifest_sha
        sources[tag] = dict(asset=asset, manifest=str(path), sha256=manifest_sha)
    write_csv(out / 'runs.csv', runs)
    write_csv(out / 'summary.csv', summarize(runs))
    write_csv(out / 'details.csv', details)
    u.save(out / 'parameters.json', dict(panel='old_seen', stages=dict(zip(MARKS, BOUNDARIES, strict=True)),
           mix_grid=list(MIX_GRID), review_grid=list(REVIEW_GRID), warm_min_accuracy=BASE_ACC,
           warm_max_risk=WARM_R, protection_risk_margin=PROTECTION_MARGIN, tail_min_accuracy=TAIL_ACC,
           tail_max_risk=TAIL_R, consecutive_points=STREAK, tokens_per_step=BATCH, target_entropy=ENTROPY,
           restricted_k='Failures are censored at 384, not counted as hits.',
           gate_post='Warm baseline qualified and protection passed at all six review points.',
           review_dr='Post-review minus joint tail R.', weighting='Equal tail functions, then equal worlds.'))
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=platform.python_version(),
           numpy=np.__version__, platform=platform.platform(), utc=datetime.now(timezone.utc).isoformat()))
    code = Path(__file__).resolve()
    shutil.copyfile(code, out / code.name)
    helpers = [code.with_name(name) for name in ('qk_run.py', 'qk_data.py')]
    u.seal(out, dict(kind='v5_qk_report', sources=sources, runs=len(runs),
                     code={path.name: u.sha(path) for path in [code, *helpers]}))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_tag')
    parser.add_argument('tags', nargs='+')
    args = parser.parse_args()
    main(args.report_tag, args.tags)
