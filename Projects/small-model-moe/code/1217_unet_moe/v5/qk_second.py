"""Analyze the locked C2 forty-world efficiency and retention comparison."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

import qk_confirmation as c1
import qk_data as data
import qk_report as report
import qk_run as qr


REPORT, SOURCE, DATA = 'p12c', 'q12c', 'v5b2'
WORLDS = tuple(range(173201, 173241))
LABELS = tuple('shared tied tiedEqual fullOracle fullPerm ideal route single full random isomorphic permuted shuffle ideal03 safe afree bfree bsafe q95 saferandom safeisomorphic safepermuted'.split())
RECIPE = Path(__file__).resolve().parent / 'recipes' / 'q12c.json'
RECIPE_SHA = '6835fcbad312f8a79f80d579d3db44edce551d72338dcf818e23281070097114'
DATA_SHA = '9d490dfbda41765a38714b5afd103e930f31ae6a10e27101c9789d6922cad095'
SEED, DRAWS = 12171215, 20000
COMPARISONS = (
    *(('safe', label) for label in 'shared afree ideal03 route tied full single safepermuted safeisomorphic saferandom'.split()),
    *(('route', label) for label in 'shared ideal permuted isomorphic random shuffle'.split()),
    ('bsafe', 'bfree'), ('q95', 'route'), ('fullOracle', 'fullPerm'), ('tied', 'shared'), ('tiedEqual', 'shared'),
)
QUALITY_FIELDS = (
    *(f'e0_{mark}_{key}' for mark in ('warm', 'mix', 'joint', 'post') for key in ('accuracy', 'risk')),
    *(f'tail_{mark}_{key}' for mark in ('warm', 'mix_auc', 'joint', 'post') for key in ('accuracy', 'risk')),
    *(f'tail_{mark}_worst_{key}' for mark in ('joint', 'post') for key in ('accuracy', 'risk')),
    *(f'{panel}_{mark}_{key}' for panel in qr.PANELS[1:] for mark in ('warm', 'joint', 'post')
      for key in ('accuracy', 'risk', 'attn_acc')),
    'e0_mix_peak_risk', 'e0_peak_risk', 'e0_mix_peak_risk_over_warm', 'e0_peak_risk_over_warm', 'review_dr',
)
DIFFERENCES = dict(c1.DIFFERENCES, hit=1, miss=-1, tail_review_correct_to_wrong=-1, tail_review_wrong_to_correct=1)
DIFFERENCES.update({key: -1 if ('risk' in key or key == 'review_dr') else 1 for key in QUALITY_FIELDS})
DIFFERENCES.update({key: -1 for key in c1.BUDGET_MEANS})


def check_config(locked, archived):
    """Compare parsed recipes while preserving the preregistered arm order."""
    assert archived == locked
    assert locked['data'] == DATA and tuple(locked['worlds']) == WORLDS
    assert tuple(arm['label'] for arm in locked['arms']) == LABELS
    for arm in locked['arms']:
        if arm['mode'] == 'gain':
            assert arm['spec']['read'] == ('channels' if arm['label'] == 'single' else 'hard')


def read_dataset(u):
    root = u.ROOT / 'inputs' / DATA
    path = root / 'manifest.json'
    manifest = c1.checked_manifest(path, DATA_SHA, u)
    assert manifest['id'] == u.registry_id('inputs/' + DATA) and manifest['kind'] == 'v5_qk_evidence'
    fields = ('span', 'vocab', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(manifest[key] for key in fields) == (45, data.VOCAB, data.BATCH, data.WARM, data.MIX,
                                                     data.REVIEW, data.EVAL_ROWS, data.NOISE)
    records = {item['world']: item for item in manifest['records']}
    assert len(records) == len(manifest['records']) and records.keys() == set(manifest['worlds'])
    hashes = {}
    for world in WORLDS:
        name = f'w{world}.npz'
        item = records[world]
        assert item['file'] == name and item['sha'] == manifest['files'][name]
        hashes[world] = item['sha']
    files = {f'w{world}.npz': digest for world, digest in hashes.items()}
    u.check_files(root, files)
    return hashes, dict(path=str(path), sha256=DATA_SHA, files=files)


def enrich_world(root, manifest, record, row, recipe, u):
    """Verify full checkpoint files and recover all metrics from raw snapshots."""
    name = record['dir']
    prefix = f'train/{name}/'
    folder = root / prefix
    files = {prefix + file: manifest['files'][prefix + file]
             for file in ('config.json', 'joint.pt', 'final.pt', 'snapshots.npz', 'metrics.csv')}
    u.check_files(root, files)
    config = u.read(folder / 'config.json')
    metrics = u.read(folder / 'metrics.json')
    assert config == metrics['config'] and config['arm'] == recipe
    assert config['seed'] == row['seed']
    assert row['timing_device'] == 'cpu'
    for key in ('joint', 'final'):
        checkpoint = record[key]
        assert files[prefix + key + '.pt'] == checkpoint['file_sha256']
        row[key + '_sha'] = checkpoint['weights_sha256']
        row[key + '_canonical_sha'] = checkpoint['canonical_sha256']
        row[key + '_file_sha256'] = checkpoint['file_sha256']
    with np.load(folder / 'snapshots.npz', allow_pickle=False) as snapshots:
        points, correct = report.recount(snapshots, report.read_metrics(folder / 'metrics.csv'))
    measured = report.run_metrics(points, correct)
    for key, value in measured.items():
        if key in row:
            assert row[key] == value or row[key] == ('' if value is None else str(value)), (name, key)
    row.update(measured)
    row.update(c1.confirmation(row))
    row['miss'] = not row['hit']
    for panel in qr.PANELS:
        prefix = 'tail' if panel == 'old_seen' else panel
        for key in ('accuracy', 'risk', 'attn_acc'):
            row[f'{prefix}_warm_{key}'] = float(np.mean([points[data.WARM, panel, e][key] for e in (1, 2, 3)]))
    for key in ('accuracy', 'risk'):
        row[f'e0_mix_{key}'] = float(np.mean([points[data.WARM + k, 'old_seen', 0][key] for k in report.MIX_GRID]))
    return files


def bootstrap(n):
    assert (c1.SEED, c1.DRAWS) == (SEED, DRAWS)
    return c1.bootstrap_indices(n)


def pair_rows(treated, base, draws, subset_draws):
    assert len(treated) == len(base) and treated
    assert [row['world'] for row in treated] == [row['world'] for row in base]
    assert len({row['world'] for row in treated}) == len(treated)
    assert all(a['stream'] == b['stream'] for a, b in zip(treated, base, strict=True))
    meta = dict(treated=treated[0]['label'], base=base[0]['label'])
    for metric, favor in DIFFERENCES.items():
        yield dict(**meta, metric=metric, statistic='difference', subset='all',
                   **c1.paired_stat([row[metric] for row in treated], [row[metric] for row in base], draws, favor=favor))
    for subset, flag in (('all', None), ('both_strict', 'strict'), ('both_hit', 'hit')):
        selected = [(a, b) for a, b in zip(treated, base, strict=True) if flag is None or (a[flag] and b[flag])]
        n = len(selected)
        if n and n not in subset_draws:
            subset_draws[n] = bootstrap(n)
        yield dict(**meta, metric='answer_count_at_k', statistic='ratio_of_means', subset=subset,
                   **c1.paired_stat([a['answer_count_at_k'] for a, _ in selected],
                                    [b['answer_count_at_k'] for _, b in selected],
                                    subset_draws[n] if n else None, favor=-1, ratio=True))


def decide(safe, shared, difference):
    assert tuple(row['world'] for row in safe) == tuple(row['world'] for row in shared) == WORLDS
    n = len(WORLDS)
    assert difference['n'] == n
    starts = [c1.paired_start(a, b) for a, b in zip(safe, shared, strict=True)]
    start_n = sum(bool(row['start_pass']) for row in starts)
    safe_warm = sum(bool(row['warm_ok']) for row in safe)
    shared_warm = sum(bool(row['warm_ok']) for row in shared)
    safe_strict = sum(bool(row['strict']) for row in safe)
    shared_strict = sum(bool(row['strict']) for row in shared)
    checks = dict(all_starts_pass=start_n == n, all_safe_warm_ok=safe_warm == n,
                  all_shared_warm_ok=shared_warm == n, faster=difference['hi'] < 0,
                  safe_strict_at_least_32=safe_strict >= 32, safe_strict_at_least_shared=safe_strict >= shared_strict)
    return dict(accepted=all(checks.values()), checks=checks, worlds=n, start_pair_n=start_n,
                safe_warm_ok_n=safe_warm, shared_warm_ok_n=shared_warm,
                safe_strict_n=safe_strict, shared_strict_n=shared_strict,
                safe_hit_n=sum(bool(row['hit']) for row in safe), shared_hit_n=sum(bool(row['hit']) for row in shared),
                safe_miss_n=sum(not row['hit'] for row in safe), shared_miss_n=sum(not row['hit'] for row in shared),
                restricted_k_safe_minus_shared={key: difference[key] for key in ('estimate', 'lo', 'hi', 'n')})


def arm_summary(rows):
    result = c1.arm_summary(rows)
    result['miss_n'] = len(rows) - result['hit_n']
    for key in QUALITY_FIELDS:
        result[key + '_mean'] = float(np.mean([row[key] for row in rows]))
    return result


def run(tag, report_name):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and report_name == REPORT
    assert u.sha(RECIPE) == RECIPE_SHA
    locked = u.read(RECIPE)
    data_records, dataset = read_dataset(u)
    rows, source_sha, report_identity = c1.read_report(report_name, SOURCE, u)
    by_key, source_identity = c1.read_source(SOURCE, source_sha, DATA, DATA_SHA, data_records, rows, WORLDS, LABELS, u)
    source_path = Path(source_identity['path'])
    root = source_path.parent
    manifest = c1.checked_manifest(source_path, source_sha, u)
    config_files = {'config.json': manifest['files']['config.json']}
    u.check_files(root, config_files)
    check_config(locked, u.read(root / 'config.json'))
    records = c1.exact_index(manifest['records'], WORLDS, LABELS)
    recipes = {arm['label']: arm for arm in locked['arms']}
    for world in WORLDS:
        shared = by_key[world, 'shared']
        for label in LABELS:
            key = world, label
            row = by_key[key]
            assert row['stream'] == shared['stream'], key
            row['seed'] = world + locked['seed_offset']
            config_files.update(enrich_world(root, manifest, records[key], row, recipes[label], u))
            row.update(c1.paired_start(row, shared))
    arms = {label: [by_key[world, label] for world in WORLDS] for label in LABELS}
    draws = bootstrap(len(WORLDS))
    subset_draws = {len(WORLDS): draws}
    pairs = [row for treated, base in COMPARISONS for row in pair_rows(arms[treated], arms[base], draws, subset_draws)]
    primary, = (row for row in pairs if (row['treated'], row['base'], row['metric'], row['subset'])
                == ('safe', 'shared', 'restricted_k', 'all'))

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    c1.write_csv(out / 'world.csv', [by_key[world, label] for world in WORLDS for label in LABELS])
    c1.write_csv(out / 'by_arm.csv', [arm_summary(arms[label]) for label in LABELS])
    c1.write_csv(out / 'paired.csv', pairs)
    u.save(out / 'decision.json', decide(arms['safe'], arms['shared'], primary))
    shutil.copyfile(RECIPE, out / 'q12c.json')
    assert u.sha(RECIPE) == u.sha(out / 'q12c.json') == RECIPE_SHA
    src = out / 'src'
    src.mkdir()
    hashes = {}
    for name in (__file__, c1.__file__, report.__file__, qr.__file__, data.__file__):
        path = Path(name).resolve()
        hashes[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == hashes[path.name]
    for identity in (report_identity, source_identity, dataset):
        assert u.sha(Path(identity['path'])) == identity['sha256']
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, worlds=WORLDS, arms=LABELS,
                    comparisons=COMPARISONS, bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    interval='Paired 95% percentile intervals over worlds. Reuse draws by subset size in ascending world order.',
                    decision='Only the all-world safe minus shared comparison enters the formal decision.',
                    warm_start='Each arm is compared with shared in the same world using the C1 warm-start tolerance.',
                    k='Misses are censored at 384. Supervised answers include 384 warm updates and all mix updates through restricted k.',
                    thresholds='Reuse C1 warm, three-point hit, joint tail, public retention and post-review tail criteria.',
                    timing='Recorded CPU step seconds plus recorded prior step seconds, charged per arm.',
                    mac='Fixed forward matrix-MAC estimates including prior forward MAC. Excludes backward and optimizer work.',
                    ratios='Ratios of mean supervised answers. Common-hit and common-strict subsets are descriptive.',
                    mix='Average metrics over the fixed 12-update mix grid. Tail means give equal weight to the three tail functions.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_second_confirmation', report=report_identity,
                     source=dict(source_identity, files=config_files), dataset=dataset,
                     recipe_sha256=RECIPE_SHA, code_sha256=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('report')
    args = parser.parse_args()
    run(args.tag, args.report)
