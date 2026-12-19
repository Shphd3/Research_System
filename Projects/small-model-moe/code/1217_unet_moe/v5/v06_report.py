"""Select v06 arms on a development grid or analyze fixed, paired models."""
import argparse
from itertools import islice
from pathlib import Path
import shutil
import sys

import numpy as np

import nat_report as nr
import sae_collect


METRICS = ('top1', 'mix', 'public', 'oracle', 'uniform')
FOUR = {'uniform', 'prior', 'learned', 'protect'}
SEED = 121806
SELECT_STEPS = (96, 128)
CONTRAST_BATCH = 8


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def member(root, manifest, name):
    assert name in manifest['files'], name
    return root / name


def read_documents(path, steps, counts, masks, routes):
    with np.load(path, allow_pickle=False) as archive:
        for key, expected in (('steps', steps), ('buckets', nr.BUCKETS), ('counts', counts),
                              ('line', masks['line']), ('index', masks['index']),
                              ('route_available', np.arange(4) < routes)):
            assert archive[key].dtype == expected.dtype if key in ('counts', 'line', 'index', 'route_available') else True
            np.testing.assert_array_equal(archive[key], expected)
        result = {name: archive[name] for name in METRICS}
    for value in result.values():
        assert value.shape == (len(steps), *counts.shape) and value.dtype == np.float64
        assert np.isfinite(value).all() and (value >= 0).all()
        assert not value[:, counts == 0].any()
    if routes == 1:
        for key in METRICS[1:]:
            np.testing.assert_array_equal(result[key], result['top1'])
    return result


def optional(value):
    return float(value) if value else None


def route_metrics(row, routes, n):
    values = {}
    for i in range(4):
        available = i < routes
        assert row[f'route_available_{i}'] == str(available)
        values[f'route_available_{i}'] = available
        for field in ('route_count', 'best_count'):
            value = int(row[f'{field}_{i}'])
            assert 0 <= value <= n and (available or value == 0)
            values[f'{field}_{i}'] = value
            values[f'{field}_fraction_{i}'] = value / n if n else None
        for field in ('prior', 'posterior', 'route_ce'):
            key = f'{field}_mean_{i}'
            value = optional(row[key])
            if available and n:
                assert np.isfinite(value) and value >= 0
                if field != 'route_ce':
                    assert value <= 1
            else:
                assert value is None
            values[key] = value
    for field in ('route_count', 'best_count'):
        assert sum(values[f'{field}_{i}'] for i in range(4)) == n
    agreement = optional(row['gate_agreement'])
    if n:
        assert 0 <= agreement <= 1
        if routes == 1:
            assert agreement == 1
        for field in ('prior', 'posterior'):
            np.testing.assert_allclose(sum(values[f'{field}_mean_{i}'] for i in range(routes)), 1., atol=2e-6, rtol=0)
    else:
        assert agreement is None
    return dict(**values, gate_agreement=agreement)


def recount(recorded, steps, label, sums, native, counts, routes, totals, clocks, identity):
    assert len(recorded) == len(steps) * len(nr.BUCKETS)
    last_wall = 0.
    for j, step in enumerate(steps):
        for b, bucket in enumerate(nr.BUCKETS):
            old = recorded[label, step, bucket]
            n = int(counts[:, b].sum())
            docs = int(np.count_nonzero(counts[:, b]))
            assert int(old['n']) == n and int(old['documents']) == docs
            wall = float(old['wall_seconds'])
            assert np.isfinite(wall) and wall >= last_wall
            last_wall = wall
            close(float(old['optimizer_seconds']), clocks[step, 0])
            native_total = float(native[:, b].sum())
            row = dict(**identity, arm=label, step=step, bucket=bucket, n=n, documents=docs,
                       native_nll=native_total / n if n else None, wall_seconds=wall,
                       optimizer_seconds=float(clocks[step, 0]), train_wall_seconds=float(clocks[step, 1]),
                       **{key: int(value) for key, value in zip(nr.EXPOSURES, totals[step], strict=True)})
            for key, scores in sums.items():
                total = float(scores[j, :, b].sum())
                close(float(old[key + '_nll_sum']), total)
                recorded_mean = optional(old[key + '_nll'])
                if n:
                    close(recorded_mean, total / n)
                else:
                    assert recorded_mean is None
                row[key + '_nll_sum'] = total
                row[key + '_nll'] = total / n if n else None
                row[key + '_step0_nll'] = float(scores[0, :, b].sum()) / n if n else None
                row[key + '_minus_native_nll'] = (total - native_total) / n if n else None
            if n:
                close(float(old['top1_minus_native_nll']), row['top1_minus_native_nll'])
            else:
                assert old['top1_minus_native_nll'] == ''
            yield dict(**row, **route_metrics(old, routes, n))


def trace_metrics(path, cfg, arm, expected_totals):
    totals, clocks = nr.read_trace(path, cfg, nr_positions(expected_totals, cfg))
    np.testing.assert_array_equal(totals, expected_totals)
    rows = nr.csv_rows(path)
    modes = 4 if arm['mode'] in FOUR else 1
    admitted, skipped, clipped = 0, 0, 0
    for row in rows:
        n, count = int(row['answers']), int(row['admitted'])
        assert 0 <= count <= n
        assert row['gain_skipped'] == str(arm['mode'] == 'protect' and count == 0)
        if arm['mode'] != 'protect':
            assert count == n
        norm = float(row['grad_norm'])
        assert np.isfinite(norm) and norm >= 0
        assert row['clipped'] == str(norm + 1e-6 > 1.)
        close(float(row['clip']), min(1., 1. / (norm + 1e-6)))
        assert all(np.isfinite(float(row[k])) and float(row[k]) >= 0 for k in ('ce', 'top1_nll', 'top1_nll_sum'))
        close(float(row['top1_nll']), float(row['top1_nll_sum']) / n)
        loads = [int(row[f'top1_load_{i}']) for i in range(4)]
        assert sum(loads) == n and min(loads) >= 0 and not any(loads[modes:])
        for key in ('prior_mass', 'resp_mass'):
            fields = [row[f'{key}_{i}'] for i in range(4)]
            assert all(value == '' for value in fields[modes:])
            values = [float(value) for value in fields[:modes]]
            assert min(values) >= 0
            np.testing.assert_allclose(sum(values), n, rtol=2e-6, atol=2e-6)
        admitted += count
        skipped += row['gain_skipped'] == 'True'
        clipped += row['clipped'] == 'True'
    return totals, clocks, dict(admitted=admitted, skipped=skipped, clipped=clipped)


def nr_positions(totals, cfg):
    return int(totals[1, nr.EXPOSURES.index('inputs')]) // cfg['batch']


def budget_row(root, manifest, u, cfg, arm, totals, clocks, writing, identity):
    label = arm['label']
    budget = u.read(member(root, manifest, f'{label}/budget.json'))
    finish = u.read(member(root, manifest, f'{label}/finish.json'))
    mix, end = cfg['mix'], cfg['mix'] + cfg['review']
    progress = finish['progress']
    assert finish['reload_matches'] is True and progress['step'] == end
    assert progress['group_steps'] == {key: end - writing['skipped'] if key == 'gain' else end for key in arm['lr']}
    np.testing.assert_array_equal([progress[k] for k in nr.EXPOSURES], totals[end])
    close(progress['optimizer_seconds'], clocks[end, 0])
    close(finish['clip_fraction'], writing['clipped'] / end)
    assert finish['checkpoints'].keys() == {'mix.pt', 'final.pt'}
    for name, digest in finish['checkpoints'].items():
        assert manifest['files'][f'{label}/{name}'] == digest
    infer = finish['inference']
    expected_batch = min(cfg['batch'], cfg['test_rows'])
    assert infer['batch'] == expected_batch and infer['positions'] == expected_batch * nr_positions(totals, cfg)
    times = np.asarray(infer['seconds'])
    assert times.shape == (5,) and np.isfinite(times).all() and (times >= 0).all()
    close(infer['mean_seconds'], times.mean())
    assert finish['sparse_top1'].keys() == {'0', str(end), 'reload'}
    for check in finish['sparse_top1'].values():
        assert check['n'] == infer['positions'] and 0 <= check['mean_abs'] <= check['max_abs'] < np.inf
    assert 0 < budget['trainable'] <= budget['total']
    assert 0 < budget['nominal_active_all'] <= budget['total'] + budget['dictionary_encoder']
    assert 0 <= finish['peak_training_allocated_bytes'] <= finish['peak_training_reserved_bytes']
    assert np.isfinite(finish['wall_seconds']) and finish['wall_seconds'] >= clocks[end, 1]
    return dict(**identity, arm=label, **budget, optimizer_seconds_mix=float(clocks[mix, 0]),
                optimizer_seconds_total=float(clocks[end, 0]), train_wall_seconds=float(clocks[end, 1]),
                wall_seconds=finish['wall_seconds'], inputs=int(totals[-1, 0]), answers=int(totals[-1, 1]),
                tails=int(totals[-1, 2]), admitted=writing['admitted'], admission_fraction=writing['admitted'] / totals[-1, 1],
                gain_skipped_steps=writing['skipped'], clip_fraction=finish['clip_fraction'], inference_batch=infer['batch'],
                inference_ms=1000 * infer['mean_seconds'], inference_peak_ce_error=finish['sparse_top1']['reload']['max_abs'],
                peak_training_allocated_bytes=finish['peak_training_allocated_bytes'],
                peak_training_reserved_bytes=finish['peak_training_reserved_bytes'])


def audit_stream(u, cfg, refs, saved_stream, masks):
    import nat_data as data

    root = sae_collect.bind_run_corpus(u, cfg, refs['inputs'])
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    files = refs['inputs'][str(root)]['files']
    assert set(names) <= files.keys()
    if 'corpus' in cfg:
        path = root / 'manifest.json'
        sae_collect.verify_extra_manifest(u.read(path), u.sha(path))
        u.check_files(root, {name: files[name] for name in names})
    train, index, groups = (np.load(root / name, mmap_mode='r', allow_pickle=False) for name in names)
    reserved_end = sae_collect.corpus_reserved_end(cfg, data.RESERVED_END)
    pools, spans, audit = data.select_documents(train, index, cfg, reserved_end=reserved_end)
    expected = {name: dict(span=list(spans[name]), sha256=u.digest(*parts)) for name, parts in pools.items()}
    expected.update(deduplication=audit, reserved_span=[0, reserved_end],
                    calibration_sha256=u.digest(train[:data.CALIBRATION_ROWS], index[:data.CALIBRATION_ROWS]))
    assert saved_stream == expected
    held, held_index = pools['test']
    assert masks['index'].dtype == held_index.dtype
    np.testing.assert_array_equal(masks['index'], held_index)
    for key, mask in data.test_masks(held, groups, batch=cfg['batch']).items():
        np.testing.assert_array_equal(masks[key], mask)
    counts = [[exposure[k] for k in nr.EXPOSURES]
              for *_, exposure in data.updates(pools['train'][0], groups, cfg)]
    return np.pad(np.asarray(counts, dtype=np.int64).cumsum(0), ((1, 0), (0, 0)))


def check_pairing(reference, current, mode, fingerprints):
    assert sae_collect.corpus_path(reference['cfg']) == sae_collect.corpus_path(current['cfg']), 'mixed corpora'
    assert current['stream'] == reference['stream'], 'unpaired stream'
    for key, mask in reference['masks'].items():
        other = current['masks'][key]
        assert mask.dtype == other.dtype
        np.testing.assert_array_equal(mask, other)
    left, right = reference['cfg'], current['cfg']
    if mode == 'select':
        assert current['model'] == reference['model'] and current['fingerprint'] == reference['fingerprint']
        for key in METRICS:
            np.testing.assert_array_equal(current['native'][key], reference['native'][key])
    else:
        assert current['fingerprint'] not in fingerprints, 'duplicate model'
        assert current['cfg']['lm'] not in {item['lm'] for item in fingerprints.values()}, 'duplicate model label'
        assert {k: v for k, v in left.items() if k != 'lm'} == {k: v for k, v in right.items() if k != 'lm'}


def open_run(u, tag, upstream):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_v06_natural_continuation'
    u.check_files(root, manifest['files'])
    assert u.sha(path) == sha
    def file(name):
        return member(root, manifest, name)

    cfg, refs = u.read(file('config.json')), u.read(file('references.json'))
    assert cfg == manifest['config'] and refs == manifest['references']
    sae_collect.bind_run_corpus(u, cfg, refs['inputs'])
    nr.verify_upstream(u, refs['inputs'], upstream)
    assert u.read(file('inputs.json')) == refs['inputs']
    model = refs['model']
    assert model['label'] == cfg['lm'], 'model label differs from config'
    n10 = u.ROOT / 'remote/n10e/results'
    checkpoint = (u.ROOT / model['root'] / 'final.pt').relative_to(n10).as_posix()
    assert refs['inputs'][str(n10)]['files'][checkpoint] == model['hashes']['final.pt'], checkpoint
    for name, key in (('features.npz', 'features_sha256'), ('stream.json', 'stream_sha256'),
                      ('test_masks.npz', 'test_masks_sha256')):
        assert manifest['files'][name] == refs[key]
    access = file('access.json')
    u.read(access)
    for source, digest in manifest['sources'].items():
        assert manifest['files']['src/' + Path(source).name] == digest
    steps, end = cfg['eval_steps'], cfg['mix'] + cfg['review']
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == end and cfg['mix'] in steps
    labels = [arm['label'] for arm in cfg['arms']]
    assert 'native' not in labels and len(labels) == len(set(labels)) > 0
    masks = nr.read_masks(file('test_masks.npz'), cfg)
    counts = np.stack([masks[k].sum(1) for k in nr.BUCKETS], axis=-1)
    native = read_documents(file('native_document_sums.npz'), [0], counts, masks, 1)
    return dict(root=root, manifest=manifest, cfg=cfg, refs=refs, masks=masks, counts=counts, native=native,
                tag=tag, model=refs['model'], fingerprint=refs['base_fingerprint'], stream=u.read(file('stream.json')),
                provenance=dict(path=str(path), sha256=sha, lm=cfg['lm'], fingerprint=refs['base_fingerprint'],
                                access_sha256=manifest['files'][access.name]))


def read_run(u, run, expected_totals, *, retain_pairs):
    root, manifest, cfg = (run[key] for key in ('root', 'manifest', 'cfg'))
    masks, counts = run['masks'], run['counts']
    steps, mix, end = cfg['eval_steps'], cfg['mix'], cfg['mix'] + cfg['review']
    identity = dict(model=run['tag'], lm=cfg['lm'])
    rows, budgets, endpoints = [], [], {}
    recorded = nr.read_summary(member(root, manifest, 'summary.csv'))
    keep = {key: recorded.pop(key) for key in list(recorded) if key[0] == 'native'}
    zero_totals = np.zeros_like(expected_totals[:1])
    list(recount(keep, [0], 'native', run['native'], run['native']['top1'][0], counts, 1,
                 zero_totals, np.zeros((1, 2)), identity))
    for arm in cfg['arms']:
        label = arm['label']
        routes = 4 if arm['mode'] in FOUR else 1
        path = member(root, manifest, f'{label}/document_sums.npz')
        sums = read_documents(path, steps, counts, masks, routes)
        arm_rows = nr.read_summary(member(root, manifest, f'{label}/summary.csv'))
        for key, row in arm_rows.items():
            assert row == recorded.pop(key)
        totals, clocks, writing = trace_metrics(member(root, manifest, f'{label}/trace.csv'), cfg, arm, expected_totals)
        rows.extend(recount(arm_rows, steps, label, sums, run['native']['top1'][0], counts, routes, totals, clocks, identity))
        relative = f'{label}/top1_positions.npz'
        assert (relative in manifest['files']) == (cfg['test_rows'] >= 1024)
        if relative in manifest['files']:
            with np.load(root / relative, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['steps'], (mix, end))
                loss = archive['top1']
            assert loss.shape == (2, *masks['all'].shape) and loss.dtype == np.float32
            assert np.isfinite(loss).all() and (loss >= 0).all()
            close(nr.document_sums(loss, masks), sums['top1'][[steps.index(mix), -1]])
        budgets.append(budget_row(root, manifest, u, cfg, arm, totals, clocks, writing, identity))
        if retain_pairs:
            k = steps.index(mix)
            endpoints[label] = dict(mix={key: value[k].copy() for key, value in sums.items()},
                                    final={key: sums[key][-1].copy() for key in ('top1', 'mix')})
        del sums
    assert not recorded
    return rows, budgets, endpoints


def rank_variants(arms, rows):
    index = {(r['arm'], r['step'], r['bucket']): r for r in rows}
    assert len(index) == len(rows)
    table, selected = [], []
    families = {}
    for arm in arms:
        family = arm['family'] if 'family' in arm else arm['mode']
        families.setdefault(family, []).append(arm)
    for family in sorted(families):
        candidates = []
        for arm in families[family]:
            label = arm['label']
            overall = [index[label, step, 'all'] for step in SELECT_STEPS]
            tail = [index[label, step, 'tail']['top1_nll'] for step in SELECT_STEPS]
            assert all(value is not None for value in tail)
            scores = dict(mode=family, arm=label, model=overall[0]['model'],
                          overall_top1=float(np.mean([r['top1_nll'] for r in overall])),
                          tail_top1=float(np.mean(tail)),
                          uniform_mix=float(np.mean([r['uniform_nll'] for r in overall])))
            candidates.append((scores, arm))
        candidates.sort(key=lambda pair: tuple(pair[0][key] for key in ('overall_top1', 'tail_top1', 'arm')))
        selected.append(candidates[0][1])
        table.extend(dict(row, rank=i, selected=i == 1) for i, (row, _) in enumerate(candidates, 1))
    return table, selected


def pool_curves(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['arm'], row['step'], row['bucket']), []).append(row)
    for members in groups.values():
        first = members[0]
        fixed = {'arm', 'step', 'bucket', 'n', 'documents', *(f'route_available_{i}' for i in range(4))}
        assert all(all(row[k] == first[k] for k in fixed) for row in members)
        averaged = {}
        for key, value in first.items():
            if key in ('model', 'lm'):
                continue
            if key in fixed:
                averaged[key] = value
            elif value is None:
                assert all(row[key] is None for row in members)
                averaged[key] = None
            else:
                averaged[key] = float(np.mean([row[key] for row in members]))
        yield dict(model='pooled', lm='pooled', **averaged, n_models=len(members))


def milestone_rows(rows, mix):
    curves = {}
    for row in rows:
        curves.setdefault((row['model'], row['lm'], row['arm'], row['bucket']), []).append(row)
    for (model, lm, arm, bucket), members in curves.items():
        eligible = sorted((r for r in members if 0 < r['step'] <= mix), key=lambda r: r['step'])
        threshold = .001 if bucket in ('all', 'common') else .005
        qualifies = [r['top1_minus_native_nll'] is not None and r['top1_minus_native_nll'] <= -threshold for r in eligible]
        confirm_index = next((i for i in range(1, len(qualifies)) if qualifies[i-1] and qualifies[i]), None)
        confirm = eligible[confirm_index] if confirm_index is not None else None
        later = qualifies[confirm_index + 1:] if confirm is not None else []
        yield dict(model=model, lm=lm, arm=arm, bucket=bucket, n=members[0]['n'], threshold=threshold,
                   hit=confirm is not None, miss=confirm is None,
                   first_step=eligible[confirm_index - 1]['step'] if confirm is not None else None,
                   confirm_step=confirm['step'] if confirm is not None else None,
                   eligible_points=len(eligible), qualifying_points=sum(qualifies),
                   qualifying_fraction=sum(qualifies) / len(eligible), post_confirm_points=len(later),
                   sustained_fraction=sum(later) / len(later) if later else None,
                   **{f'confirm_{k}': confirm[k] if confirm is not None else None
                      for k in ('inputs', 'answers', 'tails', 'optimizer_seconds')})


def contrasts(endpoints, native, labels, pairs):
    def values(arm, stage, metric):
        return np.stack([model[arm][stage][metric] for model in endpoints])

    for arm, base in pairs:
        for metric in ('top1', 'mix'):
            mix = values(arm, 'mix', metric) - values(base, 'mix', metric)
            final = values(arm, 'final', metric) - values(base, 'final', metric)
            for stage, delta in (('mix', mix), ('final', final), ('retention_rise', final - mix)):
                yield dict(arm=arm, base=base, stage=stage, metric=metric, reference_metric=metric), delta
    for label in labels:
        top1 = values(label, 'mix', 'top1')
        yield dict(arm=label, base='native', stage='mix', metric='top1', reference_metric='top1'), top1 - native
        for metric in ('mix', 'oracle', 'uniform'):
            yield dict(arm=label, base=label, stage='mix', metric='top1', reference_metric=metric), top1 - values(label, 'mix', metric)


def paired_rows(endpoints, native, labels, pairs, counts, seed, *, draws=nr.DRAWS):
    stream = iter(contrasts(endpoints, native, labels, pairs))
    while batch := list(islice(stream, CONTRAST_BATCH)):
        meta, delta = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(delta, axis=2), counts, seed=seed, draws=draws)
        keys = (dict(item, bucket=bucket) for item in meta for bucket in nr.BUCKETS)
        yield from (dict(key, **stat) for key, stat in zip(keys, stats, strict=True))


def run(mode, tag, tags, explicit=None, seed=SEED):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and len(tags) == len(set(tags)) > 0
    assert all(name.isidentifier() and name not in (tag, 'pooled') for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    upstream, fingerprints, sources = {}, {}, {}
    rows, budgets, arms, endpoints, native = [], [], [], [], []
    for i, name in enumerate(tags):
        current = open_run(u, name, upstream)
        cfg = current['cfg']
        if i == 0:
            reference = current
            expected_totals = audit_stream(u, cfg, current['refs'], current['stream'], current['masks'])
        else:
            check_pairing(reference, current, mode, fingerprints)
        fingerprints[current['fingerprint']] = current['provenance']
        sources[name] = current['provenance']
        if mode == 'select':
            assert set(SELECT_STEPS) <= set(cfg['eval_steps']) and max(SELECT_STEPS) <= cfg['mix']
            assert not {arm['label'] for arm in arms} & {arm['label'] for arm in cfg['arms']}
        arms.extend(cfg['arms'])
        per_model, costs, ends = read_run(u, current, expected_totals, retain_pairs=mode == 'analyze')
        rows.extend(per_model)
        budgets.extend(costs)
        if mode == 'analyze':
            endpoints.append(ends)
            native.append(current['native']['top1'][0])
        print(name, 'verified and recounted', flush=True)
    nr.write_csv(out / 'model_summary.csv', rows)
    nr.write_csv(out / 'budget.csv', budgets)
    settings = dict(mode=mode, command=[sys.executable, *sys.argv], numpy=np.__version__,
                    scoring='Token NLL from document sums divided by exact bucket counts. Empty bucket means are blank.')
    if mode == 'select':
        ranked, selected = rank_variants(arms, rows)
        nr.write_csv(out / 'ranked.csv', ranked)
        u.save(out / 'selected.json', selected)
        settings.update(selection_steps=SELECT_STEPS, sort_keys=['overall_top1', 'tail_top1', 'arm'])
    else:
        labels = [arm['label'] for arm in reference['cfg']['arms']]
        pairs = nr.comparison_pairs(labels, explicit)
        curves = list(pool_curves(rows))
        nr.write_csv(out / 'curves.csv', curves)
        nr.write_csv(out / 'milestones.csv', list(milestone_rows([*rows, *curves], reference['cfg']['mix'])))
        nr.write_csv(out / 'paired.csv', list(paired_rows(endpoints, np.stack(native), labels, pairs,
                                                       reference['counts'], seed)))
        settings.update(pairs=pairs, bootstrap_seed=seed, bootstrap_draws=nr.DRAWS,
                        interval='Fixed models, paired document resampling with common draws and token-weighted bucket means.',
                        milestone='Relative to native. Two consecutive nonzero mix evaluations. Sustained fraction uses scheduled mix points strictly after confirmation and is blank when none remain.')
    import nat_data
    paths = [Path(name).resolve() for name in (__file__, nr.__file__, nat_data.__file__, sae_collect.__file__)]
    if 'corpus' in reference['cfg']:
        settings['corpus'] = reference['cfg']['corpus']
    code = {path.name: u.sha(path) for path in paths}
    src = out / 'src'
    src.mkdir()
    for path in paths:
        shutil.copyfile(path, src / path.name)
    assert all(u.sha(path) == u.sha(src / path.name) == code[path.name] for path in paths)
    assert all(u.sha(Path(item['path'])) == item['sha256'] for item in sources.values())
    for location, item in upstream.items():
        assert u.sha(Path(location) / 'manifest.json') == item['manifest_sha256']
        u.check_files(Path(location), item['files'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_v06_report', sources=sources, upstream=upstream, stream=reference['stream'],
                     settings=settings, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='mode', required=True)
    for mode in ('select', 'analyze'):
        command = commands.add_parser(mode)
        command.add_argument('out')
        command.add_argument('runs', nargs='+')
        if mode == 'analyze':
            command.add_argument('--pairs', nargs='+', required=True)
            command.add_argument('--seed', type=int, default=SEED)
    args = cli.parse_args()
    if args.mode == 'select':
        run(args.mode, args.out, args.runs)
    else:
        run(args.mode, args.out, args.runs, args.pairs, args.seed)
