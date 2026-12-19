"""Compare deployed CE on four matched frozen LMs across continuation reports."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

import nat_report as nr


V06_REPORT = 'v5_v06_report'
T4_REPORT = 'v5_natural_qk_report'
BASELINE_ATOL = 5e-6
STAGES = ('mix', 'final', 'retention_rise')
COSTS = (*nr.EXPOSURES, 'optimizer_seconds', 'train_wall_seconds', 'wall_seconds')
RATIO_COSTS = ('answers', 'optimizer_seconds', 'train_wall_seconds', 'tails')


def same_arrays(actual, expected):
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        np.testing.assert_array_equal(actual[name], value, err_msg=name)


def require_native(actual, native, counts):
    """Bound the absolute difference in mean CE for every document and bucket."""
    assert actual.shape == native.shape == counts.shape
    assert np.all(np.abs(actual - native) <= BASELINE_ATOL * counts), 'step 0 differs from native'


def pair_runs(reference, current):
    """Join by LM identity and establish a common document and training index."""
    assert reference.keys() == current.keys(), 'different LM sets'
    for lm, left in reference.items():
        right = current[lm]
        assert left['identity'] == right['identity'], (lm, 'config, model or stream differs')
        same_arrays(right['documents'], left['documents'])
        require_native(right['native'], left['native'], left['documents']['counts'])


def read_v06_sums(path, steps, documents):
    with np.load(path, allow_pickle=False) as archive:
        same_arrays(archive, documents)
        np.testing.assert_array_equal(archive['steps'], steps)
        np.testing.assert_array_equal(archive['buckets'], nr.BUCKETS)
        return archive['top1']


def check_sums(sums, steps, counts):
    assert sums.shape == (len(steps), *counts.shape) and sums.dtype == np.float64
    assert np.isfinite(sums).all() and (sums >= 0).all()
    assert not sums[:, counts == 0].any()


def open_source(u, analysis, tag, source, t4):
    assert tag.isidentifier()
    root = analysis / tag
    path = root / 'manifest.json'
    assert Path(source['path']).resolve() == path.resolve(), tag
    assert u.sha(path) == source['sha256'], tag
    manifest = u.read(path)
    assert manifest['kind'] == ('v5_natural_qk_continuation' if t4 else 'v5_v06_natural_continuation')
    files = manifest['files']
    cfg, refs = manifest['config'], manifest['references']
    lm = cfg['lm']
    assert lm == source['lm'] == refs['model']['label'] and lm != 'pooled'
    fingerprint_field = 'base_fingerprint' if t4 else 'fingerprint'
    assert refs['base_fingerprint'] == source[fingerprint_field]
    labels = [arm['label'] for arm in cfg['arms']]
    assert labels and len(labels) == len(set(labels))
    assert all(label.isidentifier() and label != 'native' for label in labels)
    steps = cfg['eval_steps']
    end = cfg['mix'] + cfg['review']
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == end and cfg['mix'] in steps
    native_file = 'native_step0.npz' if t4 else 'native_document_sums.npz'
    used = ['config.json', 'references.json', 'stream.json', 'test_masks.npz', native_file]
    used.extend(f'{label}/trace.csv' for label in labels)
    if not t4:
        used.extend(f'{label}/document_sums.npz' for label in labels)
    members = {name: files[name] for name in used}
    u.check_files(root, members)
    assert u.read(root / 'config.json') == cfg and u.read(root / 'references.json') == refs
    for name, key in (('stream.json', 'stream_sha256'), ('test_masks.npz', 'test_masks_sha256')):
        assert members[name] == refs[key], name
    stream = u.read(root / 'stream.json')
    for split, first, length in (('train', cfg['train_start'], cfg['batch'] * end),
                                 ('test', cfg['test_start'], cfg['test_rows'])):
        assert stream[split]['span'] == [first, first + length]
    masks = nr.read_masks(root / 'test_masks.npz', cfg)
    counts = np.stack([masks[bucket].sum(axis=1) for bucket in nr.BUCKETS], axis=-1)
    documents = dict(counts=counts, line=masks['line'], index=masks['index'])
    shape = masks['all'].shape
    if t4:
        loss = nr.read_losses(root / native_file, [0], shape)
        native = nr.document_sums(loss, masks)
    else:
        native = read_v06_sums(root / native_file, [0], documents)
    check_sums(native, [0], counts)
    identity = dict(config={key: value for key, value in cfg.items() if key != 'arms'}, stream=stream,
                    **{key: refs[key] for key in ('base_fingerprint', 'model', 'stream_sha256', 'test_masks_sha256')})
    return dict(tag=tag, root=root, cfg=cfg, identity=identity, documents=documents, native=native[0],
                positions=shape[1], labels=labels, provenance=dict(path=str(path), sha256=source['sha256'], files=members))


def read_records(path):
    records = {}
    for row in nr.csv_rows(path):
        key = (row['model'], row['arm'], int(row['step']), row['bucket'])
        assert key not in records, key
        records[key] = row
    return records


def recount_arm(run, label, sums, records, t4):
    """Recount loss sums and denominators and bind each cost to its source trace."""
    cfg, tag = run['cfg'], run['tag']
    steps = cfg['eval_steps']
    counts = run['documents']['counts']
    check_sums(sums, steps, counts)
    start_error = np.abs(sums[0] - run['native'])
    populated = counts > 0
    start = dict(max_abs_nll=float((start_error[populated] / counts[populated]).max()),
                 above_tolerance=int(np.count_nonzero(start_error > BASELINE_ATOL * counts)),
                 document_buckets=int(counts.size), populated_document_buckets=int(populated.sum()))
    totals, clocks = nr.read_trace(run['root'] / label / 'trace.csv', cfg, run['positions'])
    loss_key = 'nll_sum' if t4 else 'top1_nll_sum'
    wall_key = 'elapsed_wall_seconds' if t4 else 'wall_seconds'
    numerators = sums.sum(axis=1)
    ns = counts.sum(0)
    costs = []
    for step, row_sums in zip(steps, numerators, strict=True):
        wall = float(records[tag, label, step, 'all'][wall_key])
        assert np.isfinite(wall) and wall >= 0 and (not costs or wall >= costs[-1]['wall_seconds'])
        optimizer_seconds, train_wall_seconds = clocks[step]
        exposure = dict(zip(nr.EXPOSURES, map(int, totals[step]), strict=True))
        for bucket, n, numerator in zip(nr.BUCKETS, ns, row_sums, strict=True):
            row = records.pop((tag, label, step, bucket))
            assert row['lm'] == cfg['lm'] and int(row['n']) == n
            np.testing.assert_allclose(float(row[loss_key]), numerator, atol=1e-12, rtol=1e-12)
            logged = [int(row[key]) for key in nr.EXPOSURES]
            np.testing.assert_array_equal(logged, totals[step])
            np.testing.assert_allclose([float(row['optimizer_seconds']), float(row['train_wall_seconds'])],
                                       clocks[step], atol=1e-12, rtol=1e-12)
            assert float(row[wall_key]) == wall
        costs.append(dict(**exposure, optimizer_seconds=float(optimizer_seconds),
                          train_wall_seconds=float(train_wall_seconds), wall_seconds=wall))
    endpoints = sums[[steps.index(cfg['mix']), -1]]
    return dict(numerators=numerators, endpoints=endpoints, costs=costs, totals=totals, start=start)


def open_report(u, analysis, name):
    root = analysis / name
    path = root / 'manifest.json'
    digest = u.sha(path)
    report = u.read(path)
    assert report['kind'] in (V06_REPORT, T4_REPORT)
    u.check_files(root, report['files'])
    t4 = report['kind'] == T4_REPORT
    runs = {}
    for tag, source in report['sources'].items():
        run = open_source(u, analysis, tag, source, t4)
        lm = run['cfg']['lm']
        assert lm not in runs, lm
        runs[lm] = run
    assert len(runs) == len({run['identity']['base_fingerprint'] for run in runs.values()}) == 4
    first = next(iter(runs.values()))
    labels, documents = first['labels'], first['documents']
    steps = first['cfg']['eval_steps']
    for run in runs.values():
        assert run['cfg']['arms'] == first['cfg']['arms']
        assert {k: v for k, v in run['cfg'].items() if k != 'lm'} == {
            k: v for k, v in first['cfg'].items() if k != 'lm'}
        assert run['identity']['stream'] == first['identity']['stream']
        assert run['identity']['test_masks_sha256'] == first['identity']['test_masks_sha256']
        same_arrays(run['documents'], documents)
    metrics = 'metrics.csv' if t4 else 'model_summary.csv'
    assert metrics in report['files']
    records = read_records(root / metrics)
    arms = {label: {} for label in labels}
    if t4:
        assert 'document_sums.npz' in report['files']
        with np.load(root / 'document_sums.npz', allow_pickle=False) as archive:
            same_arrays(archive, documents)
            np.testing.assert_array_equal(archive['step'], steps)
            np.testing.assert_array_equal(archive['bucket'], nr.BUCKETS)
            np.testing.assert_array_equal(archive['arm'], labels)
            lms = archive['lm'].tolist()
            assert len(lms) == len(runs) and set(lms) == runs.keys()
            np.testing.assert_array_equal(archive['model'], [runs[lm]['tag'] for lm in lms])
            sums = archive['sums']
        assert sums.shape == (4, len(labels), len(steps), *documents['counts'].shape)
        for m, lm in enumerate(lms):
            for a, label in enumerate(labels):
                arms[label][lm] = recount_arm(runs[lm], label, sums[m, a], records, t4)
    else:
        for lm, run in runs.items():
            for label in labels:
                sums = read_v06_sums(run['root'] / label / 'document_sums.npz', steps, documents)
                arms[label][lm] = recount_arm(run, label, sums, records, t4)
    assert not records, 'extra recorded evaluations'
    assert u.sha(path) == digest
    return runs, arms, dict(path=str(path), sha256=digest, kind=report['kind'],
                            sources={run['tag']: run['provenance'] for run in runs.values()})


def add_arms(arms, incoming):
    assert not arms.keys() & incoming.keys(), ('duplicate arm labels', arms.keys() & incoming.keys())
    arms.update(incoming)


def curve_rows(label, steps, mix, numerators, native, counts, costs, n_models):
    ns = counts.sum(axis=0)
    at_mix = numerators[steps.index(mix)]
    for i, step in enumerate(steps):
        for j, bucket in enumerate(nr.BUCKETS):
            n = int(ns[j])
            total = numerators[i, j]
            yield dict(arm=label, step=step, bucket=bucket, n=n, documents=int(np.count_nonzero(counts[:, j])),
                       n_models=n_models, native_nll=float(native[j] / n) if n else None,
                       nll=float(total / n) if n else None,
                       delta=float((total - native[j]) / n) if n else None,
                       delta_vs_mix=float((total - at_mix[j]) / n) if n else None, **costs[i])


def pooled_curves(label, steps, mix, models, native, counts):
    numerators = np.mean([model['numerators'] for model in models], axis=0)
    costs = [{key: float(np.mean([row[key] for row in group])) for key in COSTS}
             for group in zip(*(model['costs'] for model in models), strict=True)]
    return list(curve_rows(label, steps, mix, numerators, native.mean(axis=0), counts, costs, len(models)))


def milestone(points, mix, targets, ns):
    """Confirm on consecutive scheduled nonzero mix points for every target."""
    eligible = [row for row in points if 0 < row['step'] <= mix]
    qualifies = [all(row[bucket] is not None and row[bucket] <= -threshold
                     for bucket, threshold in targets.items()) for row in eligible]
    index = next((i for i in range(1, len(eligible)) if qualifies[i - 1] and qualifies[i]), None)
    hit = index is not None
    confirm = eligible[index] if hit else None
    later = qualifies[index + 1:] if hit else None
    primary = next(iter(targets))
    joint = len(targets) == 2
    return dict(bucket='joint' if joint else primary, n=ns[primary], threshold=targets[primary],
                tail_n=ns['tail'] if joint else None, tail_threshold=targets['tail'] if joint else None,
                hit=hit, miss=not hit, first_step=eligible[index - 1]['step'] if hit else None,
                confirm_step=confirm['step'] if hit else None, eligible_points=len(eligible),
                qualifying_points=sum(qualifies), post_confirm_points=len(later) if hit else None,
                sustained_points=sum(later) if hit else None,
                sustained_fraction=sum(later) / len(later) if later else None,
                **{f'confirm_{key}': confirm[key] if hit else None for key in COSTS})


def milestone_rows(lm, label, curves, mix):
    points, ns = {}, {}
    for row in curves:
        step, bucket = row['step'], row['bucket']
        if step not in points:
            points[step] = dict(step=step, **{key: row[key] for key in COSTS})
        points[step][bucket] = row['delta']
        ns[bucket] = row['n']
    ordered = [points[step] for step in sorted(points)]
    targets = [{bucket: threshold} for bucket in nr.BUCKETS
               for threshold in ((.001, .005) if bucket in ('all', 'common') else (.005, .010))]
    targets.append({'all': .005, 'tail': .010})
    return [dict(lm=lm, arm=label, **milestone(ordered, mix, target, ns)) for target in targets]


def efficiency_rows(milestones, pairs):
    by_arm = {}
    for row in milestones:
        key = (row['lm'], row['bucket'], row['threshold'], row['tail_threshold'])
        by_arm.setdefault(row['arm'], {})[key] = row
    for arm, base in pairs:
        for key, treated in by_arm[arm].items():
            control = by_arm[base][key]
            lm, bucket, threshold, tail_threshold = key
            both_hit = treated['hit'] and control['hit']
            ratios = {}
            for cost in RATIO_COSTS:
                field = 'confirm_' + cost
                denominator = control[field]
                ratios[cost + '_ratio'] = treated[field] / denominator if both_hit and denominator > 0 else None
            yield dict(lm=lm, arm=arm, base=base, bucket=bucket, threshold=threshold,
                       tail_threshold=tail_threshold, arm_hit=treated['hit'], base_hit=control['hit'],
                       arm_confirm_step=treated['confirm_step'], base_confirm_step=control['confirm_step'], **ratios)


def paired_rows(arms, lms, pairs, counts, seed, *, draws=nr.DRAWS):
    for arm, base in pairs:
        delta = np.stack([arms[arm][lm]['endpoints'] - arms[base][lm]['endpoints'] for lm in lms])
        mix, final = delta[:, 0], delta[:, 1]
        contrasts = np.stack((mix, final, final - mix), axis=2)
        stats = nr.bootstrap(contrasts, counts, seed=seed, draws=draws)
        keys = ((stage, bucket) for stage in STAGES for bucket in nr.BUCKETS)
        for (stage, bucket), values in zip(keys, stats, strict=True):
            yield dict(arm=arm, base=base, stage=stage, bucket=bucket, **values)


def select_arms(arms, excluded, explicit):
    excluded = set(excluded)
    assert excluded <= arms.keys(), ('unknown excluded arm labels', excluded - arms.keys())
    included = {label: models for label, models in arms.items() if label not in excluded}
    pairs = nr.comparison_pairs(list(included), explicit)
    return included, pairs


def start_audit_rows(arms, excluded):
    for label, models in arms.items():
        summaries = [model['start'] for model in models.values()]
        above = sum(row['above_tolerance'] for row in summaries)
        is_excluded = label in excluded
        assert is_excluded or above == 0, (label, 'step 0 differs from native', above)
        yield dict(arm=label, excluded=is_excluded, n_models=len(models), tolerance=BASELINE_ATOL,
                   max_abs_nll=max(row['max_abs_nll'] for row in summaries), above_tolerance=above,
                   document_buckets=sum(row['document_buckets'] for row in summaries),
                   populated_document_buckets=sum(row['populated_document_buckets'] for row in summaries))


def run(tag, reports, explicit, seed, excluded=()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and reports and len(reports) == len(set(reports))
    assert all(name.isidentifier() and name != tag for name in reports)
    analysis = u.ROOT / 'analysis'
    reference, arms, sources = None, {}, {}
    for name in reports:
        runs, incoming, sources[name] = open_report(u, analysis, name)
        if reference is None:
            reference = runs
        else:
            pair_runs(reference, runs)
        add_arms(arms, incoming)
    lms = sorted(reference)
    first = reference[lms[0]]
    counts = first['documents']['counts']
    steps, mix = first['cfg']['eval_steps'], first['cfg']['mix']
    native = np.stack([reference[lm]['native'].sum(axis=0) for lm in lms])
    expected_totals = next(iter(arms.values()))[lms[0]]['totals']
    for label, models in arms.items():
        for lm, model in models.items():
            np.testing.assert_array_equal(model['totals'], expected_totals, err_msg=f'{lm}/{label}')
    start_audit = list(start_audit_rows(arms, excluded))
    arms, pairs = select_arms(arms, excluded, explicit)
    curves, milestones = [], []
    for label, by_lm in arms.items():
        models = [by_lm[lm] for lm in lms]
        for lm, model, baseline in zip(lms, models, native, strict=True):
            panel = curve_rows(label, steps, mix, model['numerators'], baseline, counts, model['costs'], 1)
            milestones.extend(milestone_rows(lm, label, panel, mix))
        pooled = pooled_curves(label, steps, mix, models, native, counts)
        curves.extend(pooled)
        milestones.extend(milestone_rows('pooled', label, pooled, mix))
    paired = list(paired_rows(arms, lms, pairs, counts, seed))
    efficiency = list(efficiency_rows(milestones, pairs))
    for item in sources.values():
        assert u.sha(Path(item['path'])) == item['sha256']
        for source in item['sources'].values():
            path = Path(source['path'])
            assert u.sha(path) == source['sha256']
            u.check_files(path.parent, source['files'])

    out = analysis / tag
    out.mkdir(parents=True, exist_ok=False)
    nr.write_csv(out / 'start_audit.csv', start_audit)
    nr.write_csv(out / 'curves.csv', curves)
    nr.write_csv(out / 'paired.csv', paired)
    nr.write_csv(out / 'milestone.csv', milestones)
    nr.write_csv(out / 'efficiency.csv', efficiency)
    src = out / 'src'
    src.mkdir()
    code = {}
    for name in (__file__, nr.__file__):
        path = Path(name).resolve()
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == u.sha(path) == code[path.name]
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, lms=lms, pairs=pairs,
                    reports=sources, steps=steps, mix=mix, baseline_report=reports[0],
                    excluded_arms=sorted(set(excluded)),
                    baseline_atol_per_document_token=BASELINE_ATOL,
                    pooling='Mean loss sums and costs across four fixed LMs. Divide loss sums by the shared bucket token count once.',
                    baseline='Matched native controls must agree within tolerance. Every arm is recounted and its source-native step 0 differences are recorded. Only explicitly excluded arms may exceed tolerance. Curves and milestones use the first report native for each LM.',
                    start_audit='One row per arm across the four source LMs. Max and exceedance count use absolute differences of document-bucket mean NLL for populated buckets. The audit also records total and populated document-bucket counts.',
                    scoring='V06-family deployed Top1 CE and T4 deployed CE. Delta is arm minus native. Delta vs mix uses the same arm at mix as reference.',
                    bootstrap_seed=seed, bootstrap_draws=nr.DRAWS, draw_batch=nr.DRAW_BATCH,
                    interval='95% percentile paired document bootstrap with common draws, fixed LMs and positive bucket denominators.',
                    contrast='Treatment minus control. Retention rise is the final contrast minus the mix contrast.',
                    milestones='First two consecutive qualifying scheduled evaluations from step > 0 through mix. Both targets must qualify at both points for the joint milestone. Sustained denominators count later scheduled mix points.',
                    efficiency='Treatment cost divided by control cost at their respective confirmations. Blank if either misses or the control cost is zero. No interpolation.',
                    costs='Answers and tails count supervised targets. Tail targets present and tail inputs record exposure. Optimizer time, summed update wall time and elapsed wall time are reported separately.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_transfer_compare', sources=sources, code=code, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--reports', nargs='+', required=True)
    parser.add_argument('--pairs', nargs='+', required=True, metavar='ARM:BASE')
    parser.add_argument('--exclude', nargs='+', default=(), metavar='ARM')
    parser.add_argument('--seed', type=int, default=121806)
    args = parser.parse_args()
    run(args.tag, args.reports, args.pairs, args.seed, args.exclude)
