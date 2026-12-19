"""Match observed-label review to the ordinary CE learning-rate path."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import nat_review
import review_branch as branch
from review_branch import mass, member, nr, nt, report, trainer, v06


MIX, END = branch.MIX, branch.END
CALIBRATION, DOCUMENTS = 512, 2048
RATES = (0., .03125, .0625, .125, .25, .5, .75, 1.)
PARTIAL = RATES[1:-1]
REUSED = ('frozen', 'ordinary', 'observed')


def rate_policy(rate):
    if rate == 0:
        return 'frozen'
    if rate == 1:
        return 'ordinary'
    return f'rate_{rate:g}'


STEPS = dict(frozen=MIX, ordinary=END, observed=END,
             **{rate_policy(rate): END for rate in PARTIAL})


def bracket(rates, losses, target):
    """Find the first adjacent pair in rate order, allowing either loss direction."""
    for left, (a, b) in enumerate(zip(losses[:-1], losses[1:], strict=True)):
        if min(a, b) <= target <= max(a, b):
            right = left + 1
            return dict(matched=True, left_rate=rates[left], right_rate=rates[right],
                        left_nll=float(a), right_nll=float(b),
                        right_weight=float((target - a) / (b - a)) if a != b else 0.)
    return dict(matched=False, left_rate=None, right_rate=None, left_nll=None,
                right_nll=None, right_weight=None)


def fit_match(panels, counts, calibration):
    metric = mass.METRICS.index('nll')
    bucket = nr.BUCKETS.index('common')
    n = counts[:calibration, bucket].sum()
    assert n > 0, 'No common targets in calibration'

    def mean(policy):
        return float(panels[policy][:, metric, :calibration, bucket].mean(axis=0).sum() / n)

    target = mean('observed')
    losses = [mean(rate_policy(rate)) for rate in RATES]
    return dict(target_nll=target, **bracket(RATES, losses, target))


def differences(panels, match):
    frozen, observed = panels['frozen'], panels['observed']
    for rate in RATES[1:]:
        policy = rate_policy(rate)
        yield (policy, 'frozen'), panels[policy] - frozen
    yield ('observed', 'frozen'), observed - frozen
    if match['matched']:
        left = rate_policy(match['left_rate'])
        right = rate_policy(match['right_rate'])
        weight = match['right_weight']
        left_gap, right_gap = panels[left] - frozen, panels[right] - frozen
        interpolated_gap = (1 - weight) * left_gap + weight * right_gap
        yield ('interpolated_ordinary', 'frozen'), interpolated_gap
        yield ('observed', 'interpolated_ordinary'), (observed - frozen) - interpolated_gap
        yield ('observed', left), observed - panels[left]
        yield ('observed', right), observed - panels[right]


def contrast_rows(panels, counts, match, calibration, draws):
    keys = [(metric, bucket) for metric in mass.METRICS for bucket in nr.BUCKETS]
    cal, test = counts[:calibration], counts[calibration:]
    support = cal.sum(axis=0)
    for (policy, base), delta in differences(panels, match):
        identity = dict(policy=policy, base_policy=base)
        total = delta[:, :, :calibration].mean(axis=0).sum(axis=1)
        for i, (metric, bucket) in enumerate(keys):
            m, b = divmod(i, len(nr.BUCKETS))
            yield dict(**identity, split='calibration', metric=metric, bucket=bucket,
                       n=int(support[b]), documents=int(np.count_nonzero(cal[:, b])),
                       calibration_delta=float(total[m, b] / support[b]) if support[b] else None,
                       test_statistics={})
        stats = nr.bootstrap(delta[:, :, calibration:].transpose(0, 2, 1, 3),
                             test, seed=nr.SEED, draws=draws)
        for i, ((metric, bucket), stat) in enumerate(zip(keys, stats, strict=True)):
            b = i % len(nr.BUCKETS)
            yield dict(**identity, split='test', metric=metric, bucket=bucket,
                       n=int(test[:, b].sum()), documents=int(np.count_nonzero(test[:, b])),
                       calibration_delta=None, test_statistics=stat)


def open_prior(u, tag, runs, arms, upstream):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_review_branch'
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest
    prior = dict(root=root, manifest=manifest)
    tags = [source['tag'] for source in runs]
    lms = [source['cfg']['lm'] for source in runs]
    assert manifest['runs'] == {source['tag']: source['provenance'] for source in runs}
    assert manifest['upstream'] == upstream
    settings = manifest['settings']
    options = settings['options']
    assert options['name'] == tag and options['runs'] == tags and set(arms) <= set(options['arms'])
    assert settings['steps'] == branch.STEPS and settings['stream'] == runs[0]['stream']
    assert settings['sums_axes'] == ['model', 'arm_policy', 'metric', 'document', 'bucket']
    assert u.read(member(prior, 'settings.json')) == settings
    assert manifest['files']['access.json'] == manifest['access_sha256']
    assert u.read(member(prior, 'verification.json')) == manifest['verification']
    for name, sha in manifest['sources'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    counts, masks = runs[0]['counts'], runs[0]['masks']
    path = member(prior, 'document_sums.npz')
    with np.load(path, allow_pickle=False) as saved:
        assert u.sha(path) == manifest['files'][path.name]
        for key, expected in (('model', tags), ('lm', lms), ('metrics', mass.METRICS),
                              ('buckets', nr.BUCKETS), ('counts', counts),
                              ('line', masks['line']), ('index', masks['index'])):
            np.testing.assert_array_equal(saved[key], expected, err_msg=key)
        for key, expected in (('counts', counts), ('line', masks['line']), ('index', masks['index'])):
            assert saved[key].dtype == expected.dtype, key
        keys = list(zip(saved['arm'].tolist(), saved['policy'].tolist(), strict=True))
        assert keys == [(arm, policy) for arm in options['arms'] for policy in branch.STEPS]
        assert len(keys) == len(set(keys))
        np.testing.assert_array_equal(saved['step'], [branch.STEPS[policy] for _, policy in keys])
        sums = saved['sums']
    assert sums.dtype == np.float64 and sums.shape == (len(runs), len(keys), len(mass.METRICS), *counts.shape)
    assert np.isfinite(sums).all() and (sums >= 0).all() and not sums[..., counts == 0].any()
    np.testing.assert_allclose(sums[:, :, 0], sums[:, :, 1] + sums[:, :, 2], rtol=1e-12, atol=1e-10)
    hits = sums[:, :, mass.METRICS.index('within_acc')]
    assert (hits <= counts).all() and (hits == np.floor(hits)).all()
    reused = {key: sums[:, i] for i, key in enumerate(keys) if key[0] in arms and key[1] in REUSED}
    model_rows = nr.csv_rows(member(prior, 'model_summary.csv'))
    recorded = {(r['model'], r['arm'], r['policy'], r['bucket']): r for r in model_rows}
    assert len(recorded) == len(model_rows)
    for i, (model, lm) in enumerate(zip(tags, lms, strict=True)):
        panel = {key: value[i] for key, value in reused.items()}
        for row in mass.summary_rows(dict(model=model, lm=lm, n_models=1), panel, counts, STEPS):
            key = model, row['arm'], row['stage'], row['bucket']
            old = recorded[key]
            assert old['lm'] == lm and int(old['n_models']) == 1
            for field in ('step', 'n', 'documents'):
                assert int(old[field]) == row[field], (key, field)
            for metric in mass.METRICS:
                value = row[metric]
                assert (old[metric] == '' if value is None else float(old[metric]) == value), (key, metric)
    return prior, dict(path=str(root / 'manifest.json'), sha256=digest), reused


def check_prior_trace(rows, trace, groups, *, ordinary):
    for step, (row, expected) in enumerate(zip(rows, trace[MIX:], strict=True), MIX + 1):
        assert int(row['step']) == int(expected['step']) == step and int(row['review_step']) == step - MIX
        assert all(int(row[key]) == int(expected[key]) for key in nr.EXPOSURES)
        assert all(int(row[f'{group}_adam_step']) == step for group in groups)
        assert all(math.isfinite(float(row[key])) and float(row[key]) >= 0
                   for key in ('ce', 'grad_norm', 'step_seconds'))
        if ordinary:
            assert all(float(row[key]) == float(expected[key]) for key in ('ce', 'grad_norm')), step


def prior_arm(u, source, prior, arm, totals, index, reused):
    tag, label = source['tag'], arm['label']
    cfg, counts, masks = (source[key] for key in ('cfg', 'counts', 'masks'))
    finish = u.read(member(source, f'{label}/finish.json'))
    assert finish['reload_matches'] is True
    trace_path = member(source, f'{label}/trace.csv')
    _, clocks, _ = report.trace_metrics(trace_path, cfg, arm, totals)
    trace = nr.csv_rows(trace_path)
    start, mix_sha = branch.archived_stage(u, source, arm, 'mix.pt', MIX, totals, clocks, finish)
    final, final_sha = branch.archived_stage(u, source, arm, 'final.pt', END, totals, clocks, finish)
    assert final['progress'] == finish['progress']
    audit = prior['manifest']['verification'][tag][label]
    assert (audit['mix_sha256'], audit['archived_final_sha256']) == (mix_sha, final_sha)
    assert audit['ordinary']['archived_state_exact'] is True
    for policy in ('frozen', 'ordinary'):
        assert audit[policy]['max_abs_document_bucket_mean_error'] == 0
        assert all(value == 0 for value in audit[policy]['bucket_mean_errors'].values())
    archived = report.read_documents(member(source, f'{label}/document_sums.npz'), cfg['eval_steps'],
                                     counts, masks, 1)['top1']
    logged = nr.read_summary(member(source, f'{label}/summary.csv'))
    run_logged = nr.read_summary(member(source, 'summary.csv'))
    times = []
    for policy, step in (('frozen', MIX), ('ordinary', END)):
        expected = archived[cfg['eval_steps'].index(step)]
        assert all(logged[label, step, b] == run_logged[label, step, b] for b in nr.BUCKETS)
        # U4 stores FP64 decomposed NLL. The exact FP32 equality is certified
        # separately by its sealed replay audit and checked live for frozen.
        mass.verify_top1(reused[label, policy][index, 0], expected, counts, logged, label, step, 1)
    for policy in ('ordinary', 'observed'):
        prefix = f'models/{tag}/{label}/{policy}'
        path = member(prior, f'{prefix}/final.pt')
        assert u.sha(path) == prior['manifest']['files'][f'{prefix}/final.pt'] == audit[policy]['checkpoint_sha256']
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert (saved['config'], saved['arm'], saved['references'], saved['policy']) == (cfg, arm, source['refs'], policy)
        assert saved['options'] == prior['manifest']['settings']['options']
        assert saved['source'] == source['provenance'] and saved['mix_sha256'] == mix_sha
        progress = saved['progress']
        nat_review.check_checkpoint(saved, cfg, arm, source['refs'], END, totals[END])
        assert progress['group_steps'] == dict.fromkeys(arm['lr'], END)
        if policy == 'ordinary':
            trainer.assert_checkpoint_equal(saved, final)
        rows = nr.csv_rows(member(prior, f'{prefix}/trace.csv'))
        check_prior_trace(rows, trace, arm['lr'], ordinary=policy == 'ordinary')
        report.close(progress['optimizer_seconds'], start['progress']['optimizer_seconds']
                     + sum(float(row['step_seconds']) for row in rows))
        times.extend(dict(model=tag, arm=label, policy=policy, step=int(row['step']),
                          origin='u4_cuda_event', seconds=float(row['step_seconds'])) for row in rows)
    return start, mix_sha, trace, archived[cfg['eval_steps'].index(MIX)], times


def scaled_groups(optimizer, rates):
    for group in optimizer.param_groups:
        group['lr'] = rates[group['name']]


def exact_rng(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            exact_rng(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        for a, b in zip(actual, expected, strict=True):
            exact_rng(a, b)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        nat_review.exact(actual, expected)


def save_verified(u, engine, telemetry, folder, build, model, optimizer, rates, metadata):
    folder.mkdir(parents=True)
    path = folder / 'final.pt'
    payload = engine.snapshot(dict(**trainer.checkpoint_state(model, optimizer), **metadata,
                                   rng=telemetry.store_rng('cuda')))
    torch.save(payload, path)
    digest = u.sha(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    trainer.assert_checkpoint_equal(saved, payload)
    for key in metadata:
        nat_review.exact(saved[key], payload[key])
    exact_rng(saved['rng'], payload['rng'])
    restored, opt = build()
    scaled_groups(opt, rates)
    trainer.restore_checkpoint(restored, opt, saved)
    trainer.group_clocks(opt, metadata['progress']['group_steps'])
    trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(restored, opt)), payload)
    telemetry.load_rng(saved['rng'])
    exact_rng(telemetry.store_rng('cuda'), payload['rng'])
    assert engine.fingerprint(restored) == engine.fingerprint(model) and u.sha(path) == digest
    return restored.eval(), digest


def replay(model, optimizer, forward, stream, start, trace, cut, device):
    rows = []
    clocks = start['group_steps'].copy()
    elapsed = start['optimizer_seconds']
    with torch.autocast(device_type=device.type, enabled=False):
        for step, inputs, targets, keep, exposure in stream:
            assert step == MIX + 1 + len(rows)
            ordinary = trace[step - 1]
            assert all(exposure[key] == int(ordinary[key]) for key in nr.EXPOSURES)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            wall = perf_counter()
            begin.record()
            update = trainer.train_step(model, optimizer, forward, nt.ids(inputs, device), nt.ids(targets, device),
                                        torch.as_tensor(keep, device=device), cut)
            end.record()
            end.synchronize()
            seconds = begin.elapsed_time(end) / 1000
            wall = perf_counter() - wall
            ce, norm = float(update['loss']), float(update['norm'])
            assert all(math.isfinite(x) and x >= 0 for x in (ce, norm, seconds, wall))
            assert int(update['admitted']) == exposure['answers'] and not update['skip_gain']
            if step == MIX + 1:
                assert ce == float(ordinary['ce']) and norm == float(ordinary['grad_norm'])
            for group in clocks:
                clocks[group] += 1
            trainer.group_clocks(optimizer, clocks)
            elapsed += seconds
            rows.append(dict(step=step, review_step=step - MIX, **exposure, ce=ce, grad_norm=norm,
                             step_seconds=seconds, step_wall_seconds=wall,
                             **{f'{group}_adam_step': clock for group, clock in clocks.items()}))
    assert len(rows) == END - MIX
    return rows, elapsed, clocks


def run_arm(u, engine, telemetry, dest, source, arm, base, features, stream, held, groups,
            totals, archived, frozen_panel, device, options, origin):
    start, mix_sha, trace, frozen_nll, times = archived
    cfg, masks = source['cfg'], source['masks']
    basis, statistics, encoders = features
    tag, label = source['tag'], arm['label']

    def build():
        return trainer.build_arm(base, arm, statistics, cfg['seed'])

    def context(model, x):
        return trainer.make_features(model, x, arm['view'], basis, statistics, encoders)

    def score(model):
        fingerprint = engine.fingerprint(model)
        with torch.autocast(device_type=device.type, enabled=False):
            result = mass.score_panel(lambda x: model.top1(*context(model, x)), held, masks, groups, device)
        assert engine.fingerprint(model) == fingerprint
        return result

    def fork():
        model, optimizer = build()
        trainer.restore_checkpoint(model, optimizer, start)
        trainer.group_clocks(optimizer, start['progress']['group_steps'])
        return model, optimizer

    model, optimizer = fork()
    current_frozen, current_nll = score(model.eval())
    np.testing.assert_array_equal(current_frozen, frozen_panel)
    np.testing.assert_array_equal(current_nll, frozen_nll)
    del model, optimizer, current_frozen, current_nll
    verification = dict(mix_sha256=mix_sha, frozen_panel_exact=True, frozen_archived_fp32_nll_exact=True,
                        branches={})
    results = {}
    reference = dict(base.named_parameters())
    for rate in PARTIAL:
        policy = rate_policy(rate)
        model, optimizer = fork()
        rates = {group['name']: group['lr'] * rate for group in optimizer.param_groups}
        assert rates == {name: lr * rate for name, lr in arm['lr'].items()}
        scaled_groups(optimizer, rates)
        telemetry.load_rng(start['rng'])
        model.train()
        rows, seconds, clocks = replay(model, optimizer, lambda x: model.predict(*context(model, x)),
                                       stream, start['progress'], trace, arm['cut'], device)
        assert all(torch.equal(p, reference[name]) for name, p in model.model.named_parameters()
                   if not p.requires_grad)
        progress = dict(step=END, optimizer_seconds=seconds, group_steps=clocks,
                        **dict(zip(nr.EXPOSURES, map(int, totals[END]), strict=True)))
        metadata = dict(config=cfg, arm=arm, references=source['refs'], progress=progress, policy=policy,
                        options=options, source=source['provenance'], prior=origin, mix_sha256=mix_sha,
                        rate=rate, lr=rates)
        folder = dest / policy
        restored, digest = save_verified(u, engine, telemetry, folder, build, model, optimizer, rates, metadata)
        del model, optimizer
        nr.write_csv(folder / 'trace.csv', rows)
        results[label, policy], _ = score(restored)
        verification['branches'][policy] = dict(checkpoint_sha256=digest, fingerprint=engine.fingerprint(restored), lr=rates)
        times.extend(dict(model=tag, arm=label, policy=policy, step=row['step'],
                          origin='u5_cuda_event', seconds=row['step_seconds']) for row in rows)
        del restored
    return results, verification, times


def write_results(out, runs, panels, arms, times, draws):
    counts, masks = runs[0]['counts'], runs[0]['masks']
    splits = dict(all=slice(None), calibration=slice(0, CALIBRATION), test=slice(CALIBRATION, None))
    model_rows, pooled_rows, paired, matches = [], [], [], []
    for split, part in splits.items():
        for i, source in enumerate(runs):
            local = {key: sums[i, :, part] for key, sums in panels.items()}
            model_rows.extend(mass.summary_rows(dict(model=source['tag'], lm=source['cfg']['lm'], n_models=1,
                                                     split=split), local, counts[part], STEPS))
        pooled = {key: sums[:, :, part].mean(axis=0) for key, sums in panels.items()}
        pooled_rows.extend(mass.summary_rows(dict(model='pooled', lm='pooled', n_models=len(runs), split=split),
                                             pooled, counts[part], STEPS))
    for arm in arms:
        current = {policy: sums for (label, policy), sums in panels.items() if label == arm}
        match = fit_match(current, counts, CALIBRATION)
        matches.append(dict(arm=arm, **match))
        paired.extend(dict(arm=arm, **row) for row in contrast_rows(current, counts, match, CALIBRATION, draws))
    stat_fields = dict.fromkeys(sorted({key for row in paired for key in row['test_statistics']}))
    for row in paired:
        row.update(stat_fields | row.pop('test_statistics'))
    for filename, rows in (('model_summary.csv', model_rows), ('summary.csv', pooled_rows),
                           ('paired.csv', paired), ('matches.csv', matches), ('step_times.csv', times)):
        nr.write_csv(out / filename, rows)
    groups = {}
    for row in times:
        key = row['arm'], row['policy'], row['step'], row['origin']
        groups.setdefault(key, []).append(row['seconds'])
    assert all(len(values) == len(runs) for values in groups.values())
    nr.write_csv(out / 'step_times_summary.csv', [dict(arm=arm, policy=policy, step=step, origin=origin,
                  n_models=len(values), mean_seconds=float(np.mean(values)), total_seconds=sum(values))
                 for (arm, policy, step, origin), values in groups.items()])
    order = [('calibration' if i < CALIBRATION else 'test') for i in range(len(counts))]
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack(list(panels.values()), axis=1), counts=counts,
                        model=[source['tag'] for source in runs], lm=[source['cfg']['lm'] for source in runs],
                        arm=[arm for arm, _ in panels], policy=[policy for _, policy in panels],
                        step=[STEPS[policy] for _, policy in panels], metrics=mass.METRICS, buckets=nr.BUCKETS,
                        line=masks['line'], index=masks['index'], split=order)


def run(args):
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import universal as u

    assert all(name.isidentifier() for name in (args.name, args.prior, *args.runs, *args.arms))
    assert len({args.name, args.prior, 'pooled', *args.runs}) == 7
    assert len(args.arms) == len(set(args.arms)) > 0 and args.draws > 0
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*nt.ASSETS, *(f'analysis/{tag}' for tag in (*args.runs, args.prior)))
    flags = [field for asset in assets for field in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    sources = branch.copy_sources(u, out, telemetry)
    for module_path in (__file__, nat_review.__file__):
        path = Path(module_path).resolve()
        sources[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in args.runs]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg = reference['cfg']
    assert (cfg['mix'], cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END - MIX, mass.BATCH, DOCUMENTS)
    arms = {arm['label']: arm for arm in cfg['arms']}
    selected = [arms[label] for label in args.arms]
    assert all(arm['mode'] in v06.SINGLE for arm in selected)
    prior, origin, reused = open_prior(u, args.prior, runs, args.arms, upstream)
    live_hashes = {Path(name).name: digest for name, digest in sources.items()}
    for name, digest in prior['manifest']['sources'].items():
        assert live_hashes[Path(name).name] == digest, name
    masks = reference['masks']
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    dclm = u.ROOT / 'inputs/dclm'
    train, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False) for name in ('train.npy', 'groups.npy'))
    lo, hi = reference['stream']['train']['span']
    stream = list(nt.data.updates(train[lo:hi], groups, cfg))[MIX:]
    assert [step for step, *_ in stream] == list(range(MIX + 1, END + 1))
    np.testing.assert_array_equal(nat_review.steps_and_counts(stream), np.diff(totals, axis=0)[MIX:])
    lo, hi = reference['stream']['test']['span']
    held = train[lo:hi]
    assert u.digest(held, masks['index']) == reference['stream']['test']['sha256']
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    views = {arm['view'] for arm in selected}
    pieces = {piece for view in views for piece in view.split('+')}
    by_model, verification, times = [], {}, []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for i, source in enumerate(runs):
            tag, source_cfg = source['tag'], source['cfg']
            dest = out / 'models' / tag
            dest.mkdir(parents=True)
            root, sae_dir, spec, inputs = sae_collect.assets(u, source_cfg, dest)
            assert root == dclm and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec).eval().requires_grad_(False)
            assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
            basis, statistics = mass.load_calibration(member(source, 'features.npz'), views, device)
            encoders = nt.load_encoders(sae_dir, spec, source_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            panel, verification[tag] = {}, {}
            for arm in selected:
                label = arm['label']
                archived = prior_arm(u, source, prior, arm, totals, i, reused)
                measured, audit, timing = run_arm(u, engine, telemetry, dest / label, source, arm, base,
                                                  (basis, statistics, encoders), stream, held, groups, totals,
                                                  archived, reused[label, 'frozen'][i], device, vars(args), origin)
                panel.update(measured)
                verification[tag][label] = audit
                times.extend(timing)
                assert engine.fingerprint(base) == source['fingerprint']
                message = json.dumps(dict(model=tag, arm=label, event='review_rates_verified'))
                progress.write(message + '\n')
                print(message, flush=True)
            by_model.append(panel)
            del base, encoders
    panels = dict(reused)
    panels.update({key: np.stack([panel[key] for panel in by_model]) for key in by_model[0]})
    write_results(out, runs, panels, args.arms, times, args.draws)
    u.save(out / 'verification.json', verification)
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], stream=reference['stream'],
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), dtype='float32', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], rates=RATES, steps=STEPS,
                    calibration_rows=[0, CALIBRATION], test_rows=[CALIBRATION, DOCUMENTS],
                    row_ranges='Zero-based half-open offsets in the sealed held document order.',
                    bootstrap_seed=nr.SEED, bootstrap_draws=args.draws, bootstrap_batch=nr.DRAW_BATCH,
                    bootstrap='Paired test-document percentile intervals with four fixed equally weighted models and fixed calibration weights.',
                    matching='First adjacent rate bracket for calibration common token NLL. Convex interpolation of endpoint scores describes a stochastic policy. No extrapolation or weight interpolation.',
                    scoring='Deployed FP32 logits on the full sealed holdout with the U4 FP64 metric decomposition.',
                    benchmark='CUDA event times are reported by origin. Frozen is a zero-update control.',
                    sums_axes=['model', 'arm_policy', 'metric', 'document', 'bucket'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        path = Path(source['provenance']['path'])
        assert u.sha(path) == source['provenance']['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == source['provenance']['sha256']
    prior_path = Path(origin['path'])
    assert u.sha(prior_path) == origin['sha256']
    u.check_files(prior['root'], prior['manifest']['files'])
    assert u.sha(prior_path) == origin['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in sources.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_review_match', prior=origin, runs={s['tag']: s['provenance'] for s in runs},
                     upstream=upstream, sources=sources, access_sha256=receipt_sha,
                     settings=settings, verification=verification))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--runs', nargs=4, required=True)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--prior', required=True)
    parser.add_argument('--draws', type=int, default=4096)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
