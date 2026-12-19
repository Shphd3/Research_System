"""Resume a sealed E1 mix checkpoint for matched within-common review."""
import argparse
from copy import deepcopy
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import e1_report as report
import e1_retention as retention


trainer, nr, data, sae = report.trainer, report.nr, report.data, report.sae
STAGES = ('mix', 'old_final', 'new_final')
CONTRASTS = (('new_final_minus_old_final', 2, 1), ('old_final_minus_mix', 1, 0),
             ('new_final_minus_mix', 2, 0))


def validate_recipe(cfg, source):
    assert 'review_credit' not in source, 'source review must use native CE'
    expected = dict(source, review_credit='within_common')
    assert json.dumps(cfg, sort_keys=True) == json.dumps(expected, sort_keys=True), (
        'recipe must add only review_credit=within_common')
    trainer.validate_config(cfg)


def read_mix(u, arm, expected):
    path = arm['root'] / 'mix.pt'
    digest = arm['finish']['checkpoints']['mix.pt']
    assert u.sha(path) == digest, path
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert u.sha(path) == digest, path
    assert saved['config'] == arm['cfg'] and saved['references'] == arm['refs']
    assert saved['step'] == saved['data_cursor'] == expected['step'] == arm['cfg']['mix']
    assert saved['tokens'] == expected['answers']
    actual = saved['progress']
    assert actual.keys() == expected.keys()
    for key in expected:
        if key in report.TIMES:
            report.close(actual[key], expected[key])
        else:
            assert actual[key] == expected[key], key
    return saved


def restore_optimizer(engine, optimizer, saved):
    expected_groups = engine.snapshot(optimizer.state_dict()['param_groups'])
    trainer.verify_tree(saved['param_groups'], expected_groups)
    optimizer.load_state_dict(saved)
    for group in optimizer.param_groups:
        if torch.is_tensor(group['lr']):
            group['lr'] = group['lr'].to(group['params'][0].device)
        for param in group['params']:
            if param in optimizer.state:
                state = optimizer.state[param]
                for key in ('exp_avg', 'exp_avg_sq'):
                    moment = state[key]
                    assert moment.shape == param.shape and moment.dtype == param.dtype
                    assert torch.isfinite(moment).all(), key
    trainer.verify_tree(engine.snapshot(optimizer.state_dict()), saved)


def advance_progress(prior, step, exposure, measured, gates, banks, gpu, wall):
    assert step == prior['step'] + 1
    assert measured['probe_layer'] is None and all(measured[key] == 0 for key in trainer.PROBE_COUNTS)
    progress = dict(prior, step=step, base_steps=trainer.PARENT_STEPS + step,
                    adapter_steps=list(gates), update_cuda_seconds=prior['update_cuda_seconds'] + gpu,
                    update_wall_seconds=prior['update_wall_seconds'] + wall)
    for key in nr.EXPOSURES:
        progress[key] += exposure[key]
    if banks is not None:
        progress['bank_steps'] = list(banks)
    return progress


def endpoint(model, held, batch, masks, groups):
    """Reuse retention arithmetic and keep one batch of logits for reload verification."""
    common, *classes = groups
    blocks = []
    max_error = 0.
    start_time = perf_counter()
    with trainer.evaluating(model):
        for start in range(0, len(held), batch):
            words = held[start:start + batch]
            logits = trainer.predict(model, words[:, :-1])
            if start == 0:
                first = logits.detach().cpu()
            values = retention.decompose(logits, words[:, 1:], common, classes).cpu().numpy()
            max_error = max(max_error, retention.check_components(values))
            current = {name: mask[start:start + batch] for name, mask in masks.items()}
            blocks.append(nr.document_sums(values, current))
            del logits, values
    return np.concatenate(blocks, axis=1), first, dict(
        decomposition_max_abs=max_error, wall_seconds=perf_counter() - start_time)


def loss_rows(stage, step, sums, counts):
    for column, bucket in enumerate(nr.BUCKETS):
        n = int(counts[:, column].sum())
        values = dict(zip(retention.METRICS, sums[:, :, column].sum(1).tolist(), strict=True))
        yield dict(stage=stage, step=step, bucket=bucket, n=n,
                   **{key + '_sum': value for key, value in values.items()},
                   **{key: value / n if n else None for key, value in values.items()})


def paired_rows(sums, counts):
    for contrast, after, before in CONTRASTS:
        paired = (sums[after] - sums[before]).sum(axis=1)
        for metric, values in zip(retention.METRICS, paired, strict=True):
            for bucket, total, n in zip(nr.BUCKETS, values.tolist(), counts.sum(0).tolist(), strict=True):
                yield dict(contrast=contrast, metric=metric, bucket=bucket, n=n, delta_sum=total,
                           delta=total / n if n else None)


def run(tag, source, config_path):
    import engine
    import telemetry
    import universal as u

    assert tag.isidentifier() and source.isidentifier() and tag != source
    cfg = u.read(config_path)
    trainer.validate_config(cfg)
    mix, end = cfg['mix'], cfg['mix'] + cfg['review']
    marks = [step for step in cfg['eval_steps'] if step >= mix]
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (f'analysis/{source}', trainer.N8E, sae.ORIGINAL_CORPUS, sae.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    access = u.sha(receipt)
    arm = report.open_arm(u, source)
    validate_recipe(cfg, arm['cfg'])
    source_manifest = arm['root'] / 'manifest.json'
    manifest = u.read(source_manifest)
    binding = dict(path=str(source_manifest), sha256=arm['manifest_sha256'],
                   checkpoints=arm['finish']['checkpoints'], document_sums_sha256=manifest['files']['document_sums.npz'],
                   mix_step=mix)
    checked = {}
    arch = report.verify_inputs(u, arm, checked)
    stream, train, vocabulary, line, index, counts = report.shared_data(u, arm)
    cumulative, _, _ = report.trace_audit(arm, arch, train, vocabulary)
    report.audit_journal(arm, cumulative)
    archive, levels = report.read_curve(arm, cumulative, line, index, counts)
    levels = {(row['step'], row['bucket']): row for row in levels}
    probe_by_layer = [dict.fromkeys(trainer.PROBE_COUNTS, 0) for _ in range(arch['depth'])]
    assert arm['budget']['probe_by_layer'] == probe_by_layer
    saved = read_mix(u, arm, dict(cumulative[mix], probe_by_layer=probe_by_layer))
    origin = deepcopy(saved['progress'])
    refs = dict(arm['refs'], source=binding)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e5_branch.py'), Path(report.__file__).resolve(),
                 Path(retention.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    u.save(out / 'config.json', cfg)
    u.save(out / 'references.json', refs)
    u.save(out / 'resume.json', dict(source=binding, progress=origin))

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    environment = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                       parameters='float32', autocast='bfloat16', tf32=False, deterministic=True,
                       cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    source_environment = u.read(arm['root'] / 'environment.json')
    assert environment == {key: source_environment[key] for key in environment}, 'source execution mode differs'
    u.save(out / 'environment.json', environment)
    start, stop = stream['test']['span']
    words = np.load(u.ROOT / sae.EXTRA_CORPUS / 'train.npy', mmap_mode='r', allow_pickle=False)[start:stop]
    assert u.digest(words, index) == stream['test']['sha256']
    masks = data.test_masks(words, vocabulary, batch=cfg['batch'])
    held = trainer.ids(words, device)
    first_x = held[:cfg['batch'], :-1]
    groups = trainer.credit_groups(vocabulary, device, cfg)
    initial = {}
    base, optimizer, parent = trainer.load_base(u, engine, cfg, initial,
                                              refs['inputs'][sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert parent == refs['base_fingerprint'] and initial[trainer.N8E] == refs['inputs'][trainer.N8E]
    assert trainer.layer_fingerprints(base, engine) == arm['finish']['base_blocks_before']
    rates = trainer.set_projection_rates(base, optimizer, cfg)
    assert rates == report.audit_projection_settings(cfg, u.read(arm['root'] / 'settings.json'))
    model = trainer.build_model(base, cfg).train()
    adapters = trainer.adapter_optimizer(model, cfg['adapter_lr'])
    budget = trainer.parameter_budget(model)
    assert budget == {key: arm['budget'][key] for key in budget}

    def verify_source(stage, step, block, diagnostics):
        return dict(step=step, **diagnostics, **retention.verify_nll(
            block[0], archive[arm['cfg']['eval_steps'].index(step)], counts, levels, step),
            model_fingerprint=engine.fingerprint(model))

    retention.load_checkpoint(arm, model, 'final', end, cumulative[end])
    assert trainer.layer_fingerprints(base, engine) == arm['finish']['base_blocks_after']
    old_final, _, diagnostics = endpoint(model, held, cfg['batch'], masks, groups)
    checks = {'old_final': verify_source('old_final', end, old_final, diagnostics)}

    model.load_state_dict(saved['model'], strict=True)
    trainer.verify_tree(engine.snapshot(model.state_dict()), saved['model'])
    mixed, first, diagnostics = endpoint(model, held, cfg['batch'], masks, groups)
    checks['mix'] = verify_source('mix', mix, mixed, diagnostics)
    before_base = engine.fingerprint(model.base)
    before_adapters = engine.fingerprint(model.adapters) if adapters is not None else None
    restore_optimizer(engine, optimizer, saved['optimizer'])
    if adapters is None:
        assert saved['adapter_optimizer'] is None
    else:
        restore_optimizer(engine, adapters, saved['adapter_optimizer'])
    gates = list(origin['adapter_steps'])
    banks = list(origin['bank_steps']) if 'path_grad' in cfg else None
    trainer.check_clocks(model, optimizer, adapters, mix, gates, banks)
    with trainer.evaluating(model):
        torch.testing.assert_close(trainer.predict(model, first_x).cpu(), first, atol=0., rtol=0.)
    del first
    checks['mix']['resume_logits_exact'] = True
    checks['mix']['optimizer_state_exact'] = True

    progress = origin
    trace, curves, curve_sums, curve_steps = [], [], [], []
    source_rows = nr.csv_rows(arm['root'] / 'trace.csv')
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with (out / 'progress.jsonl').open('x', buffering=1) as journal, trainer.event_writer(out) as events:
        def emit(event, **fields):
            journal.write(json.dumps(dict(event=event, **fields), allow_nan=False) + '\n')
            events.tb.flush()

        def assess(step, sums):
            curve_steps.append(step)
            curve_sums.append(sums)
            for bucket, n, total in zip(nr.BUCKETS, counts.sum(0).tolist(), sums.sum(0).tolist(), strict=True):
                nll = total / n if n else None
                curves.append(dict(step=step, bucket=bucket, n=n, nll_sum=total, nll=nll,
                                   answers=progress['answers'], wall_seconds=perf_counter() - started,
                                   **{key: progress[key] for key in report.TIMES}))
                if n:
                    events.tb.add_scalar(f'validation/{bucket}/nll', nll, progress['answers'])
            emit('eval', **progress)

        events.prev = origin['answers']
        assess(mix, mixed[0])
        # Restore RNG after the source evaluations and immediately before review.
        telemetry.load_rng(saved['rng'])
        del saved
        for step, x, y, keep, exposure in islice(data.updates(train, vocabulary, cfg), mix, end):
            old = source_rows[step - 1]
            assert int(old['step']) == step and old['phase'] == 'review'
            assert exposure == {key: int(old[key]) for key in nr.EXPOSURES}
            begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            tick = perf_counter()
            begin.record()
            measured = trainer.update(model, optimizer, adapters, trainer.ids(x, device), trainer.ids(y, device),
                                      torch.as_tensor(keep, device=device), step, cfg, gates, banks, groups=groups)
            finish.record()
            finish.synchronize()
            gpu, wall = begin.elapsed_time(finish) / 1000., perf_counter() - tick
            credit = report.audit_credit(measured, exposure, cfg, 'review')
            report.close(measured['objective'], measured['ce'] + trainer.BALANCE * measured['aux'] +
                         credit['credit_weighted'], atol=5e-6, rtol=1e-6)
            progress = advance_progress(progress, step, exposure, measured, gates, banks, gpu, wall)
            assert all(progress[key] == cumulative[step][key] for key in (*report.COUNTERS, 'base_steps'))
            row = dict(step=step, phase='review', **exposure, **measured, **rates,
                       **{f'{key}_total': progress[key] for key in report.COUNTERS}, base_steps=progress['base_steps'],
                       **{f'adapter_l{i}_steps': value for i, value in enumerate(gates)},
                       step_cuda_seconds=gpu, step_wall_seconds=wall,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            trace.append(row)
            trainer.log_update(events, row, cfg['lr'])
            if step == mix + 1:
                emit('first_update', **row)
            if step == end:
                new_final, first, checks['new_final'] = endpoint(model, held, cfg['batch'], masks, groups)
                assess(step, new_final[0])
            elif step in marks:
                _, sums, _ = trainer.evaluate(model, held, cfg['batch'], masks)
                assess(step, sums)
    assert curve_steps == marks and [row['step'] for row in trace] == list(range(mix + 1, end + 1))
    after_base = engine.fingerprint(model.base)
    after_adapters = engine.fingerprint(model.adapters) if adapters is not None else None
    assert before_base != after_base, 'review did not change base parameters'
    wrote_adapters = gates != origin['adapter_steps'] or (banks is not None and banks != origin['bank_steps'])
    assert (before_adapters != after_adapters) == wrote_adapters, 'adapter weights and write clocks disagree'
    path = out / 'final.pt'
    trainer.checkpoint(path, model, optimizer, adapters, progress, cfg, refs, first_x, first, engine, telemetry)
    checks['new_final'].update(step=end, model_fingerprint=engine.fingerprint(model), checkpoint_reload_exact=True)
    events = dict(last_step=end, last_token=progress['answers'])
    report.audit_events(dict(cfg=cfg, root=out, finish=dict(events=events)),
                        [dict(row, tokens=row['answers_total']) for row in trace])

    sums = np.stack((mixed, old_final, new_final))
    nr.write_csv(out / 'trace.csv', trace)
    nr.write_csv(out / 'curves.csv', curves)
    nr.write_csv(out / 'levels.csv', [row for i, (stage, step) in enumerate(zip(STAGES, (mix, end, end), strict=True))
                                     for row in loss_rows(stage, step, sums[i], counts)])
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, counts)))
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, line=line, index=index,
                        stages=STAGES, steps=(mix, end, end), metrics=retention.METRICS, buckets=nr.BUCKETS,
                        curve_steps=curve_steps, curve_nll_sums=np.stack(curve_sums))
    branch_totals = {key: progress[key] - origin[key] for key in report.COUNTERS}
    branch_times = {key: sum(row[f'step_{kind}_seconds'] for row in trace)
                    for key, kind in zip(report.TIMES, ('cuda', 'wall'), strict=True)}
    u.save(out / 'budget.json', dict(**budget, review_updates=len(trace), review_counts=branch_totals, **branch_times))
    u.save(out / 'verification.json', checks)
    u.save(out / 'finish.json', dict(progress=progress, checkpoints={'final.pt': u.sha(path)}, events=events,
                                    checkpoint_reload_exact=True, base_before=before_base, base_after=after_base,
                                    adapters_before=before_adapters, adapters_after=after_adapters,
                                    wall_seconds=perf_counter() - started))
    settings = dict(command=[sys.executable, *sys.argv], config=cfg, stream=stream, evaluation_steps=marks,
                    objective='Common-only targets and within-common CE in review. Held uses native full-vocabulary logits.',
                    timing='Trace times are branch updates. Progress clocks include the inherited mix. Budget times cover review only.',
                    sums_axes=['stage', 'metric', 'document', 'bucket'],
                    curve_axes=['step', 'document', 'bucket'], contrasts=[name for name, _, _ in CONTRASTS])
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, checked, {})
    assert u.sha(source_manifest) == binding['sha256']
    u.check_files(arm['root'], manifest['files'])
    assert u.sha(source_manifest) == binding['sha256'] and u.sha(receipt) == access
    for name, digest in code.items():
        original = Path(name)
        assert u.sha(original) == u.sha(out / 'src' / original.name) == digest
    u.seal(out, dict(kind='v5_e5_review_branch', source=binding, upstream=checked, code=code,
                     access_sha256=access, settings=settings, references=refs))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('source')
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    return run(args.out, args.source, args.config)


if __name__ == '__main__':
    main()
