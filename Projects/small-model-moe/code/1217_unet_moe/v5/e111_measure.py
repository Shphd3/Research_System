"""Measure one-sided retention interventions on the sealed E110 review."""
import argparse
from itertools import groupby
from math import isclose, sqrt
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e111_keep as keep


review, start, u = keep.review, keep.start, keep.u
swap, restore, e99, engine = review.swap, start.restore, start.e99, start.engine
WORLDS = review.review.WORLDS
REFERENCES = ('skip', 'neutral')
BATCH, SEED = 32, 111
PLANS = {'pilot': (1, (8,)), 'core': (32, (1024, 2048)),
         'layers': (32, (2048,)), 'stress': (32, (2048,))}
CORE_GROUPS = ('body', 'lm_head', 'VO', 'FFN', 'QK', 'L5.QK', 'V', 'tok_emb')
LAYER_GROUPS = tuple(f'L{layer}.{part}' for layer in range(1, 7)
                     for part in ('QK', 'VO', 'FFN', 'Router'))
DEV_GROUPS = ('FFN', 'VO', 'QK', 'body', 'lm_head')
FACT_OUTPUTS = ('candidate_logits', 'nll')
DEV_METADATA = review.DEV_FIELDS[1:]


def jobs_for(design, t):
    s, times = PLANS[design]
    assert t in times
    interventions = [('all', 'native')]
    if design != 'layers':
        interventions.extend(('all', mode) for mode in ('remove', 'sham', 'protect', 'random'))
    if design == 'pilot':
        interventions.append(('FFN', 'protect'))
    else:
        groups = {'core': CORE_GROUPS, 'layers': LAYER_GROUPS, 'stress': ('FFN', 'QK')}[design]
        interventions.extend((group, mode) for group in groups for mode in ('protect', 'random'))
    jobs = []
    for reference in REFERENCES:
        jobs.extend(dict(reference=reference, s=s, t=t, group=group, mode=mode, seed=SEED)
                    for group, mode in interventions)
        if design in ('pilot', 'core'):
            modes = ('protect',) if design == 'pilot' else ('protect', 'random')
            jobs.extend(dict(reference=reference, s=0, t=t, group='all', mode=mode, seed=SEED)
                        for mode in modes)
    return jobs


def needs_dev(design, job):
    if design == 'layers':
        return False
    group, mode = job['group'], job['mode']
    if job['s'] == 0:
        return group == 'all' and mode == 'protect'
    return group == 'all' or group in DEV_GROUPS and mode in ('protect', 'random')


def read_archive(context, arm, t, kind):
    binding = context['bindings']['review']
    raw = review.review.train.read_npz(Path(binding['path']) / arm / f'{kind}_{t}.npz')
    assert (raw['local'], raw['step'], raw['tokens']) == (t, *start.coordinate(context['at'], t))
    if kind == 'facts':
        np.testing.assert_array_equal(raw['candidate_order'], WORLDS)
        for key in review.review.FACT_KEYS:
            np.testing.assert_array_equal(raw[key], context['arrays'][key])
        return {key: raw[key] for key in review.FACT_FIELDS}
    return {key: raw[key] for key in review.DEV_FIELDS}


class DevTrace:
    """Keep one copy of the DEV metadata shared by all jobs and worlds."""

    def __init__(self, indices):
        self.indices = indices
        self.positions = {job: row for row, job in enumerate(indices)}
        self.metadata = None

    def add(self, job, world, raw):
        values = raw['values']
        metadata = {key: np.asarray(raw[key]) for key in DEV_METADATA}
        if self.metadata is None:
            self.metadata = metadata
            self.values = np.empty((len(self.indices), len(WORLDS), *values.shape), dtype=values.dtype)
        else:
            for key, value in metadata.items():
                expected = self.metadata[key]
                assert value.dtype == expected.dtype, key
                np.testing.assert_array_equal(value, expected)
        target = self.values[self.positions[job], world]
        assert (target.shape, target.dtype) == (values.shape, values.dtype)
        target[:] = values

    def verify_equal(self, left, right, world):
        if left in self.positions:
            a, b = (self.values[self.positions[job], world] for job in (left, right))
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


def check_controls(jobs, facts, audits, dev, world):
    indices = {(job['reference'], job['s'], job['group'], job['mode']): i for i, job in enumerate(jobs)}
    native = {job['reference']: i for i, job in enumerate(jobs) if job['mode'] == 'native'}

    def compare(left, right):
        report = restore.compare_eval(facts[left], facts[right])
        assert report['exact'], (jobs[left], jobs[right], report)
        dev.verify_equal(left, right, world)
        return report

    controls = dict(native_across_references=compare(*(native[reference] for reference in REFERENCES)),
                    sham={}, random={})
    for i, job in enumerate(jobs):
        reference, s, group, mode = (job[key] for key in ('reference', 's', 'group', 'mode'))
        if mode == 'sham':
            controls['sham'][i] = compare(i, native[reference])
        if mode == 'random':
            protected = indices[(reference, s, group, 'protect')]
            target = sqrt(audits[protected]['actual_squared_norm'])
            ideal = sqrt(audits[i]['ideal_squared_norm'])
            actual = sqrt(audits[i]['actual_squared_norm'])
            rounding = sqrt(audits[i]['rounding_squared_norm'])
            assert isclose(ideal, target, rel_tol=1e-12), (job, ideal, target)
            # The reverse triangle inequality bounds the effect of the final FP32 cast.
            error = abs(actual - ideal)
            assert error <= rounding + 1e-12 * max(actual, ideal), (job, error, rounding)
            controls['random'][i] = dict(protect_job=protected, protect_norm=target, ideal_norm=ideal,
                                         actual_norm=actual, actual_minus_protect=actual - target,
                                         rounding_norm=rounding)
    return controls


def compare_archive(context, arm, t, fact, dev, index, world):
    report = dict(facts=restore.compare_eval(fact, read_archive(context, arm, t, 'facts')))
    if index in dev.positions:
        archived = read_archive(context, arm, t, 'dev')
        for key in DEV_METADATA:
            assert dev.metadata[key].dtype == archived[key].dtype, key
            np.testing.assert_array_equal(dev.metadata[key], archived[key])
        report['dev'] = restore.compare_eval(
            {'values': dev.values[dev.positions[index], world]}, {'values': archived['values']})
    return report


def measure_world(context, model, definitions, jobs, dev, world, tail):
    arm = WORLDS[world]
    t = jobs[0]['t']
    endpoints, receipts = {}, {}

    def state(source, k):
        key = source, k
        if key not in endpoints:
            endpoints[key], receipts[key] = keep.load_weights(context, source, k)
        return endpoints[key]

    model.load_state_dict(state(arm, t), strict=True)
    facts, audits, times = [], [], []
    metrics = {reference: {} for reference in REFERENCES}
    for (reference, s), entries in groupby(enumerate(jobs), key=lambda item: (item[1]['reference'], item[1]['s'])):
        pair = keep.SingleKeep(model, state(arm, s), state(reference, s), state(arm, t),
                               state(reference, t), definitions)
        metrics[reference][s] = pair.metrics()
        for i, job in entries:
            tick = perf_counter()
            options = {key: job[key] for key in ('group', 'mode', 'seed')}
            with pair.intervene(**options) as work:
                audit = pair.audit(**options)
                assert audit['exact']
                with swap.full_precision():
                    facts.append(swap.measure(work, context['arrays'], batch=BATCH, last=True, bf16=False))
                if i in dev.positions:
                    raw, _ = e99.evaluate(work, context['held'], context['groups'], tail, context['spec'],
                                          batch=BATCH, bf16=context['cfg']['bf16'])
                    dev.add(i, world, raw)
            pair.verify_restored()
            audits.append(audit)
            times.append(perf_counter() - tick)
        del pair

    controls = check_controls(jobs, facts, audits, dev, world)
    archived = {}
    for i, job in enumerate(jobs):
        if job['mode'] == 'native' and arm not in archived:
            archived[arm] = compare_archive(context, arm, t, facts[i], dev, i, world)
        if job['mode'] == 'remove':
            reference = job['reference']
            archived[reference] = compare_archive(context, reference, t, facts[i], dev, i, world)
    return facts, dict(metrics=metrics, checkpoints=list(receipts.values()), audits=audits,
                       controls=controls, archived=archived, job_wall_seconds=times, restored_exact=True)


def measure_point(out, context, models, definitions, tail, design, t):
    jobs = jobs_for(design, t)
    dev = DevTrace([i for i, job in enumerate(jobs) if needs_dev(design, job)])
    sides, checks, metrics = [], {}, {}
    for world, (arm, model) in enumerate(zip(WORLDS, models, strict=True)):
        facts, record = measure_world(context, model, definitions, jobs, dev, world, tail)
        sides.append(facts)
        metrics[arm] = record.pop('metrics')
        checks[arm] = record

    clock = dict(local=t, **dict(zip(('step', 'tokens'), start.coordinate(context['at'], t), strict=True)))
    arrays = context['arrays']
    u.save(out / f'jobs_{t}.json', jobs)
    np.savez_compressed(out / f'facts_{t}.npz', **clock, world_names=WORLDS, candidate_order=WORLDS,
                        job_index=np.arange(len(jobs)), **{key: arrays[key] for key in review.review.FACT_KEYS},
                        **{key: np.stack([[side[key] for side in pair] for pair in zip(*sides, strict=True)])
                           for key in FACT_OUTPUTS})
    if dev.indices:
        np.savez_compressed(out / f'dev_{t}.npz', **clock, world_names=WORLDS, job_index=dev.indices,
                            values=dev.values, **dev.metadata)
    u.save(out / f'metrics_{t}.json', metrics)
    u.save(out / f'checks_{t}.json', checks)
    seconds = sum(sum(record['job_wall_seconds']) for record in checks.values())
    print(out.name, t, len(jobs), len(dev.indices), seconds, flush=True)
    return dict(**clock, jobs=len(jobs), dev_jobs=len(dev.indices), job_wall_seconds=seconds)


def snapshot_code(out):
    code = review.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e111_measure.py'), Path(keep.__file__).resolve(),
                 script.with_name('test_e111_keep.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, parent, design):
    assert tag.isidentifier() and parent.isidentifier()
    home = u.ROOT / 'analysis'
    out = home / tag
    assert not out.exists(), out
    context = keep.open_review(home / parent)
    assert context['pilot'] == (design == 'pilot'), 'E110 review and E111 design must agree on pilot status'
    s, times = PLANS[design]
    cfg, at = context['cfg'], context['at']
    pulse_settings = u.read(Path(context['bindings']['pulse']['path']) / 'settings.json')
    origin_torch = pulse_settings['environment']['torch']
    live_torch = str(torch.__version__)
    assert live_torch == origin_torch, (live_torch, origin_torch)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    with torch.random.fork_rng(devices=[]):
        models = tuple(engine.build(cfg['arch']).to(device).eval() for _ in WORLDS)
    atoms, unions = keep.delta._group_definitions(models[0])
    definitions = dict(atoms, **unions)
    tail = torch.as_tensor(context['groups'] >= 2, device=device)
    settings = dict(command=sys.orig_argv, parent=parent, design=design, origin_step=at,
                    coordinate=start.COORDINATE, review_mode=context['settings']['mode'],
                    stream_sha256=context['settings']['stream_sha256'], dev_sha256=context['settings']['dev_sha256'],
                    source_local=s, target_local_steps=times, worlds=WORLDS, candidate_order=WORLDS,
                    references=REFERENCES, primary_reference='skip', oracle_reference='neutral',
                    batch=BATCH, seed=SEED, intervention='Selected parameters receive R_t + (T_s - R_s) in protect.',
                    binding_precision='FP32, TF32 disabled, last-position logits',
                    dev_precision='Native E99 BF16 evaluation',
                    fact_axes=['job', 'world', 'template', 'pair', 'subject', 'carrier', 'candidate'],
                    dev_axes=dict(values=['dev_job', 'world', 'document', 'position', 'metric'],
                                  masks=['bucket', 'document', 'position'], gold_class=['document', 'position']),
                    job_index='Zero-based index into jobs_{t}.json for the same target point.',
                    timing='Per-world job wall time includes installation, audits, readouts and restoration.',
                    environment=dict(python=sys.version, platform=platform.platform(), torch=live_torch,
                                     pulse_torch=origin_torch, review_torch=context['settings']['environment']['torch'],
                                     numpy=np.__version__, cuda=torch.version.cuda,
                                     gpu=torch.cuda.get_device_name(device), cudnn=torch.backends.cudnn.version(),
                                     matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'settings.json', settings)
    u.save(out / 'config.json', cfg)
    u.save(out / 'groups.json', dict(atomic=atoms, unions=unions))
    results = [measure_point(out, context, models, definitions, tail, design, t) for t in times]
    for binding in context['bindings'].values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(points=results)
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e111_measure', settings=settings, sources=context['bindings'], code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--design', required=True, choices=PLANS)
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.design)


if __name__ == '__main__':
    main()
