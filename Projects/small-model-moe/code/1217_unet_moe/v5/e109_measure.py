"""Measure paired E109 parameter transplants on sealed E107 and E108 endpoints."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e106_swap as swap
import e107_restore as restore
import e108_train as review
import e109_delta as delta


u, e99, e70 = review.u, review.e99, review.e70
WORLDS = review.WORLDS
DESIGNS = ('full', 'short', 'pilot')
STEPS = (1, 32, 256, 1024, 2048)
BATCH, SEED = 32, 109
SHORT = ('all', 'lm_head', 'body', 'QK', 'FFN', 'L5.QK')
EXTRA_SEEDS = ('all', 'lm_head', 'QK', 'FFN')
FACT_FIELDS = ('candidate_logits', 'nll', 'log_z', 'margin', 'accuracy_x')
DEV_FIELDS = ('values', 'gold_class', 'masks')
DEV_NAMES = ('metric_names', 'class_names', 'mask_names')


def validate_steps(steps, design):
    steps = tuple(steps)
    assert steps and len(set(steps)) == len(steps) and set(steps) <= set(STEPS)
    assert design != 'pilot' or steps == (1,), 'Pilot requires --steps 1'
    return steps


def jobs_for(k, design):
    groups = {'pilot': ('all', 'L5.QK'), 'short': SHORT, 'full': SHORT + (
        'tok_emb', 'VO', 'Router', 'Q', 'K', 'V', 'O',
        *(f'L{i}.{part}' for part in ('QK', 'FFN', 'VO') for i in range(1, 7)))}[design]
    groups = tuple(dict.fromkeys(groups))
    jobs = [('early', 'all', 'native', SEED), ('late', 'all', 'native', SEED),
            ('late', 'empty', 'replace', SEED)]
    for group in groups:
        jobs.extend(('late', group, mode, SEED) for mode in ('replace', 'zero', 'random', 'center'))
        jobs.append(('early', group, 'replace', SEED))
        if group in EXTRA_SEEDS:
            jobs.extend(('late', group, 'random', seed) for seed in (110, 111))
    return [dict(k=k, base=base, group=group, mode=mode, seed=seed) for base, group, mode, seed in jobs]


def needs_dev(job):
    base, group, mode, seed = (job[key] for key in ('base', 'group', 'mode', 'seed'))
    return (mode == 'native' or base == 'late' and (
        mode == 'replace' and group in SHORT or mode == 'random' and group == 'all' and seed == SEED))


def weight_name(k):
    return 'final.pt' if k == STEPS[-1] else f'weights_{k}.pt'


def open_inputs(early_root, late_root, facts_root, steps, design):
    manifest_path = late_root / 'manifest.json'
    digest = u.sha(manifest_path)
    pilot = design == 'pilot'
    common_names = ('config.json', 'settings.json', 'finish.json')
    world_names = (*common_names[::2], *(weight_name(k) for k in steps),
                   *(f'facts_{k}.npz' for k in (0, *steps)))
    names = (*common_names, *(f'{world}/{name}' for world in WORLDS for name in world_names))
    meta, late_binding = e99.open_seal(late_root, names, expected=digest)
    assert meta['kind'] == ('v5_e108_train_pilot' if pilot else 'v5_e108_train')
    settings, finish = (u.read(late_root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    assert settings['pilot'] == pilot and settings['parent'] == early_root.name and settings['facts'] == facts_root.name
    assert settings['worlds'] == settings['nll_candidate_order'] == list(WORLDS)
    assert (settings['start'], settings['start_tokens']) == review.coordinate(0)
    stop, fact_steps, _, weight_steps = review.schedule(pilot)
    assert settings['updates'] == stop and settings['binding_local_steps'] == list(fact_steps)
    assert settings['weight_local_steps'] == list(weight_steps) and set(steps) <= set((*weight_steps, stop))
    assert settings['stream'].isidentifier()
    stream_root = late_root.parent / settings['stream']
    cfg, spec, _, _, held, arrays, stream, oracle, exact, bindings = review.open_inputs(
        early_root, stream_root, facts_root)
    for name, reference in meta['sources'].items():
        review.check_reference(bindings[name], reference)
    assert settings['common_oracle'] == oracle and settings['exact_replay'] == exact
    assert settings['stream_sha256'] == stream['stream_sha256'] and settings['dev_sha256'] == u.digest(held)
    assert cfg == u.read(late_root / 'config.json') and spec == settings['fork_config'] and spec['rule'] == 'shared'
    records = {}
    for world in WORLDS:
        folder = late_root / world
        record = u.read(folder / 'finish.json')
        assert record == finish['worlds'][world] and record['world'] == world
        assert record['spec'] == spec and u.read(folder / 'config.json') == cfg
        assert record['parent_checkpoint_sha256'] == bindings['parent']['files'][f'{world}/final.pt']
        assert (record['end'], record['tokens']) == review.coordinate(stop)
        records[world] = record
        for k in steps:
            checkpoint_ref(late_binding, record, world, k)
    return cfg, spec, held, arrays, settings, records, dict(bindings, late=late_binding)


def checkpoint_ref(binding, record, world, k):
    filename = weight_name(k)
    relative = f'{world}/{filename}'
    step, tokens = review.coordinate(k)
    digest = binding['files'][relative]
    expected = dict(step=step, tokens=tokens, sha256=digest)
    if filename == 'final.pt':
        assert record['checkpoints'][filename] == expected
    else:
        assert record['weights'][filename] == dict(expected, local=k)
    return dict(expected, file=relative, path=str(Path(binding['path']) / relative))


def assert_full_checkpoint(saved, cfg, spec, k):
    step, tokens = review.coordinate(k)
    assert saved['coordinate'] == e70.COORDINATE
    assert (saved['step'], saved['data_cursor'], saved['tokens']) == (step, step, tokens)
    assert saved['config'] == cfg and saved['fork_config'] == spec and saved['perm'] is None


def load_work_models(binding, cfg, spec):
    models, states, receipts = [], [], {}
    for world in WORLDS:
        name = f'{world}/final.pt'
        path = Path(binding['path']) / name
        digest = binding['files'][name]
        model, opt, saved = e99.load_checkpoint(path, sha256=digest)
        assert_full_checkpoint(saved, cfg, spec, 0)
        models.append(model.eval())
        states.append(saved['model'])
        receipts[world] = dict(path=str(path), file=name, sha256=digest, step=saved['step'], tokens=saved['tokens'])
        del opt, saved
    return tuple(models), tuple(states), receipts


def load_late(binding, records, cfg, spec, k):
    states, receipts = [], {}
    for world in WORLDS:
        receipt = checkpoint_ref(binding, records[world], world, k)
        full = k == STEPS[-1]
        weights = torch.load(receipt['path'], map_location='cpu', weights_only=not full)
        if full:
            assert_full_checkpoint(weights, cfg, spec, k)
            weights = weights['model']
        states.append(weights)
        receipts[world] = receipt
    return tuple(states), receipts


def read_archived(root, arrays, k):
    results = {}
    step, tokens = review.coordinate(k)
    for world in WORLDS:
        raw = review.train.read_npz(root / world / f'facts_{k}.npz')
        assert (raw['local'], raw['step'], raw['tokens']) == (k, step, tokens)
        for key in review.FACT_KEYS:
            np.testing.assert_array_equal(raw[key], arrays[key])
        results[world] = {key: raw[key] for key in FACT_FIELDS}
    return results


def check_controls(jobs, measured):
    indices = {(job['base'], job['group'], job['mode'], job['seed']): i for i, job in enumerate(jobs)}
    checks = {}
    for name, left, right in (
        ('empty_matches_native', ('late', 'empty', 'replace'), ('late', 'all', 'native')),
        ('center_matches_reverse_replace', ('late', 'all', 'center'), ('early', 'all', 'replace')),
    ):
        report = restore.compare_eval(measured[indices[(*left, SEED)]], measured[indices[(*right, SEED)]])
        assert report['exact'], (name, report)
        checks[name] = report
    zero = measured[indices[('late', 'all', 'zero', SEED)]]
    report = restore.compare_eval({key: value[0] for key, value in zero.items()},
                                  {key: value[1] for key, value in zero.items()})
    assert report['exact'], ('zero_worlds_equal', report)
    checks['zero_worlds_equal'] = report
    return checks


@torch.no_grad()
def measure_step(out, k, design, pair, arrays, held, groups, tail, spec, archived):
    jobs = jobs_for(k, design)
    measured, dev, dev_indices, times = [], [], [], []
    for i, job in enumerate(jobs):
        base, group, mode, seed = (job[key] for key in ('base', 'group', 'mode', 'seed'))
        tick = perf_counter()
        with pair.intervene(base=base, group=group, mode=mode, seed=seed) as models:
            with swap.full_precision():
                sides = [swap.measure(model, arrays, batch=BATCH, last=True, bf16=False) for model in models]
            measured.append({key: np.stack([side[key] for side in sides]) for key in FACT_FIELDS})
            if needs_dev(job):
                dev.append([e99.evaluate(model, held, groups, tail, spec, batch=BATCH, bf16=True)[0]
                            for model in models])
                dev_indices.append(i)
        pair.verify_restored(base=base)
        times.append(perf_counter() - tick)
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(jobs):
            print(out.name, k, i + 1, len(jobs), base, group, mode, seed, flush=True)

    controls = check_controls(jobs, measured)
    native = {base: {world: restore.compare_eval({key: raw[key][i] for key in FACT_FIELDS}, archived[base][world])
                     for i, world in enumerate(WORLDS)}
              for base, raw in zip(('early', 'late'), measured[:2], strict=True)}
    points = {key: np.stack([row[key] for row in measured]) for key in FACT_FIELDS}
    effect = swap.paired_effect(points['margin'][:, 0], points['margin'][:, 1])
    step, tokens = review.coordinate(k)
    clock = dict(k=k, step=step, tokens=tokens, early_step=review.START, early_tokens=review.START_TOKENS)
    u.save(out / f'jobs_{k}.json', jobs)
    np.savez_compressed(out / f'facts_{k}.npz', **clock, **points, effect=effect,
                        world_names=WORLDS, candidate_order=WORLDS, job_index=np.arange(len(jobs)),
                        **{key: arrays[key] for key in review.FACT_KEYS})
    dev_names = {key: dev[0][0][key] for key in DEV_NAMES}
    for row in dev:
        for side in row:
            for key in DEV_NAMES:
                np.testing.assert_array_equal(side[key], dev_names[key])
    np.savez_compressed(out / f'dev_{k}.npz', **clock, world_names=WORLDS, job_index=dev_indices, **dev_names,
                        **{key: np.stack([[side[key] for side in row] for row in dev]) for key in DEV_FIELDS})
    u.save(out / f'metrics_{k}.json', pair.metrics())
    u.save(out / f'checks_{k}.json', dict(**clock, controls=controls, native_vs_e108=native,
                                        job_wall_seconds=times, restored_exact=True))
    return dict(**clock, jobs=len(jobs), dev_jobs=len(dev), job_wall_seconds=sum(times))


def run(tag, early_tag, late_tag, facts_tag, steps, design):
    steps = validate_steps(steps, design)
    assert all(tag.isidentifier() for tag in (tag, early_tag, late_tag, facts_tag))
    home = u.ROOT / 'analysis'
    out, early_root, late_root, facts_root = (home / tag for tag in (tag, early_tag, late_tag, facts_tag))
    assert not out.exists(), out
    cfg, spec, held, arrays, training, records, sources = open_inputs(early_root, late_root, facts_root, steps, design)
    groups = np.load(Path(sources['corpus']['path']) / 'groups.npy', allow_pickle=False)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    tail = torch.as_tensor(groups >= 2, device=device)
    models, early, early_receipts = load_work_models(sources['parent'], cfg, spec)
    archived_early = read_archived(late_root, arrays, 0)
    out.mkdir(exist_ok=False)
    code = review.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e109_measure.py'), Path(delta.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    settings = dict(command=sys.orig_argv, design=design, steps=steps, early=early_tag, late=late_tag, facts=facts_tag,
                    review_mode=training['mode'], worlds=WORLDS, candidate_order=WORLDS, batch=BATCH, seed=SEED,
                    dev_sha256=training['dev_sha256'], binding_precision='FP32, TF32 disabled, last-position logits',
                    dev_precision='Native E102 BF16 autocast and FP32 loss decomposition',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device),
                    fact_axes=['job', 'world', 'template', 'pair', 'subject', 'carrier'],
                    candidate_fields=['candidate_logits', 'nll'],
                    effect_axes=['job', 'template', 'pair', 'subject', 'carrier'],
                    dev_axes=dict(values=['dev_job', 'world', 'document', 'position', 'metric'],
                                  masks=['dev_job', 'world', 'bucket', 'document', 'position'],
                                  gold_class=['dev_job', 'world', 'document', 'position']),
                    dev_job_index='Zero-based index into jobs_{k}.json and facts_{k}.npz',
                    timing='Per-job wall time includes parameter installation, forward readouts and restoration audit.')
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    results = []
    for k in steps:
        late, receipts = load_late(sources['late'], records, cfg, spec, k)
        pair = delta.DeltaPair(*models, early=early, late=late)
        archived = dict(early=archived_early, late=read_archived(late_root, arrays, k))
        result = measure_step(out, k, design, pair, arrays, held, groups, tail, spec, archived)
        results.append(dict(result, late_checkpoints=receipts))
        del pair, late
    for binding in sources.values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(early_checkpoints=early_receipts, steps=results)
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e109_measure', settings=settings, sources=sources, code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--early', required=True)
    parser.add_argument('--late', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--steps', nargs='+', required=True, type=int, choices=STEPS)
    parser.add_argument('--design', required=True, choices=DESIGNS)
    args = parser.parse_args(argv)
    return run(args.tag, args.early, args.late, args.facts, args.steps, args.design)


if __name__ == '__main__':
    main()
