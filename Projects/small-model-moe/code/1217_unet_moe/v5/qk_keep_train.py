"""Refork live Q72 model and Adam checkpoints for common-only review."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from io import BytesIO
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import qk_keep as keep
import qk_tournament as tournament


agg, cert, data, qr, report = keep.agg, keep.cert, keep.data, keep.qr, keep.report
ar, smooth = tournament.ar, tournament.clock.smooth
ORIGINS = {'oldknearfree': 'knearfree', 'oldknear': 'knear'}
NATIVE = {'oldknearfree': 'free', 'oldknear': 'guard'}
FREEZES = {'free': (), 'K': ('K',), 'gate': keep.GATE, 'both': ('K', *keep.GATE), 'guard': ()}
REVIEW = range(report.JOINT + 1, report.END + 1)
MOMENT_PREFIX = {'K': 'K_', 'A': 'A_', 'B': 'B_',
                 'gate.head.weight': 'gate_weight_', 'gate.head.bias': 'gate_bias_'}
EVENT_SUMS = ('n', 'native_joint_correct', 'correct_to_wrong', 'wrong_to_correct',
              'changed_route_n', 'lost_same_route_n', 'final_correct', 'joint_nll_sum', 'final_nll_sum',
              *(f'{mark}_route_{route}_n' for mark in ('joint', 'final') for route in keep.RULES))


def branches(origin):
    fixed = ('free', 'K', 'gate', 'both')
    return (*fixed, 'guard') if NATIVE[origin] == 'guard' else fixed


def validate_origins(recipes):
    tournament.validate_recipe(list(recipes.values()))
    for origin, mode in ORIGINS.items():
        assert recipes[origin]['mode'] == mode, origin


def restore(reader, saved, digest, expected_adam):
    model = deepcopy(reader).train().requires_grad_(True)
    model.load_state_dict(saved['model'], strict=True)
    adam = agg.AdamState(model, parts='k')
    adam.load_state_dict(saved['optimizer'], strict=True)
    keep.exactly(model.state_dict(), saved['model'])
    keep.exactly(adam.state_dict(), saved['optimizer'])
    assert qr.weights_hash(model) == saved['weights_sha256']
    assert smooth.tensor_hash(digest, adam.state_dict()) == expected_adam
    return model, adam


def clock_fields(adam):
    fields = dict(condition_steps=int(adam.condition_steps), value_steps=int(adam.value_steps))
    fields.update({f'k_steps_{i}': int(clock) for i, clock in enumerate(adam.qk_steps)})
    return fields


def review_update(model, adam, x, y, rates, branch):
    frozen = FREEZES[branch]
    applied = dict(rates)
    if 'K' in frozen:
        applied['lr_q'] = np.zeros_like(rates['lr_q'])
    if 'A' in frozen:
        applied['lr_c'] = 0.
    qk = adam.qk_steps.clone()
    condition, value = int(adam.condition_steps), int(adam.value_steps)
    guard = branch == 'guard'
    start = perf_counter()
    result = agg.step(model, adam, x, y, rates=applied, read='probability', parts='k',
                      value='shared', write='both' if guard else 'all')
    elapsed = perf_counter() - start
    admitted = result['admitted'] if guard else len(x)
    load = result['assigned_load'] if guard else result['responsibility_mass']
    mask = (load > 0) & (torch.as_tensor(applied['lr_q']) != 0.)
    mask[0] = False
    keep.exactly(adam.qk_steps, qk + mask)
    assert int(adam.condition_steps) == condition + int(applied['lr_c'] != 0. and admitted > 0)
    assert int(adam.value_steps) == value + int(rates['lr_v'] != 0.)
    loss = float(result['loss'])
    assert math.isfinite(loss)
    return loss, admitted, elapsed


def check_frozen(model, adam, saved, branch):
    state = model.state_dict()
    initial = saved['model']
    frozen = FREEZES[branch]
    for key in (*keep.FROZEN, *frozen):
        keep.exactly(state[key], initial[key])
    keep.exactly(state['K'][0], initial['K'][0])
    prefixes = ('Q_', *(MOMENT_PREFIX[key] for key in frozen))
    for key, initial_value in saved['optimizer'].items():
        if key.startswith(prefixes) or (key == 'qk_steps' and 'K' in frozen) or (
                key == 'condition_steps' and 'A' in frozen):
            keep.exactly(adam.state_dict()[key], initial_value)


def read_updates(inputs, tag, parent, world, origin, cfg, recipe):
    raw = inputs.member(tag, parent, f'w{world}/{origin}/updates.npz')
    fields = ('step', 'tokens', 'lr_q', 'lr_c', 'lr_v', 'loss', 'admitted', 'qk_steps',
              'condition_steps', 'value_steps', 'probed', 'recoverable', 'extra_forward_mac')
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        updates = {key: saved[key] for key in fields}
    steps = np.arange(data.WARM + 1, report.END + 1)
    np.testing.assert_array_equal(updates['step'], steps)
    np.testing.assert_array_equal(updates['tokens'], steps * data.BATCH)
    schedule = ar.update_schedule(cfg, recipe['q'], recipe['a'], recipe['v'])
    for key in ('lr_q', 'lr_c', 'lr_v'):
        np.testing.assert_array_equal(updates[key], [row[key] for row in schedule])
    assert not any(updates[key].any() for key in ('probed', 'recoverable', 'extra_forward_mac'))
    return {key: values[data.MIX:] for key, values in updates.items()}


def verify_native_step(adam, loss, admitted, updates, i):
    assert loss == updates['loss'][i] and admitted == updates['admitted'][i], int(updates['step'][i])
    np.testing.assert_array_equal(adam.qk_steps.numpy(), updates['qk_steps'][i])
    for key in ('condition_steps', 'value_steps'):
        assert int(getattr(adam, key)) == updates[key][i]


def verify_native_final(model, adam, saved, digest, expected_adam):
    keep.exactly(model.state_dict(), saved['model'])
    keep.exactly(adam.state_dict(), saved['optimizer'])
    assert qr.weights_hash(model) == saved['weights_sha256']
    assert smooth.tensor_hash(digest, adam.state_dict()) == expected_adam


def endpoint_rows(key, panel, joint, final):
    initial_metrics, before, initial_routes, _ = joint
    final_metrics, after, final_routes, _ = final
    for e in keep.RULES:
        n = initial_metrics[e]['n']
        assert n == final_metrics[e]['n'] == after[e].size
        route_counts = {f'{mark}_route_{r}_n': int(count) for mark, routes in
                        (('joint', initial_routes), ('final', final_routes))
                        for r, count in enumerate(np.bincount(routes[e], minlength=4))}
        yield dict(**key, panel=panel, e=e, n=n, final_correct=int(after[e].sum()),
                   joint_nll_sum=n * initial_metrics[e]['nll'], final_nll_sum=n * final_metrics[e]['nll'],
                   **keep.events(before[e], after[e], initial_routes[e], final_routes[e]), **route_counts)


def summarize_endpoints(rows, key):
    totals = {field: sum(row[field] for row in rows) for field in EVENT_SUMS}
    n = totals['n']
    before = totals['native_joint_correct']
    stayed = before - totals['correct_to_wrong']
    assert stayed + totals['wrong_to_correct'] == totals['final_correct']
    assert all(sum(totals[f'{mark}_route_{r}_n'] for r in keep.RULES) == n for mark in ('joint', 'final'))
    joint_nll, final_nll = (totals[f'{mark}_nll_sum'] / n for mark in ('joint', 'final'))
    return dict(**key, **totals, stayed_correct=stayed, retained_rate=stayed / before if before else None,
                correct_to_wrong_rate=totals['correct_to_wrong'] / n, joint_accuracy=before / n,
                final_accuracy=totals['final_correct'] / n, joint_nll=joint_nll, final_nll=final_nll,
                joint_risk=joint_nll - report.ENTROPY, final_risk=final_nll - report.ENTROPY,
                review_dr=final_nll - joint_nll)


def replay(reader, joint, final, live, digest, batches, panels, initial, archived, warm, identity, branch):
    start = perf_counter()
    model, adam = restore(reader, joint, digest, live['joint_adam_sha256'])
    first_clocks = clock_fields(adam)
    native = branch == NATIVE[identity['origin']]
    curves, losses, times = [], [], []
    admitted_n = 0
    checks = {}

    def measure(step, name, measured):
        points = measured[0]
        if native or step == report.JOINT:
            keep.verify_metrics(points, archived.loc[step, name])
        curves.extend(dict(**identity, branch=branch, step=step, tokens=step * data.BATCH, panel=name, **point)
                      for point in points)
        if name == 'old_seen':
            checks[step] = keep.endpoint_flags(points, warm)

    measure(report.JOINT, 'old_seen', initial['old_seen'])
    for i, step in enumerate(REVIEW):
        rates = {key: batches[key][i] for key in ('lr_q', 'lr_c', 'lr_v')}
        loss, admitted, elapsed = review_update(model, adam, batches['x'][i], batches['y'][i], rates, branch)
        losses.append(loss)
        times.append(elapsed)
        admitted_n += admitted
        if native:
            verify_native_step(adam, loss, admitted, batches, i)
        if step in report.REVIEW_GRID and step != report.END:
            measure(step, 'old_seen', keep.score(model, panels['old_seen']))
    check_frozen(model, adam, joint, branch)
    if native:
        verify_native_final(model, adam, final, digest, live['final_adam_sha256'])
    endpoints = []
    for name in qr.PANELS:
        measured = keep.score(model, panels[name])
        measure(report.END, name, measured)
        if 'A' in FREEZES[branch]:
            np.testing.assert_array_equal(measured[2], initial[name][2])
        endpoints.extend(endpoint_rows(dict(identity, branch=branch), name, initial[name], measured))
    last_clocks = clock_fields(adam)
    tail = summarize_endpoints([row for row in endpoints if row['panel'] == 'old_seen' and row['e'] != 0], {})
    n = len(REVIEW) * data.BATCH
    world = dict(**identity, branch=branch, native_exact=native, review_updates=len(REVIEW), review_examples=n,
                 common_examples=n, admitted_examples=admitted_n, review_loss_sum=math.fsum(losses) * data.BATCH,
                 review_update_seconds=math.fsum(times), branch_wall_seconds=perf_counter() - start,
                 initial_weights_sha256=joint['weights_sha256'], initial_adam_sha256=live['joint_adam_sha256'],
                 final_weights_sha256=qr.weights_hash(model), final_adam_sha256=smooth.tensor_hash(digest, adam.state_dict()),
                 archive_final_weights_sha256=final['weights_sha256'], archive_final_adam_sha256=live['final_adam_sha256'],
                 gate_post=all(checks[step]['e0_warm_protected'] for step in report.REVIEW_GRID),
                 tail_post_ok=checks[report.END]['all_3_pass'],
                 **{f'{mark}_{key}': value for mark, clocks in (('joint', first_clocks), ('final', last_clocks))
                    for key, value in clocks.items()}, **{f'tail_review_{key}': value for key, value in tail.items()})
    return world, curves, [summarize_endpoints([row], {key: row[key] for key in (*identity, 'branch', 'panel', 'e')})
                           for row in endpoints]


def compare_guard(worlds):
    both, guard = (next(row for row in worlds if row['origin'] == 'oldknear' and row['branch'] == branch)
                   for branch in ('both', 'guard'))
    for name in ('initial_weights_sha256', 'initial_adam_sha256', 'tail_review_n', 'tail_review_native_joint_correct'):
        assert both[name] == guard[name]
    metrics = ('final_accuracy', 'final_risk', 'correct_to_wrong', 'wrong_to_correct', 'lost_same_route_n')
    return dict(world=guard['world'], origin=guard['origin'], n=guard['tail_review_n'],
                initial_weights_sha256=guard['initial_weights_sha256'], initial_adam_sha256=guard['initial_adam_sha256'],
                guard_admitted_examples=guard['admitted_examples'],
                same_final_weights=both['final_weights_sha256'] == guard['final_weights_sha256'],
                same_final_adam=both['final_adam_sha256'] == guard['final_adam_sha256'],
                **{f'{name}_both_minus_guard': both[f'tail_review_{name}'] - guard[f'tail_review_{name}'] for name in metrics})


def world_run(root, tag, manifest_sha, world, recipes, runs, curves):
    import universal as u

    inputs = cert.AuditInputs(root)
    parent = inputs.document(Path('analysis') / tag / 'manifest.json', 'manifest', manifest_sha)
    origins = cert.Origins(inputs, parent)
    item = origins.data_rows[world]
    name, digest = item['file'], item['sha']
    assert name == f'w{world}.npz' and digest == origins.data_binding['files'][name]
    path = origins.data_dir / name
    training, panels, stream = qr.read_world(root / path, digest, u)
    inputs.hashes.append(dict(kind='world', file=path.as_posix(), sha256=digest))
    assert all(not field[report.JOINT:report.END].any() for field in training[2:])
    x, y = (field[report.JOINT:report.END] for field in training[:2])
    del training
    assert x.shape == (len(REVIEW), data.BATCH, 45) and y.shape == (len(REVIEW), data.BATCH)
    tables = dict(world=[], curves=[], endpoints=[], both_vs_guard=[])
    for origin in ORIGINS:
        group = runs.loc[origin]
        live, = group.loc[group['policy'].eq('live')].to_dict('records')
        reader, states, identity = keep.load_arm(inputs, tag, parent, origins, world, origin,
                                                 recipes[origin], group, stream)
        saved = {mark: keep.load_tensor_archive(inputs.member(tag, parent, f'w{world}/{origin}/{mark}.pt'))
                 for mark in keep.STEPS}
        for mark, step in keep.STEPS.items():
            keep.exactly(saved[mark]['model'], states[step])
            assert smooth.tensor_hash(u.digest, saved[mark]['optimizer']) == live[f'{mark}_adam_sha256']
        joint, final = saved['joint'], saved['final']
        cfg = joint['config']['source_config']
        updates = read_updates(inputs, tag, parent, world, origin, cfg, recipes[origin])
        reader.load_state_dict(joint['model'], strict=True)
        initial = {name: keep.score(reader, panel) for name, panel in panels.items()}
        archived = curves.loc[origin]
        for name, measured in initial.items():
            keep.verify_metrics(measured[0], archived.loc[report.JOINT, name])
        warm = archived.loc[report.WARM, 'old_seen', 0]
        key = dict(identity, origin=origin)
        for branch in branches(origin):
            row, series, events = replay(reader, joint, final, live, u.digest, dict(updates, x=x, y=y),
                                         panels, initial, archived, warm, key, branch)
            tables['world'].append(row)
            tables['curves'].extend(series)
            tables['endpoints'].extend(events)
    tables['both_vs_guard'].append(compare_guard(tables['world']))
    return tables, inputs.hashes


def pooled_tail(rows):
    groups = {}
    for row in rows:
        if row['e'] != 0:
            key = row['origin'], row['branch'], row['panel']
            groups.setdefault(key, []).append(row)
    for (origin, branch, panel), block in groups.items():
        worlds = {row['world'] for row in block}
        assert {(row['world'], row['e']) for row in block} == {(world, e) for world in worlds for e in (1, 2, 3)}
        assert len(block) == 3 * len(worlds)
        yield summarize_endpoints(block, dict(origin=origin, branch=branch, panel=panel, worlds=len(worlds)))


def run(tag, archive, workers):
    import universal as u

    assert tag.isidentifier() and archive.isidentifier() and tag != archive and workers > 0
    assert (report.JOINT, report.END, len(REVIEW)) == (768, 896, 128)
    inputs = cert.AuditInputs(u.ROOT)
    parent = inputs.parent(archive)
    assert parent['kind'] == 'v5_qk_tournament'
    manifest_sha = inputs.hashes[-1]['sha256']
    origins = cert.Origins(inputs, parent)
    assert origins.source['steps'] == data.STEPS and origins.source['panel_order'] == list(qr.PANELS)
    assert set(keep.WORLDS) <= origins.data_rows.keys()
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = keep.access(out, u, origins)
    for name, digest in parent['sources'].items():
        member = f'src/{Path(name).name}'
        assert parent['files'][member] == digest
        inputs.member(archive, parent, member)
    recipes, runs, _ = keep.archive_tables(inputs, archive, parent)
    validate_origins(recipes)
    curves = cert.csv_frame(inputs.member(archive, parent, 'curves.csv'))
    columns = ['world', 'label', 'step', 'panel', 'e']
    keep_rows = curves['label'].isin(ORIGINS) & curves['policy'].eq('live')
    curves = curves.loc[keep_rows].set_index(columns, verify_integrity=True).sort_index()
    assert curves['inference'].eq('hard').all() and curves['n'].eq(data.EVAL_ROWS).all()
    assert curves['tokens'].eq(curves.index.get_level_values('step') * data.BATCH).all()
    sources = keep.snapshot_sources(inputs, out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_qk_keep_train.py'), Path(ar.__file__).resolve(),
                 Path(tournament.__file__).resolve(), Path(smooth.__file__).resolve(), u.REPO / 'tools/check_assets.py'):
        raw = inputs.read(path, 'source')
        with (out / 'src' / path.name).open('xb') as handle:
            handle.write(raw)
        sources[path.name] = inputs.hashes[-1]['sha256']
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as log, ProcessPoolExecutor(
            max_workers=min(workers, len(keep.WORLDS)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, u.ROOT, archive, manifest_sha, world, recipes,
                            runs.loc[world], curves.loc[world]): world for world in keep.WORLDS}
        for job in as_completed(jobs):
            world = jobs[job]
            completed[world] = job.result()
            log.write(json.dumps(dict(world=world, status='complete', utc=qr.utc_now())) + '\n')
    tables = dict(world=[], curves=[], endpoints=[], both_vs_guard=[])
    for world in keep.WORLDS:
        rows, hashes = completed.pop(world)
        for name in tables:
            tables[name].extend(rows[name])
        inputs.hashes.extend(hashes)
    assert len(tables['world']) == len(keep.WORLDS) * sum(len(branches(origin)) for origin in ORIGINS)
    tables['pooled_tail'] = list(pooled_tail(tables['endpoints']))
    for name, rows in tables.items():
        report.write_csv(out / f'{name}.csv', rows)
    bindings = list({(row['file'], row['sha256']): row for row in inputs.hashes}.values())
    for row in bindings:
        assert u.sha(u.ROOT / row['file']) == row['sha256'], row['file']
    u.check_files(out / 'src', sources)
    assert u.sha(out / 'access.json') == receipt
    settings = dict(archive=archive, archive_manifest_sha256=manifest_sha, command=[sys.executable, *sys.argv],
                    worlds=list(keep.WORLDS), origins=ORIGINS, primary_origin='oldknearfree',
                    native=NATIVE, branches={origin: branches(origin) for origin in ORIGINS},
                    joint=report.JOINT, review_steps=[REVIEW.start, REVIEW.stop - 1], workers=workers,
                    device='cpu', dtype='float32', worker_threads=1, deterministic=True,
                    torch=str(torch.__version__), numpy=np.__version__, confidence_cut=agg.PUBLIC_WRITE_CUT,
                    training='Use sealed observed labels and rates. Fixed freezes set the named learning rate to zero from the joint model and Adam state. V uses its original rate. Guard uses native confidence-based both writes.',
                    evaluation='Use hard K-only deployment. Joint-to-final transitions use identical examples within each original panel. Tail pools sum rules 1 through 3 across worlds. Loss is expected noisy-label NLL and correctness uses clean labels.',
                    denominators='Retained rate divides by joint correct. Correct-to-wrong rate divides by all panel examples. Review loss sum aggregates observed-target mixture loss over full batches.',
                    timing='Update seconds include the native step. Branch wall seconds also include restoration, checks and evaluation.')
    u.save(out / 'settings.json', settings)
    u.save(out / 'inputs.json', bindings)
    u.seal(out, dict(kind='v5_qk_keep_train', settings=settings, inputs=bindings, sources=sources, access_sha256=receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('archive')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    return run(args.tag, args.archive, args.workers)


if __name__ == '__main__':
    main()
