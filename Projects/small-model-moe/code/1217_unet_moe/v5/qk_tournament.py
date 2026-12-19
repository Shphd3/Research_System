"""Compare tuned multi-read and one-read training under hard deployment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import qk_clock_gate as clock
import qk_direct as direct


ar, qr, data, report = direct.ar, direct.qr, direct.data, direct.report
agg, gain = ar.agg, ar.agg.gain
Q76_WRITES = {write: write for write in agg.FACTORIAL_WRITES}
Q76_WRITES.update(kprotect='private', gprotect='gateonly')
MODES = ('four', 'single', 'recent', 'guardfree', 'fourk', 'kguard', 'knear',
         'zsingle', 'kclean', 'knearfree', *Q76_WRITES)
POLICIES = clock.DEPLOYMENTS
# Training read, enabled gain sides, initialization, write rule.
DESIGNS = {
    'four': ('probability', 'qk', 'native', 'all'),
    'single': ('channels', 'k', 'identity', 'guard'),
    'recent': ('channels', 'k', 'identity', 'guard'),
    'guardfree': ('channels', 'k', 'identity', 'all'),
    'fourk': ('probability', 'k', 'identity', 'all'),
    'kguard': ('probability', 'k', 'identity', 'guard'),  # Q30cheap kanswer
    'knear': ('probability', 'k', 'native', 'both'),  # Q30hard kinit
    'zsingle': ('channels', 'k', 'native', 'guard'),
    'kclean': ('probability', 'k', 'identity', 'guard'),
    'knearfree': ('probability', 'k', 'native', 'all'),
    **{mode: ('probability', 'k', 'native', write) for mode, write in Q76_WRITES.items()},
}
Q30_ARMS = {'kguard': 'kanswer', 'knear': 'kinit'}
NEAR_K = ('knear', 'zsingle', 'knearfree', *Q76_WRITES)
CHANNEL_FEEDBACK = ('single', 'recent', 'zsingle')


def validate_recipe(arms):
    assert isinstance(arms, list) and arms
    labels = set()
    for arm in arms:
        assert arm.keys() == {'label', 'mode', 'q', 'a', 'v'}
        label = arm['label']
        assert isinstance(label, str) and label.isidentifier() and label not in labels
        assert arm['mode'] in MODES
        assert all(type(arm[key]) in (int, float) and math.isfinite(arm[key]) and arm[key] >= 0
                   for key in ('q', 'a', 'v'))
        labels.add(label)
    return arms


def source_arm(setup, label):
    arm, = (arm for arm in setup['arms'] if arm['label'] == label)
    assert (arm['d'], arm['c'], arm['ramp'], arm['review']) == (32, 32, 1, 'normal')
    assert arm['prior']['kind'] == 'causal'
    return arm


@torch.no_grad()
def afree_fork(warmed, seed, tables):
    model = gain.Gain(warmed, agg.SPEC, seed, mode='gain')
    model.verify_base(warmed)
    model.A.copy_(tables[0])
    model.B.copy_(tables[1])
    return model


def start(warmed, afree, seed, mode):
    if mode == 'four':
        model = deepcopy(afree)
        return model, gain.AdamState(model)
    read, _, init, _ = DESIGNS[mode]
    name = 'kinit' if mode in NEAR_K else 'kanswer' if read == 'probability' else 'kblend'
    return ar.new_arm(warmed, afree, seed, name, init=init)


@torch.no_grad()
def hard(model, x, mode):
    if mode == 'four':
        return gain.evaluate(model, x)
    return agg.predict(model, x, 'hard', 'k')


@torch.no_grad()
def verify_start(model, afree, panels, mode, condition_sha):
    assert direct.prior.condition_hash(model.A, model.B) == condition_sha
    assert (qr.gate_grid(afree).argmax(-1) == 0).all()
    np.testing.assert_array_equal(qr.gate_grid(model), qr.gate_grid(afree))
    for panel in panels.values():
        for x in panel['x']:
            public = agg.predict(afree, x, 'pick0', 'qk')
            torch.testing.assert_close(hard(model, x, mode), public, atol=0, rtol=0)


def make_feedback(model, mode):
    if mode in CHANNEL_FEEDBACK:
        return clock.TrainingFeedback('recent' if mode == 'recent' else 'none',
                                      ar.forward_mac(model, 'probability', diagnostic=False))
    return None


def update(model, adam, mode, feedback, training, step, rates):
    """Use the original observed-target update for each training read."""
    if mode in CHANNEL_FEEDBACK:
        row, elapsed, errors, _ = feedback.update(model, adam, training[:2], step, rates)
        fields = ('loss', 'admitted', 'qk_steps', 'condition_steps', 'value_steps',
                  'probed', 'recoverable', 'extra_forward_mac')
        return dict(**{key: row[key] for key in fields}, errors=errors), elapsed

    x, y, e, shuffled = (field[step - 1] for field in training)
    read, parts, _, write = DESIGNS[mode]
    if mode == 'four':
        result, elapsed = qr.update_batch(model, adam, x, y, e, shuffled, rates, step_fn=gain.step)
    elif mode == 'kclean' and step == data.WARM + 1:
        started = perf_counter()
        assert torch.all(model.Q == 1) and torch.all(model.K == 1)
        # Equal route logits imply zero condition credit. Keep the native Adam step.
        with ExitStack() as hooks:
            for name in clock.ROUTER:
                handle = model.get_parameter(name).register_hook(torch.zeros_like)
                hooks.callback(handle.remove)
            result = agg.step(model, adam, x, y, rates=rates, read=read, parts=parts, value='shared', write=write)
        elapsed = perf_counter() - started
    else:
        started = perf_counter()
        result = agg.step(model, adam, x, y, rates=rates, read=read, parts=parts, value='shared', write=write)
        elapsed = perf_counter() - started
    admitted = len(x) if write == 'all' else result['admitted']
    return dict(loss=float(result['loss']), admitted=admitted, qk_steps=result['qk_steps'].tolist(),
                condition_steps=result['condition_steps'].item(), value_steps=result['value_steps'].item(),
                errors=None, probed=0, recoverable=0, extra_forward_mac=0), elapsed


def parameter_budget(model, mode, arm):
    read, parts, _, _ = DESIGNS[mode]
    counts = model.budget()
    gains = sum(getattr(model, name.upper()).shape[1] for name in parts)
    logical = counts['effective_parameters']
    # Count the whole shared blocks and only the gain banks consumed by each read.
    shared = logical - model.Q.numel() - model.K.numel()
    active_hard, active_train = shared + gains, shared + gain.ROUTES * gains
    condition, value = counts['condition_parameters'], counts['value_parameters']
    hard_mac = ar.forward_mac(model, 'hard', diagnostic=True)
    return dict(logical_params=logical, stored_params=counts['stored_parameters'],
                nominal_active_params=active_hard, nominal_active_train_params=active_train,
                trainable_params=(gain.ROUTES - 1) * gains * (arm['q'] > 0)
                + condition * (arm['a'] > 0) + value * (arm['v'] > 0),
                qk_adam_groups=counts['qk_adam_groups'], forward_mac_per_example=hard_mac,
                forward_mac=hard_mac, train_forward_mac_per_example=ar.forward_mac(model, read, diagnostic=False),
                train_attention_reads_per_example=gain.ROUTES if read == 'probability' else 1,
                hard_attention_reads_per_example=1)


def costs(k, terminal_k, trace, policy, shadows, warm_cost, prior, train_mac):
    warm_seconds, warm_mac = warm_cost
    aux_targets, aux_forward, aux_train, prior_seconds = prior
    active = policy != 'live'
    shadow = shadows[policy if active else 'event']
    ledger = dict(warm_seconds=warm_seconds, warm_forward_mac=warm_mac, prior_seconds=prior_seconds,
                  aux_targets=aux_targets, aux_forward_mac=aux_forward, aux_train_matmul_mac=aux_train,
                  **shadow.budget('gate' if active else 'live'))
    for suffix, stop in (('at_k', k), ('at_terminal_review_k', terminal_k), ('mix', data.MIX), ('full', len(trace))):
        rows = trace[:stop]
        updates = sum(row['replay_seconds'] for row in rows)
        ema = shadow.init_seconds['router'] + sum(row['router'] for row in shadow.seconds[:stop]) if active else 0.
        credits = sum(row['recoverable'] for row in rows)
        probe_mac = sum(row['extra_forward_mac'] for row in rows)
        writes = sum(row['gate_write'] for row in rows)
        examples = (data.WARM + stop) * data.BATCH
        base_mac = stop * data.BATCH * train_mac
        values = dict(seconds=warm_seconds + prior_seconds + updates + ema, update_seconds=updates,
                      replay_update_seconds=updates, ema_seconds=ema, router_ema_seconds=ema,
                      probes=sum(row['probed'] for row in rows), credits=credits,
                      observed_examples=examples, total_supervision_events=examples + aux_targets + credits,
                      gate_writes=writes, ema_updates=writes if active else 0, base_forward_mac=base_mac,
                      probe_forward_mac=probe_mac, forward_mac=warm_mac + aux_forward + base_mac + probe_mac)
        ledger.update({f'{key}_{suffix}': value for key, value in values.items()})
    mix_mac = ledger['base_forward_mac_mix'] + ledger['probe_forward_mac_mix']
    main_mac = ledger['base_forward_mac_full'] + ledger['probe_forward_mac_full']
    return dict(**ledger, mix_forward_mac=mix_mac, review_forward_mac=main_mac - mix_mac,
                main_forward_mac=main_mac, review_seconds=ledger['update_seconds_full'] - ledger['update_seconds_mix'])


def measure(model, mode, panels, step, points, hits):
    for panel in ar.evaluation_panels(step):
        if mode == 'four':
            rows, details = qr.score_panel(model, panels[panel], evaluate_fn=gain.evaluate)
            rows = [{key: row[key] for key in ('n', *report.STAT_FIELDS)} for row in rows]
            correct = details['pred'] == panels[panel]['y']
        else:
            rows, correct = ar.score_panel(model, panels[panel], 'hard', 'k')
        for e, row in enumerate(rows):
            points[step, panel, e] = {key: row[key] for key in ('n', *report.STAT_FIELDS)}
        if step in qr.BOUNDARIES:
            hits[step, panel] = correct


def endpoint(u, dest, name, step, config, model, adam, scratch, shadows):
    path = dest / f'{name}.pt'
    live_hash = ar.checkpoint(path, model, adam, config, step)
    stamps = dict(live_sha256=live_hash, live_file_sha256=u.sha(path),
                  adam_sha256=clock.smooth.tensor_hash(u.digest, adam.state_dict()))
    policies = {'live': dict(weights_sha256=live_hash, overlay_sha256=None)}
    overlays = {}
    for policy, shadow in shadows.items():
        clock.deploy(scratch, model, shadow)
        overlays[policy] = shadow.tensors
        policies[policy] = dict(weights_sha256=qr.weights_hash(scratch),
                                overlay_sha256=clock.smooth.tensor_hash(u.digest, shadow.tensors))
    path = dest / f'{name}_shadow.pt'
    torch.save(dict(step=step, **stamps, policies=policies, overlays=overlays), path)
    return dict(**stamps, shadow_file_sha256=u.sha(path), policies=policies)


def train_arm(u, dest, model, adam, identity, arm, cfg, training, panels, warm_cost, prior, reference):
    dest.mkdir()
    mode = arm['mode']
    read, parts, init, write = DESIGNS[mode]
    schedule = ar.update_schedule(cfg, arm['q'], arm['a'], arm['v'])
    budget = parameter_budget(model, mode, arm)
    scratch = deepcopy(model).eval()
    feedback = make_feedback(model, mode)
    shadows = {name: clock.GateShadow(model, alpha) for name, alpha in clock.ALPHAS.items()}
    points, hits = ({name: {} for name in POLICIES} for _ in range(2))
    stamps, trace = {}, []
    config = dict(identity=identity, recipe=arm, source_config=cfg, train_read=read, parts=parts,
                  init=init, write=write, alphas=clock.ALPHAS)

    def check(step):
        measure(model, mode, panels, step, points['live'], hits['live'])
        for policy, shadow in shadows.items():
            clock.deploy(scratch, model, shadow)
            measure(scratch, mode, panels, step, points[policy], hits[policy])

    check(data.WARM)
    assert all(points[policy] == points['live'] for policy in shadows)
    prefix = None
    for step, rates in enumerate(schedule, data.WARM + 1):
        before = adam.condition_steps.item()
        row, elapsed = update(model, adam, mode, feedback, training, step, rates)
        after = adam.condition_steps.item()
        assert math.isfinite(row['loss']) and row['condition_steps'] == after
        if reference is not None:
            source, folder, record, raw = reference
            assert row['loss'] == raw['losses'][step - 1]
        if step == data.WARM + clock.FIRST_PROBE - 1:
            prefix = dict(prefix_sha256=qr.weights_hash(model),
                          prefix_adam_sha256=clock.smooth.tensor_hash(u.digest, adam.state_dict()))
        ema = {policy: shadow.advance(before, after) for policy, shadow in shadows.items()}
        trace.append(dict(step=step, tokens=step * data.BATCH, **row, **rates, gate_write=after - before,
                          replay_seconds=elapsed, **{f'{p}_ema_seconds': sec for p, sec in ema.items()}))
        if step in qr.OLD_STEPS:
            check(step)
        if step in ar.ENDPOINTS:
            name = ar.ENDPOINTS[step]
            assert adam.qk_steps[0].item() == 0
            stamps[name] = endpoint(u, dest, name, step, config, model, adam, scratch, shadows)
            if reference is not None:
                restored, saved = ar.archived_endpoint(source, folder, cfg, record, step, model)
                torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(adam.state_dict(), saved['optimizer'], atol=0, rtol=0)
                assert stamps[name]['live_sha256'] == saved['weights_sha256']

    if reference is not None:
        assert points['live'] == report.read_metrics(source.file(folder + '/metrics.csv'))
    assert all(shadow.updates == adam.condition_steps.item() for shadow in shadows.values())
    fields = [key for key in trace[0] if key != 'errors' or feedback is not None]
    with (dest / 'updates.npz').open('xb') as handle:
        np.savez_compressed(handle, **{key: np.stack([row[key] for row in trace]) for key in fields})
    u.save(dest / 'evidence.json', dict(**config, **prefix, endpoints=stamps,
                                      exact_source_replay=reference is not None,
                                      ema_init_seconds={p: s.init_seconds['router'] for p, s in shadows.items()}))
    rows, curves = [], []
    for policy in POLICIES:
        scored = points[policy]
        quality = direct.quality(scored, hits[policy])
        initial = hits[policy][data.WARM, 'old_seen'][1:]
        joint = hits[policy][qr.JOINT, 'old_seen'][1:]
        quality.update({f'tail_mix_{key}': value for key, value in report.transition_counts(initial, joint).items()})
        ledger = costs(quality['restricted_k'], quality['terminal_review_k'], trace, policy, shadows,
                       warm_cost, prior, budget['train_forward_mac_per_example'])
        hashes = {}
        for name, stamp in stamps.items():
            hashes.update({f'{name}_{key}': stamp[key] for key in
                           ('live_sha256', 'live_file_sha256', 'adam_sha256', 'shadow_file_sha256')})
            hashes.update({f'{name}_{key}': value for key, value in stamp['policies'][policy].items()})
            hashes[f'{name}_sha256'] = stamp['policies'][policy]['weights_sha256']
        rows.append(dict(**identity, policy=policy, inference='hard', train_read=read, parts=parts, init=init,
                         write=write, q=arm['q'], a=arm['a'], v=arm['v'], ramp=cfg['arm']['ramp'],
                         review=cfg['arm']['review'], **quality, **budget, **ledger, **hashes, **prefix,
                         feedback_counter_bytes=feedback.counter_bytes if feedback is not None else 0,
                         optimizer_bytes=direct.tensor_bytes(adam.state_dict().values()),
                         exact_source_replay=reference is not None))
        curves.extend(dict(world=identity['world'], label=arm['label'], policy=policy, inference='hard',
                           step=step, tokens=step * data.BATCH, panel=panel, e=e, **point)
                      for (step, panel, e), point in sorted(scored.items()))
    return rows, curves


def is_native_replay(arm, cfg, fork_sha):
    source = cfg['arm']
    return (arm['mode'] == 'four' and source['mode'] == 'gain' and source['spec'] == agg.SPEC
            and source['q'] == [0., arm['q'], arm['q'], arm['q']]
            and (source['a'], source['v']) == (arm['a'], arm['v'])
            and fork_sha == cfg['fork_weight_sha256'])


def world_run(out, source_rel, dataset_rel, pins, setup, record, item, arms, recipe_sha):
    import universal as u

    source, dataset = direct.dose.open_archives(u, source_rel, dataset_rel)
    assert (source.sha, dataset.sha) == pins
    world = record['world']
    assert item['world'] == world and item['file'] == f'w{world}.npz'
    assert item['sha'] == dataset.manifest['files'][item['file']]
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    raw = direct.compute.raw_arm(source, record, None, setup, dataset, item, stream, u)
    cfg = raw['cfg']
    warmed = direct.compute.warm_head(source, cfg)
    tables, prior_sha = direct.load_condition(source, cfg, warmed, training)
    condition_sha = direct.prior.condition_hash(*tables)
    seed = cfg['seed'] + 700000
    afree = afree_fork(warmed, seed, tables)
    afree_sha = qr.weights_hash(afree)
    src_arm = cfg['arm']
    if src_arm['mode'] == 'gain' and src_arm['spec'] == agg.SPEC:
        assert afree_sha == cfg['fork_weight_sha256']
    warm_cost = (float(raw['seconds'][:data.WARM].sum(dtype=np.float64)),
                 data.WARM * data.BATCH * warmed.budget()['forward_mac_per_example'])
    dest = out / f'w{world}'
    dest.mkdir()
    runs, curves = [], []
    for arm in arms:
        torch.manual_seed(seed)
        model, adam = start(warmed, afree, seed, arm['mode'])
        verify_start(model, afree, panels, arm['mode'], condition_sha)
        fork_sha = qr.weights_hash(model)
        identity = dict(world=world, label=arm['label'], mode=arm['mode'], source=source.root.name,
                        source_label=record['label'], source_manifest_sha256=source.sha, data=cfg['data'],
                        data_manifest_sha256=dataset.sha, stream_sha256=stream, data_sha256=item['sha'],
                        warm_sha256=cfg['warm_sha256'], warm_file_sha256=source.used[cfg['warm_checkpoint']],
                        prior_sha256=prior_sha, condition_sha256=condition_sha, fork_sha256=fork_sha,
                        afree_fork_sha256=afree_sha, recipe_sha256=recipe_sha)
        reference = (source, 'train/' + record['dir'], record, raw) if is_native_replay(arm, cfg, fork_sha) else None
        rows, series = train_arm(u, dest / arm['label'], model, adam, identity, arm, cfg, training,
                                 panels, warm_cost, raw['prior'], reference)
        runs.extend(rows)
        curves.extend(series)
    return runs, curves, dict(source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert all(name.isidentifier() for name in (args.name, args.source, args.label))
    assert args.worlds and len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    recipe_path = args.recipe.resolve()
    recipe_bytes = recipe_path.read_bytes()
    recipe_sha = sha256(recipe_bytes).hexdigest()
    arms = validate_recipe(json.loads(recipe_bytes))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    source_rel = 'v5/' + args.source
    source_receipt = direct.access(u, out, 'source', source_rel)
    discovery = direct.dose.st.Archive(u, source_rel, 'v5_qk_run')
    setup = u.read(discovery.file('config.json'))
    qr.validate_config(setup)
    source_arm(setup, args.label)
    dataset_rel = 'inputs/' + setup['data']
    receipts = dict((source_receipt, direct.access(u, out, 'dataset', dataset_rel)))
    source, dataset = direct.dose.open_archives(u, source_rel, dataset_rel)
    assert source.sha == discovery.sha
    source.file('config.json')
    manifest = source.manifest
    assert manifest['steps'] == data.STEPS and manifest['tokens_per_arm'] == data.STEPS * data.BATCH
    assert manifest['panel_order'] == list(qr.PANELS)
    assert manifest['old_seen_steps'] == list(qr.OLD_STEPS) and manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    worlds = set(args.worlds)
    assert worlds <= set(setup['worlds']) & set(dataset.manifest['worlds'])
    records = clock.qc.side.indexed([row for row in manifest['records'] if row['label'] == args.label and row['world'] in worlds],
                                    lambda row: row['world'], worlds)
    items = clock.qc.side.indexed([row for row in dataset.manifest['records'] if row['world'] in worlds],
                                  lambda row: row['world'], worlds)
    replay = clock.replay
    r = replay.r
    modules = (*clock.qc.source_modules(u, util), sys.modules[__name__], direct, clock, clock.online, clock.drift,
               clock.smooth, replay, r, r.cache, r.credit, r.credit.s, r.profile, clock.base, direct.dose,
               sys.modules['syn_report'])
    paths, hashes = direct.dose.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    with (out / 'src' / 'recipe.json').open('xb') as handle:
        handle.write(recipe_bytes)
    pins = source.sha, dataset.sha
    settings = dict(options=dict(vars(args), recipe=str(recipe_path)), command=[sys.executable, *sys.argv],
                    device='cpu', dtype='float32', threads_per_worker=1, deterministic=True,
                    torch=str(torch.__version__), numpy=np.__version__, source_config=setup, recipe=arms,
                    recipe_sha256=recipe_sha, alphas=clock.ALPHAS, policies=POLICIES, designs=DESIGNS,
                    start='Exact hard-logit and attention parity with the warm-derived afree public path. The frozen merged matcher follows the original Gain arithmetic.',
                    schedule='Use the source stream with normal review and no LR ramp. The public gain pair has zero LR. Shared V follows its own LR.',
                    evaluation='Score hard only on the original panels and steps. Use direct quality and the Q67 final mixed streak and review criterion.',
                    cutoff='Charge inclusive restricted_k and terminal_review_k on the mix clock. The latter is the confirming tick of the final mixed streak on retention success and is capped at MIX on failure. Full charges review as well.',
                    parameters='Logical counts include frozen factors. Stored counts also include cached W. Active counts include shared blocks and the enabled sides of one hard route or four training gain slots. Trainable counts use nonzero scheduled rates and private slots only.',
                    accounting='Charge archival warm and prior work once per trajectory, measured native updates and the selected EMA initialization and writes. Forward MACs charge all paid probe reads. Total supervision events count observed answers, prior targets and recoverable auxiliary credits.',
                    exclusions='Forward MACs exclude main and warm backward, optimizer, pointwise operations and evaluation. Update clocks include native backward and optimizer and exclude evaluation, hashing, scratch copies and I/O. Prior training matmul MACs are recorded separately.')
    if any(arm['mode'] in Q76_WRITES for arm in arms):
        settings['q76_supervision'] = dict(
            reference_modes=['knear', 'knearfree'], public_cut=agg.PUBLIC_WRITE_CUT,
            admission='Admit examples whose detached visible public prior is below the cut. The trace records this count for every Q76 arm.',
            objective='Every Q76 arm reports the original full-batch mixture NLL and uses its full-batch gradient for shared V. The four factorial arms use explicit local gradients at every admission count, with the original full-batch denominator. No additional forward read is used.',
            factorial='The first term in each mode name selects detached posterior or detached prior credit for K. The second selects posterior cross-entropy for the condition tensors or expected per-route NLL with the answer log probabilities detached.',
            controls='kprotect masks only K using the existing private write. gprotect masks only condition credit. Both use native posterior credit for K and condition.',
            clocks='K eligibility uses native posterior mass summed over admitted examples for the factorial arms and kprotect, and over the full batch for gprotect. At zero admissions, factorial arms pause K and condition, kprotect pauses K, and gprotect pauses condition. V follows its scheduled rate throughout.',
        )
    u.save(out / 'settings.json', settings)
    completed = {}
    readers = dict(source=source, dataset=dataset)
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, (out / 'curves.csv').open('x', newline='') as handle, \
            ProcessPoolExecutor(max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
                                initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, source_rel, dataset_rel, pins, setup, records[w], items[w], arms, recipe_sha): w
                for w in args.worlds}
        writer = None
        for job in as_completed(jobs):
            world = jobs[job]
            rows, curves, bindings = job.result()
            assert len(rows) == len(arms) * len(POLICIES) and all(row['world'] == world for row in rows)
            for role, binding in bindings.items():
                reader = readers[role]
                assert (binding['path'], binding['sha256']) == (str(reader.path), reader.sha)
                for name, digest in binding['files'].items():
                    assert reader.manifest['files'][name] == digest
                    reader.used[name] = digest
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
                writer.writeheader()
            writer.writerows(curves)
            handle.flush()
            completed[world] = rows
            progress.write(json.dumps(dict(world=world, status='complete', utc=qr.utc_now())) + '\n')
    report.write_csv(out / 'runs.csv', [row for world in args.worlds for row in completed[world]])
    bindings = {role: reader.finish() for role, reader in readers.items()}
    u.save(out / 'inputs.json', bindings)
    direct.dose.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(recipe_path) == u.sha(out / 'src' / 'recipe.json') == recipe_sha
    u.check_files(out, receipts)
    u.seal(out, dict(kind='v5_qk_tournament', inputs=bindings, settings=settings, sources=hashes,
                     recipe_sha256=recipe_sha, access_sha256=receipts))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--worlds', nargs='+', type=int, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
