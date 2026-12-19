"""Compare feedback rules and advance gate EMA only on condition Adam writes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import json
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch

import qk_drift as drift
import qk_online as online


replay, smooth = online.replay, online.smooth
base, data, qr, ar, report = online.base, online.data, online.qr, online.ar, online.report
qc, fb, READS = online.qc, online.fb, online.READS
STRATEGIES = ('recent', 'none', 'margin', 'all', 'shifted')
ALPHAS = {'event': online.ALPHA, 'slow': .03}
DEPLOYMENTS = ('live', *ALPHAS)
PRIMARY = ('margin_event', 'hard')
FIRST_PROBE = fb.PROBE_START
MARGIN = .20
ROUTER = online.GROUPS['router']
Q65 = {'q58recent': 'q65dev', 'q62recent': 'q65hold'}
IDENTITY_FIELDS = ('source', 'label', 'data', 'world', 'stream_sha256', 'data_sha256', 'warm_sha256', 'prior_sha256')


def gate_gap(logits):
    top = logits.log_softmax(-1).exp().topk(2, dim=-1).values
    return top[:, 0] - top[:, 1]


def margin_flags(gaps, shifted):
    selected = gaps <= MARGIN
    return selected.roll(1) if shifted else selected


class TrainingFeedback:
    """Read the first live gate output and use the original auxiliary teacher."""

    capture_gate = drift.DriftFeedback.capture_gate

    def __init__(self, strategy, probe_mac):
        self.strategy, self.probe_mac = strategy, probe_mac
        self.mode = 'recent' if strategy == 'recent' else 'rescue'
        self.recent = fb.RecentFeedback('recent', 'cpu', probe_mac) if strategy == 'recent' else None
        self.scores = None

    @property
    def counter_bytes(self):
        return self.recent.counter_bytes if self.recent is not None else 0

    @torch.no_grad()
    def observe(self, x, correct, mix_step):
        self.correct = correct
        if self.recent is not None:
            self.probe = self.recent.observe(x, correct, mix_step)
        elif self.strategy == 'none' or not FIRST_PROBE <= mix_step <= data.MIX:
            self.probe = torch.zeros_like(correct)
        elif self.strategy == 'all':
            self.probe = ~correct
        else:
            wrong, = (~correct).nonzero(as_tuple=True)
            gaps = gate_gap(self.scores[wrong])
            self.probe = torch.zeros_like(correct)
            self.probe[wrong] = margin_flags(gaps, self.strategy == 'shifted')
        return self.probe

    def update(self, model, adam, training, step, rates):
        active = self.strategy != 'none' and FIRST_PROBE <= step - data.WARM <= data.MIX
        try:
            if active:
                started = perf_counter()
                with model.gate.register_forward_hook(self.capture_gate):
                    row, _, _ = replay.update(model, adam, self, training, step, rates)
                seconds = perf_counter() - started
            else:
                row, seconds, _ = replay.update(model, adam, self, training, step, rates)
            with torch.no_grad():
                gaps = gate_gap(self.scores[self.probe]).tolist() if active else []
                errors = int((~self.correct).sum())
                assert len(gaps) == row['probed'] <= errors
            return row, seconds, errors, gaps
        finally:
            self.scores = None


class GateShadow:
    """A detached router overlay whose clock follows condition Adam."""

    def __init__(self, model, alpha):
        self.alpha = alpha
        self.live = smooth.router_parameters(model)
        started = perf_counter()
        self.tensors = {name: self.live[name].detach().clone() for name in ROUTER}
        assert all(value.dtype == torch.float32 for value in self.tensors.values())
        self.init_seconds = {'router': perf_counter() - started}
        self.seconds = []
        self.updates = 0

    @torch.no_grad()
    def advance(self, before, after):
        written = after - before
        assert written in (0, 1)
        elapsed = 0.
        if written:
            started = perf_counter()
            for name, value in self.tensors.items():
                value.lerp_(self.live[name], self.alpha)
            elapsed = perf_counter() - started
            self.updates += 1
        self.seconds.append({'router': elapsed})
        return elapsed

    def budget(self, policy):
        active = self.tensors.values() if policy == 'gate' else ()
        return dict(ema_tensors=len(active), ema_entries=sum(t.numel() for t in active),
                    shadow_bytes=sum(t.numel() * t.element_size() for t in active),
                    ema_updates=self.updates if policy == 'gate' else 0)


def deploy(scratch, live, shadow):
    scratch.load_state_dict(live.state_dict(), strict=True)
    smooth.install(scratch, shadow.tensors)


def costs(deployment, k, base_mac, warm_mac, warm_seconds, prior, reference_seconds, trace, shadows):
    active = deployment != 'live'
    shadow = shadows[deployment if active else 'event']
    result = online.costs('gate' if active else 'unedited', k, base_mac, warm_mac, warm_seconds,
                          prior, reference_seconds, trace, shadow)
    for suffix, stop in (('at_k', k), ('mix', data.MIX), ('full', len(trace))):
        result[f'recent_reference_seconds_{suffix}'] = result.pop(f'archive_seconds_{suffix}')
        result[f'gate_writes_{suffix}'] = sum(row['gate_write'] for row in trace[:stop])
        result[f'ema_updates_{suffix}'] = result[f'gate_writes_{suffix}'] if active else 0
    return result


def score(model, scratch, shadows, panels, step, points, hits, reference):
    if not ar.evaluation_panels(step):
        return
    replay.score_step(model, panels, step, points['live'], hits['live'], reference=reference)
    for name, shadow in shadows.items():
        deploy(scratch, model, shadow)
        exact = points['live'] if step == data.WARM else None
        replay.score_step(scratch, panels, step, points[name], hits[name], reference=exact)


def save_endpoint(u, dest, name, step, config, model, adam, scratch, shadows, archived):
    path = dest / f'{name}.pt'
    live_hash = ar.checkpoint(path, model, adam, config, step)
    saved = dict(step=step, live_sha256=live_hash, live_file_sha256=u.sha(path),
                 adam_sha256=smooth.tensor_hash(u.digest, adam.state_dict()),
                 recent_reference_file_sha256=None)
    if archived is not None:
        archive, folder, recent_config, recent_rows = archived
        member = f'{folder}/{name}.pt'
        original = torch.load(archive.file(member), map_location='cpu', weights_only=True)
        assert original['config'] == recent_config and original['step'] == original['data_cursor'] == step
        assert original['tokens'] == step * data.BATCH
        replay.same(model.state_dict(), original['model'])
        replay.same(adam.state_dict(), original['optimizer'])
        assert live_hash == original['weights_sha256'] == recent_rows['channels'][f'{name}_sha256']
        assert qr.weights_hash(model, canonical=True) == original['canonical_sha256']
        saved['recent_reference_file_sha256'] = archive.used[member]
    overlays, policies = {}, {'live': dict(weights_sha256=live_hash, overlay_sha256=None)}
    for policy, shadow in shadows.items():
        deploy(scratch, model, shadow)
        overlays[policy] = shadow.tensors
        policies[policy] = dict(weights_sha256=qr.weights_hash(scratch),
                                overlay_sha256=smooth.tensor_hash(u.digest, shadow.tensors))
    overlay_path = dest / f'{name}_shadow.pt'
    torch.save(dict(**saved, policies=policies, overlays=overlays), overlay_path)
    return dict(**saved, policies=policies, shadow_file_sha256=u.sha(overlay_path))


def prefix_match(strategy, i):
    return strategy == 'recent' or i < FIRST_PROBE - 1


def trajectory(u, dest, strategy, initial, setup, train, panels, schedule, original, reference_seconds,
               recent_rows, reference, guard_row, q65_rows, archived):
    model, adam = deepcopy(initial)
    scratch = deepcopy(model)
    config, warm_reference, label, warm_mac, warm_seconds, prior = setup
    shadows = {name: GateShadow(model, alpha) for name, alpha in ALPHAS.items()}
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    base_mac = ar.forward_mac(model, 'channels', diagnostic=False)
    feedback = TrainingFeedback(strategy, probe_mac)
    points, hits = ({p: {read: {} for read in READS} for p in DEPLOYMENTS} for _ in range(2))
    trace, endpoints = [], {}
    prefix = None
    q65_shadow = online.Shadow(model) if strategy == 'recent' else None
    q65_checked = 0
    checkpoint_config = dict(config, strategy=strategy)
    score(model, scratch, shadows, panels, data.WARM, points, hits, reference)
    for i, (step, rates) in enumerate(zip((*replay.MIX_STEPS, *replay.REVIEW_STEPS), schedule, strict=True)):
        before = adam.condition_steps.item()
        row, elapsed, errors, gaps = feedback.update(model, adam, train, step, rates)
        after = row['condition_steps']
        if prefix_match(strategy, i):
            replay.match_csv(original[i], row)
        if strategy == 'none' or i < FIRST_PROBE - 1 or step > qr.JOINT:
            assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
        ema = {p: shadow.advance(before, after) for p, shadow in shadows.items()}
        if q65_shadow is not None:
            if after == before:
                q65_shadow = None
            else:
                q65_shadow.advance(step)
                replay.same(shadows['event'].tensors, {key: q65_shadow.tensors[key] for key in ROUTER})
                q65_checked += 1
        stamps = dict(live_sha256=qr.weights_hash(model), adam_sha256=smooth.tensor_hash(u.digest, adam.state_dict()))
        if i == FIRST_PROBE - 2:
            prefix = stamps
        trace.append(dict(step=step, loss=row['loss'], lr_q=row['lr_q'], lr_c=row['lr_c'], lr_v=row['lr_v'],
                          admitted=row['admitted'], condition_steps=after, value_steps=row['value_steps'], qk_steps=row['qk_steps'],
                          errors=errors, probed=row['probed'], recoverable=row['recoverable'], probed_gate_gaps=gaps,
                          extra_forward_mac=row['extra_forward_mac'], gate_write=after - before, replay_seconds=elapsed,
                          **stamps, **{f'{p}_ema_seconds': sec for p, sec in ema.items()}))
        expected = reference if prefix_match(strategy, i) else None
        score(model, scratch, shadows, panels, step, points, hits, expected)
        if step in ar.ENDPOINTS:
            name = ar.ENDPOINTS[step]
            endpoints[name] = save_endpoint(u, dest, name, step, checkpoint_config, model, adam, scratch, shadows,
                                            archived if strategy == 'recent' else None)
    report.write_csv(dest / 'updates.csv', trace)
    u.save(dest / 'evidence.json', dict(identity=label, strategy=strategy, config=checkpoint_config, warm=warm_reference,
                                      prefix=prefix, verified_prefix_steps=FIRST_PROBE - 1, q65_clock_prefix_steps=q65_checked,
                                      q65_archive_verified=q65_rows is not None, endpoints=endpoints,
                                      initialization_seconds={p: s.init_seconds['router'] for p, s in shadows.items()},
                                      feedback_counter_bytes=feedback.counter_bytes))
    runs, curves = [], []
    for deployment in DEPLOYMENTS:
        policy = f'{strategy}_{deployment}'
        hashes = {}
        for name, endpoint in endpoints.items():
            stamp = endpoint['policies'][deployment]
            hashes.update({f'{name}_sha256': stamp['weights_sha256'], f'{name}_overlay_sha256': stamp['overlay_sha256']})
            for key in ('live_sha256', 'live_file_sha256', 'adam_sha256', 'shadow_file_sha256'):
                hashes[f'{name}_{key}'] = endpoint[key]
        for read in READS:
            scored = points[deployment][read]
            assert scored.keys() == reference[read].keys()
            quality = {key: value.item() if isinstance(value, np.generic) else value
                       for key, value in ar.acceptance(scored, hits[deployment][read]).items()}
            sustained = online.sustained(scored, quality)
            if deployment == 'live' and strategy == 'recent':
                replay.match_csv(recent_rows[read], quality)
                if q65_rows is not None:
                    replay.match_csv(q65_rows['unedited', read], dict(**quality, **sustained, **{
                        key: hashes[key] for key in ('joint_sha256', 'final_sha256', 'joint_adam_sha256', 'final_adam_sha256')}))
            if deployment == 'live' and strategy == 'none' and read == 'hard':
                replay.match_csv(guard_row, {key: quality[key] for key in ('restricted_k', 'strict')})
            if deployment == 'event' and q65_rows is not None:
                for name, endpoint in endpoints.items():
                    if endpoint['step'] - data.WARM <= q65_checked:
                        key = f'{name}_sha256'
                        replay.match_csv(q65_rows['gate', read], {key: hashes[key]})
            ledger = costs(deployment, quality['restricted_k'], base_mac, warm_mac, warm_seconds,
                           prior, reference_seconds, trace, shadows)
            runs.append(dict(**label, strategy=strategy, deployment=deployment, policy=policy, inference=read,
                             primary=(policy, read) == PRIMARY, **quality, **sustained, **hashes, **ledger,
                             prefix_sha256=prefix['live_sha256'], prefix_adam_sha256=prefix['adam_sha256'],
                             feedback_counter_bytes=feedback.counter_bytes, forward_mac=ar.forward_mac(model, read, diagnostic=True)))
            if read == 'hard':
                curves.extend(dict(strategy=strategy, policy=policy, world=label['world'], step=step,
                                   panel=panel, e=e, n=value['n'], tokens=step * data.BATCH,
                                   **{key: value[key] for key in ('accuracy', 'risk', 'nll', 'attn_acc', 'attn_mass')}, inference=read)
                              for (step, panel, e), value in sorted(scored.items()))
    return runs, curves, prefix


def world_run(out, tag, pins, source_setup, record, item, recent_rows, reference, strategies, guard_row, q65_rows):
    import universal as u

    world = record['world']
    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == pins
    folder = f'w{world}/kblend'
    config = u.read(archive.file(folder + '/config.json'))
    cfg, identity = config['source_config'], config['identity']
    assert item['file'] == f'w{world}.npz' and cfg['world'] == world
    assert item['sha'] == dataset.manifest['files'][item['file']] == cfg['data_file_sha256']
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    assert stream == cfg['stream_sha256'] == record['stream_sha256']
    assert identity == dict(source=source_tag, label='afree', data=dataset_tag, world=world,
                            stream_sha256=stream, data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                            prior_sha256=cfg['prior_checkpoint_sha256'])
    replay.match_csv(recent_rows['channels'], identity)
    raw = qc.c.raw_arm(source, record, None, source_setup, dataset, item, stream, u)
    assert raw['cfg'] == cfg
    fork, _ = base.st.load_fork(source, cfg, training)
    warm = qc.c.warm_head(source, cfg)
    warm_member = cfg['warm_checkpoint']
    saved_warm = torch.load(source.file(warm_member), map_location='cpu', weights_only=True)
    assert saved_warm['step'] == saved_warm['data_cursor'] == data.WARM
    replay.same(warm.state_dict(), saved_warm['model'])
    assert qr.weights_hash(warm) == saved_warm['weights_sha256']
    assert qr.weights_hash(warm, canonical=True) == saved_warm['canonical_sha256'] == cfg['warm_sha256'] == record['warm_sha256']
    warm_adam = qr.core.AdamState(warm)
    warm_adam.load_state_dict(saved_warm['optimizer'], strict=True)
    replay.same(warm_adam.state_dict(), saved_warm['optimizer'])
    warm_reference = dict(member=warm_member, file_sha256=source.used[warm_member],
                          adam_sha256=smooth.tensor_hash(u.digest, warm_adam.state_dict()))
    assert {key: value for key, value in fork.spec.items() if key != 'write'} == ar.agg.SPEC
    assert config['source_fork_sha256'] == cfg['fork_weight_sha256'] == qr.weights_hash(fork)
    torch.manual_seed(config['seed'])
    model, adam = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    fork_hash = qr.weights_hash(model)
    assert fork_hash == config['fork_sha256'] == recent_rows['channels']['fork_sha256']
    replay.same(adam.state_dict(), ar.agg.AdamState(model, parts='k').state_dict())
    options = archive.manifest['config']
    schedule = ar.update_schedule(cfg, *(options[key] for key in ('lr', 'gate_lr', 'v_lr')))
    original = qc.side.csv_rows(archive.file(folder + '/updates.csv'))
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    reference_seconds, _, credits, _ = qc.probe_ledger(original, 'recent', probe_mac)
    qc.check_adam(original, credits)
    warm_mac = data.WARM * data.BATCH * warm.budget()['forward_mac_per_example']
    warm_seconds = float(raw['seconds'][:data.WARM].sum())
    label = dict(**identity, archive=tag, archive_manifest_sha256=archive.sha, arm='kblend', init='identity',
                 train_read='channels', write='guard', fork_sha256=fork_hash)
    setup = config, warm_reference, label, warm_mac, warm_seconds, raw['prior']
    runs, curves, prefixes = [], [], []
    dest = out / f'w{world}'
    dest.mkdir()
    for strategy in strategies:
        path = dest / strategy
        path.mkdir()
        rows, points, prefix = trajectory(u, path, strategy, (model, adam), setup, training[:2], panels, schedule,
                                          original, reference_seconds, recent_rows, reference, guard_row,
                                          q65_rows if strategy == 'recent' else None, (archive, folder, config, recent_rows))
        runs.extend(rows)
        curves.extend(points)
        prefixes.append(prefix)
    assert all(prefix == prefixes[0] for prefix in prefixes)
    return runs, curves, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def check_archive(u, archive, expected, feedback):
    manifest = archive.manifest
    assert tuple(sorted(manifest['worlds'])) == expected
    options, settings = manifest['config'], manifest['settings']
    assert options['arms'] == ['kblend']
    if feedback == 'recent':
        assert options['feedback'] == 'recent' and settings['feedback'] == fb.settings('recent')
    else:
        assert 'feedback' not in options and 'feedback' not in settings
    assert settings['thresholds'] == dict(warm_accuracy=report.BASE_ACC, warm_risk=report.WARM_R,
        protection_margin=report.PROTECTION_MARGIN, tail_accuracy=report.TAIL_ACC, tail_risk=report.TAIL_R,
        streak=report.STREAK, mix_grid=list(report.MIX_GRID), review_grid=list(report.REVIEW_GRID), target_entropy=report.ENTROPY)
    assert u.read(archive.file('settings.json')) == settings and settings['options'] == options
    assert u.read(archive.file('inputs.json')) == manifest['inputs']
    assert u.sha(archive.file('access.json')) == manifest['access_sha256']
    for name, digest in manifest['sources'].items():
        archive.file('src/' + name)
        assert archive.used['src/' + name] == digest


def guard_reference(u, tag, expected, worlds, recent, upstream):
    name = drift.GUARD_ONLY[tag]
    guard = base.AnalysisArchive(u, name)
    check_archive(u, guard, expected, 'none')
    options = guard.manifest['config']
    reference = recent.manifest['config']
    matched = ('source', 'label', 'operation', 'init', 'write', 'lr', 'gate_lr', 'v_lr')
    assert options['name'] == name and all(options[key] == reference[key] for key in matched)
    assert options['worlds'] == guard.manifest['worlds']
    assert guard.manifest['settings']['source_config'] == recent.manifest['settings']['source_config']
    for role in ('source', 'dataset'):
        reader = upstream[role]
        binding = guard.manifest['inputs'][role]
        assert (binding['path'], binding['sha256']) == (str(reader.path), reader.sha)
        assert all(reader.manifest['files'][member] == digest for member, digest in binding['files'].items())
    rows = {}
    for row in qc.side.csv_rows(guard.file('runs.csv')):
        world = int(row['world'])
        if world in worlds and row['arm'] == 'kblend' and row['inference'] == 'hard':
            assert world not in rows
            rows[world] = row
    assert rows.keys() == set(worlds)
    return guard, rows


def q65_reference(u, tag, worlds, upstream):
    root = u.ROOT / 'analysis' / Q65[tag]
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_qk_online' and manifest['settings']['alpha'] == ALPHAS['event']
    assert manifest['settings']['options']['archive'] == tag
    for role, reader in upstream.items():
        binding = manifest['inputs'][role]
        assert (binding['path'], binding['sha256']) == (str(reader.path), reader.sha)
        assert all(reader.manifest['files'][name] == sha for name, sha in binding['files'].items())
    files = {name: manifest['files'][name] for name in ('runs.csv', 'settings.json', 'access.json')}
    u.check_files(root, files)
    assert u.read(root / 'settings.json') == manifest['settings']
    assert files['access.json'] == manifest['access_sha256'] and u.sha(path) == digest
    rows = {world: {} for world in worlds}
    for row in qc.side.csv_rows(root / 'runs.csv'):
        world, key = int(row['world']), (row['policy'], row['inference'])
        if world in rows and key[0] in ('unedited', 'gate'):
            assert key not in rows[world]
            rows[world][key] = row
    assert all(block.keys() == {(p, r) for p in ('unedited', 'gate') for r in READS} for block in rows.values())
    return dict(path=str(path), sha256=digest, files=files), rows


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name not in (args.archive, drift.GUARD_ONLY[args.archive], Q65[args.archive])
    assert args.workers > 0 and len(set(args.arms)) == len(args.arms)
    assert not args.verify_q65 or 'recent' in args.arms
    assert FIRST_PROBE == 97
    expected = replay.validate_worlds(args.archive, args.worlds)
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, setup, records, items, _, primary, access = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    check_archive(u, archive, expected, 'recent')
    reference, recent_rows = replay.read_curves(archive, args.worlds, primary)
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    pins = tuple(reader.sha for reader in upstream.values())
    guard, guard_rows = (guard_reference(u, args.archive, expected, args.worlds, archive, upstream)
                         if 'none' in args.arms else (None, dict.fromkeys(args.worlds)))
    q65, q65_rows = (q65_reference(u, args.archive, args.worlds, upstream)
                     if args.verify_q65 else (None, dict.fromkeys(args.worlds)))
    for world in args.worlds:
        original = recent_rows[world]['hard']
        if guard is not None:
            replay.match_csv(guard_rows[world], {key: original[key] for key in (*IDENTITY_FIELDS, 'arm', 'init', 'train_read', 'write', 'fork_sha256')})
        if q65 is not None:
            for (policy, read), row in q65_rows[world].items():
                original_read = recent_rows[world][read]
                replay.match_csv(row, {key: original_read[key] for key in (*IDENTITY_FIELDS, 'fork_sha256')})
                assert row['archive'] == args.archive
    r = replay.r
    modules = (*qc.source_modules(u, util), sys.modules[__name__], online, drift, smooth, replay, r, r.cache,
               r.credit, r.credit.s, r.profile, base, base.dose, sys.modules['syn_report'])
    paths, hashes = base.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    deterministic=True, torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                    primary=PRIMARY, reads=READS, deployments=DEPLOYMENTS, source_config=setup,
                    archived_config=archive.manifest['config'], archived_settings=archive.manifest['settings'],
                    manifest_sha256=dict(zip(upstream, pins, strict=True)), alphas=ALPHAS, tensors=ROUTER,
                    stages=dict(warm=data.WARM, joint=qr.JOINT, final=data.STEPS), margin=MARGIN, first_probe=FIRST_PROBE,
                    feedback='After the common 96-update mix prefix, margin selects observed channel mistakes with first-gate probability gap at most .20. Shifted rotates its own mask by one over wrong rows. All selects every mistake. None selects no probes. Recent retains the archived rule. Review has no probes.',
                    clock='Initialize from the verified fork. Interpolate post-step FP32 A, B and gate head once per increment of condition Adam. Deploy using current live non-router weights. Q65 parity is checked up to the first skipped write.',
                    costs='Use archived warm and prior work plus each strategy’s measured update seconds and the selected deployment’s EMA initialization and lerps through the inclusive cutoff. Recent archive clocks are references. Exclude scoring, logging, hashing, scratch copies and I/O. Probe MACs count the paid four-branch reads.',
                    curves='Save only hard rows. Acceptance and sustained metrics use the original scheduled panels for each read independently.')
    u.save(out / 'settings.json', settings)
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, (out / 'curves.csv').open('x', newline='') as handle, \
            ProcessPoolExecutor(max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
                                initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, args.archive, pins, setup, records[w], items[w], recent_rows[w],
                            reference[w], args.arms, guard_rows[w], q65_rows[w]): w for w in args.worlds}
        writer = None
        for job in as_completed(jobs):
            world = jobs[job]
            rows, curves, bindings = job.result()
            assert len(rows) == len(args.arms) * len(DEPLOYMENTS) * len(READS) and all(row['world'] == world for row in rows)
            for role, binding in bindings.items():
                parent = upstream[role]
                assert (binding['path'], binding['sha256']) == (str(parent.path), parent.sha)
                for name, digest in binding['files'].items():
                    assert parent.manifest['files'][name] == digest
                    if role != 'analysis':
                        assert archive.manifest['inputs'][role]['files'][name] == digest
                    parent.used[name] = digest
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
                writer.writeheader()
            writer.writerows(curves)
            handle.flush()
            completed[world] = rows
            progress.write(json.dumps(dict(world=world, utc=qr.utc_now(), status='complete')) + '\n')
    report.write_csv(out / 'runs.csv', [row for world in args.worlds for row in completed[world]])
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    if guard is not None:
        inputs['guard_reference'] = guard.finish()
    if q65 is not None:
        path = u.ROOT / 'analysis' / Q65[args.archive] / 'manifest.json'
        u.check_files(path.parent, q65['files'])
        assert u.sha(path) == q65['sha256']
        inputs['q65_reference'] = q65
    u.save(out / 'inputs.json', inputs)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_qk_clock_gate', inputs=inputs, settings=settings, sources=hashes, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=replay.ARCHIVE_WORLDS, required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--arms', nargs='+', choices=STRATEGIES, required=True)
    parser.add_argument('--verify-q65', action='store_true')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
