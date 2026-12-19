"""Replay guarded feedback once and evaluate causal post-update EMA deployments."""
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

import qk_smooth as smooth


replay = smooth.replay
base, data, qr, ar, report = smooth.base, smooth.data, smooth.qr, smooth.ar, smooth.report
qc, fb, READS = smooth.qc, smooth.fb, smooth.READS
ALPHA = .1
GROUPS = {'router': smooth.ROUTER, 'key': ('K',), 'value': ('V',)}
POLICIES = {'unedited': (), 'gate': ('router',), 'key': ('key',),
            'gate_key': ('router', 'key'), 'value': ('value',)}
PRIMARY = ('gate_key', 'hard')


def tensor_names(policy):
    return tuple(name for group in POLICIES[policy] for name in GROUPS[group])


class Shadow:
    """Maintain one detached Float32 copy of each smoothed tensor."""

    def __init__(self, model):
        self.live = dict(model.named_parameters())
        self.tensors, self.init_seconds, self.seconds = {}, {}, []
        for group, names in GROUPS.items():
            started = perf_counter()
            for name in names:
                value = self.live[name]
                assert value.dtype == torch.float32
                self.tensors[name] = value.detach().clone()
            self.init_seconds[group] = perf_counter() - started
        self.step = data.WARM

    @torch.no_grad()
    def advance(self, step):
        assert step == self.step + 1 and step <= data.STEPS
        elapsed = {}
        for group, names in GROUPS.items():
            started = perf_counter()
            for name in names:
                self.tensors[name].lerp_(self.live[name], ALPHA)
            elapsed[group] = perf_counter() - started
        self.seconds.append(elapsed)
        self.step = step
        return elapsed

    @torch.no_grad()
    def deploy(self, scratch, model, policy):
        """Copy the current live state and overlay only the selected shadow tensors."""
        scratch.load_state_dict(model.state_dict(), strict=True)
        for name in tensor_names(policy):
            scratch.get_parameter(name).copy_(self.tensors[name])

    def budget(self, policy):
        names = tensor_names(policy)
        entries = sum(self.tensors[name].numel() for name in names)
        return dict(ema_tensors=len(names), ema_entries=entries,
                    shadow_bytes=sum(self.tensors[name].numel() * self.tensors[name].element_size() for name in names),
                    ema_updates=len(self.seconds) if names else 0)


def costs(policy, k, base_mac, warm_mac, warm_seconds, prior, archived_seconds, trace, shadow):
    aux_targets, aux_forward, aux_train, aux_seconds = prior
    active = POLICIES[policy]
    result = dict(warm_seconds=warm_seconds, prior_seconds=aux_seconds, warm_forward_mac=warm_mac,
                  aux_targets=aux_targets, aux_forward_mac=aux_forward, aux_train_matmul_mac=aux_train,
                  train_forward_mac_per_example=base_mac, **shadow.budget(policy))
    for suffix, stop in (('at_k', k), ('mix', data.MIX), ('full', len(trace))):
        rows = trace[:stop]
        clocks = {group: (shadow.init_seconds[group] + sum(row[group] for row in shadow.seconds[:stop]))
                  if group in active else 0. for group in GROUPS}
        ema = sum(clocks.values())
        live = sum(row['replay_seconds'] for row in rows)
        base_forward = stop * data.BATCH * base_mac
        probes = sum(row['probed'] for row in rows)
        credits = sum(row['recoverable'] for row in rows)
        probe_mac = sum(row['extra_forward_mac'] for row in rows)
        examples = (data.WARM + stop) * data.BATCH
        ledger = dict(seconds=warm_seconds + aux_seconds + live + ema,
                      archive_seconds=warm_seconds + aux_seconds + float(archived_seconds[:stop].sum()),
                      replay_update_seconds=live, ema_seconds=ema, probes=probes, credits=credits,
                      observed_examples=examples, total_supervision_events=examples + aux_targets + credits,
                      base_forward_mac=base_forward, probe_forward_mac=probe_mac,
                      forward_mac=warm_mac + aux_forward + base_forward + probe_mac,
                      **{f'{group}_ema_seconds': value for group, value in clocks.items()})
        result.update({f'{name}_{suffix}': value for name, value in ledger.items()})
    result['review_seconds'] = result['replay_update_seconds_full'] - result['replay_update_seconds_mix']
    result['mix_forward_mac'] = result['base_forward_mac_mix'] + result['probe_forward_mac_mix']
    result['review_forward_mac'] = data.REVIEW * data.BATCH * base_mac
    return result


def sustained(points, quality):
    """Use the original old-seen grid for retrospective rare-pass checks."""
    def passes(step):
        rows = (points[step, 'old_seen', e] for e in (1, 2, 3))
        return all(row['accuracy'] >= report.TAIL_ACC and row['risk'] <= report.TAIL_R for row in rows)

    mix = [passes(data.WARM + k) for k in report.MIX_GRID]
    review = [passes(step) for step in report.REVIEW_GRID]
    start = max((i + 1 for i, passed in enumerate(mix) if not passed), default=0)
    terminal = bool(quality['gate_mix'] and len(mix) - start >= report.STREAK)
    retained = bool(terminal and quality['gate_post'] and all(review))
    k = report.MIX_GRID[start + report.STREAK - 1] if terminal else data.MIX
    return dict(stable_first=bool(quality['strict'] and all(passed for step, passed in zip(report.MIX_GRID, mix, strict=True)
                                                           if step >= quality['confirm_k']) and all(review)),
                terminal_mix=terminal, terminal_mix_k=k, terminal_review=retained,
                terminal_review_k=k if retained else data.MIX)


@torch.no_grad()
def hard_assignments(model, panel):
    _, logits, _, pick = ar.agg._read(model, panel['x'].flatten(0, 1), 'hard', 'k', 'native')
    observed = panel['y']
    return pick.numpy().reshape(observed.shape), logits.argmax(-1).numpy().reshape(observed.shape) == observed


def assess(model, scratch, shadow, panels, step, points, hits, reference, identity, diagnostics):
    scheduled = ar.evaluation_panels(step)
    if not scheduled:
        return
    live = hard_assignments(model, panels['old_seen'])
    for policy in POLICIES:
        shadow.deploy(scratch, model, policy)
        expect = reference if policy == 'unedited' or step == data.WARM else None
        replay.score_step(scratch, panels, step, points[policy], hits[policy], reference=expect)
        if policy == 'unedited':
            picked, correct = live
        else:
            picked, correct = hard_assignments(scratch, panels['old_seen'])
        live_pick, live_correct = live
        for e in range(len(picked)):
            diagnostics.append(dict(**identity, step=step, tokens=step * data.BATCH, panel='old_seen', policy=policy,
                                    inference='hard', e=e, n=len(picked[e]),
                                    changed_top1=int((picked[e] != live_pick[e]).sum()),
                                    correct_to_wrong=int((live_correct[e] & ~correct[e]).sum()),
                                    wrong_to_correct=int((~live_correct[e] & correct[e]).sum())))


def save_endpoint(u, dest, archive, folder, name, config, model, adam, scratch, shadow, saved_runs):
    member = f'{folder}/{name}.pt'
    path = archive.file(member)
    archived = torch.load(path, map_location='cpu', weights_only=True)
    step = shadow.step
    assert archived['config'] == config and archived['step'] == archived['data_cursor'] == step
    assert archived['tokens'] == step * data.BATCH
    replay.same(model.state_dict(), archived['model'])
    replay.same(adam.state_dict(), archived['optimizer'])
    live_hash = qr.weights_hash(model)
    assert live_hash == archived['weights_sha256'] == saved_runs['channels'][f'{name}_sha256']
    assert qr.weights_hash(model, canonical=True) == archived['canonical_sha256']
    live = dict(member=member, path=str(path), file_sha256=archive.used[member], weights_sha256=live_hash,
                archive_manifest_sha256=archive.sha, adam_sha256=smooth.tensor_hash(u.digest, adam.state_dict()))
    policies = {}
    for policy in POLICIES:
        shadow.deploy(scratch, model, policy)
        tensors = {key: shadow.tensors[key] for key in tensor_names(policy)}
        policies[policy] = dict(weights_sha256=qr.weights_hash(scratch), tensors=list(tensors),
                                overlay_sha256=smooth.tensor_hash(u.digest, tensors) if tensors else None)
    assert policies['unedited']['weights_sha256'] == live_hash
    output = dest / f'{name}_shadow.pt'
    torch.save(dict(step=step, ema_updates=len(shadow.seconds), live=live, policies=policies,
                    shadow=shadow.tensors, shadow_sha256=smooth.tensor_hash(u.digest, shadow.tensors)), output)
    return dict(step=step, live=live, policies=policies, shadow_file_sha256=u.sha(output))


def world_run(out, tag, pins, setup, record, item, saved_runs, saved_curves):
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
    replay.match_csv(saved_runs['channels'], identity)
    raw = qc.c.raw_arm(source, record, None, setup, dataset, item, stream, u)
    assert raw['cfg'] == cfg
    fork, _ = base.st.load_fork(source, cfg, training)
    warm = qc.c.warm_head(source, cfg)
    warm_path = cfg['warm_checkpoint']
    saved_warm = torch.load(source.file(warm_path), map_location='cpu', weights_only=True)
    assert saved_warm['step'] == saved_warm['data_cursor'] == data.WARM
    replay.same(warm.state_dict(), saved_warm['model'])
    assert qr.weights_hash(warm) == saved_warm['weights_sha256']
    assert qr.weights_hash(warm, canonical=True) == saved_warm['canonical_sha256'] == cfg['warm_sha256'] == record['warm_sha256']
    warm_adam = qr.core.AdamState(warm)
    warm_adam.load_state_dict(saved_warm['optimizer'], strict=True)
    replay.same(warm_adam.state_dict(), saved_warm['optimizer'])
    warm_reference = dict(member=warm_path, file_sha256=source.used[warm_path],
                          adam_sha256=smooth.tensor_hash(u.digest, warm_adam.state_dict()))
    assert {key: value for key, value in fork.spec.items() if key != 'write'} == ar.agg.SPEC
    assert config['source_fork_sha256'] == cfg['fork_weight_sha256'] == qr.weights_hash(fork)
    torch.manual_seed(config['seed'])
    model, adam = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    fork_hash = qr.weights_hash(model)
    assert fork_hash == config['fork_sha256'] == saved_runs['channels']['fork_sha256']
    replay.same(adam.state_dict(), ar.agg.AdamState(model, parts='k').state_dict())
    options = archive.manifest['config']
    schedule = ar.update_schedule(cfg, *(options[key] for key in ('lr', 'gate_lr', 'v_lr')))
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    base_mac = ar.forward_mac(model, 'channels', diagnostic=False)
    feedback = fb.RecentFeedback('recent', 'cpu', probe_mac)
    original = qc.side.csv_rows(archive.file(folder + '/updates.csv'))
    seconds, _, credits, _ = qc.probe_ledger(original, 'recent', probe_mac)
    qc.check_adam(original, credits)
    warm_mac = data.WARM * data.BATCH * warm.budget()['forward_mac_per_example']
    warm_seconds = float(raw['seconds'][:data.WARM].sum())
    dest = out / f'w{world}'
    dest.mkdir()
    shadow, scratch = Shadow(model), deepcopy(model)
    points, hits = ({policy: {read: {} for read in READS} for policy in POLICIES} for _ in range(2))
    trace, diagnostics, endpoints = [], [], {}
    label = dict(**identity, archive=tag, arm='kblend', init='identity', train_read='channels',
                 write='guard', fork_sha256=fork_hash)
    assess(model, scratch, shadow, panels, data.WARM, points, hits, saved_curves, label, diagnostics)
    train = training[:2]
    for i, (step, rates) in enumerate(zip((*replay.MIX_STEPS, *replay.REVIEW_STEPS), schedule, strict=True)):
        row, elapsed, _ = replay.update(model, adam, feedback, train, step, rates)
        ema = shadow.advance(step)
        replay.match_csv(original[i], row)
        trace.append(dict(row, replay_seconds=elapsed, archived_seconds=float(seconds[i]),
                          **{f'{group}_ema_seconds': value for group, value in ema.items()}))
        assess(model, scratch, shadow, panels, step, points, hits, saved_curves, label, diagnostics)
        if step in ar.ENDPOINTS:
            name = ar.ENDPOINTS[step]
            endpoints[name] = save_endpoint(u, dest, archive, folder, name, config, model, adam, scratch, shadow, saved_runs)
    assert shadow.step == data.STEPS and len(shadow.seconds) == data.MIX + data.REVIEW
    report.write_csv(dest / 'updates.csv', trace)
    report.write_csv(dest / 'hard_changes.csv', diagnostics)
    u.save(dest / 'evidence.json', dict(identity=label, warm=warm_reference, endpoints=endpoints,
                                      initialization_seconds=shadow.init_seconds, feedback_counter_bytes=feedback.counter_bytes))
    runs, curves = [], []
    for policy in POLICIES:
        stamps = {}
        for name, endpoint in endpoints.items():
            stamp = endpoint['policies'][policy]
            stamps.update({f'{name}_sha256': stamp['weights_sha256'], f'{name}_overlay_sha256': stamp['overlay_sha256'],
                           f'{name}_shadow_file_sha256': endpoint['shadow_file_sha256'],
                           f'{name}_live_sha256': endpoint['live']['weights_sha256'],
                           f'{name}_live_file_sha256': endpoint['live']['file_sha256'],
                           f'{name}_adam_sha256': endpoint['live']['adam_sha256']})
        for read in READS:
            scored = points[policy][read]
            assert scored.keys() == saved_curves[read].keys()
            quality = {key: value.item() if isinstance(value, np.generic) else value
                       for key, value in ar.acceptance(scored, hits[policy][read]).items()}
            if policy == 'unedited':
                replay.match_csv(saved_runs[read], quality)
            key = dict(**label, policy=policy, inference=read, primary=(policy, read) == PRIMARY)
            runs.append(dict(**key, **quality, **sustained(scored, quality), **stamps,
                             **costs(policy, quality['restricted_k'], base_mac, warm_mac, warm_seconds,
                                     raw['prior'], seconds, trace, shadow),
                             forward_mac=ar.forward_mac(model, read, diagnostic=True),
                             feedback_counter_bytes=feedback.counter_bytes))
            curves.extend(dict(**key, step=step, tokens=step * data.BATCH, panel=panel, e=e, **value)
                          for (step, panel, e), value in sorted(scored.items()))
    return runs, curves, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive and args.workers > 0
    expected = replay.validate_worlds(args.archive, args.worlds)
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, setup, records, items, _, primary, access = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    manifest = archive.manifest
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    assert tuple(sorted(manifest['worlds'])) == expected
    options, archived = manifest['config'], manifest['settings']
    assert options['arms'] == ['kblend'] and options['feedback'] == 'recent'
    assert archived['feedback'] == fb.settings('recent')
    assert archived['thresholds'] == dict(warm_accuracy=report.BASE_ACC, warm_risk=report.WARM_R,
        protection_margin=report.PROTECTION_MARGIN, tail_accuracy=report.TAIL_ACC, tail_risk=report.TAIL_R,
        streak=report.STREAK, mix_grid=list(report.MIX_GRID), review_grid=list(report.REVIEW_GRID), target_entropy=report.ENTROPY)
    assert u.sha(archive.file('access.json')) == manifest['access_sha256']
    for name, digest in manifest['sources'].items():
        archive.file('src/' + name)
        assert archive.used['src/' + name] == digest
    saved_curves, saved_runs = replay.read_curves(archive, args.worlds, primary)
    r = replay.r
    modules = (*qc.source_modules(u, util), sys.modules[__name__], smooth, replay, r, r.cache, r.credit,
               r.credit.s, r.profile, base, base.dose, sys.modules['syn_report'])
    paths, hashes = base.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    pins = archive.sha, source.sha, dataset.sha
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, deterministic=True,
                    policies=POLICIES, groups=GROUPS, primary=PRIMARY, reads=READS,
                    source_config=setup, archived_config=options, archived_settings=archived,
                    manifest_sha256=dict(zip(upstream, pins, strict=True)),
                    stages=dict(warm=data.WARM, joint=qr.JOINT, final=data.STEPS),
                    alpha=ALPHA, dtype='float32',
                    observation='Initialize exactly from the warm-boundary kblend fork. Apply one lerp per tensor after each live mix and review update. Deploy its current shadow values over the current live checkpoint in scratch.',
                    quality='Apply original acceptance independently. Stable-first additionally requires every old-seen rare check from original confirmation through review to pass. Terminal mix requires common protection and a final mixed rare streak of at least three checks. Terminal review also requires all common and rare review checks to pass. Terminal time is the third check of the final mixed streak or the mix limit for misses.',
                    accounting='Charge archived warm and prior clocks, measured live replay updates, and measured initialization and lerps for the selected groups through the inclusive cutoff. Report archived clocks separately. Evaluation, scratch copies, hashing and I/O are outside the clock and MAC ledger. EMA is pointwise work and adds no forward matrix MACs.',
                    curvature_order='World completion order, then policy, read and evaluation key.',
                    hard_changes='Compare each policy against live hard inference on the same old-seen rows. Count route changes and answer-correctness transitions separately by function.')
    u.save(out / 'settings.json', settings)
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1, encoding='utf-8') as progress, \
            (out / 'curves.csv').open('x', newline='') as curve_file, ProcessPoolExecutor(
                max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
                initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, args.archive, pins, setup, records[w], items[w],
                            saved_runs[w], saved_curves[w]): w for w in args.worlds}
        writer = None
        for job in as_completed(jobs):
            world = jobs[job]
            rows, curves, bindings = job.result()
            assert len(rows) == len(POLICIES) * len(READS) and all(row['world'] == world for row in rows)
            for role, binding in bindings.items():
                parent = upstream[role]
                assert (binding['path'], binding['sha256']) == (str(parent.path), parent.sha)
                for name, digest in binding['files'].items():
                    assert parent.manifest['files'][name] == digest
                    if role != 'analysis':
                        assert manifest['inputs'][role]['files'][name] == digest
                    parent.used[name] = digest
            if writer is None:
                writer = csv.DictWriter(curve_file, fieldnames=list(curves[0]))
                writer.writeheader()
            writer.writerows(curves)
            curve_file.flush()
            completed[world] = rows
            progress.write(json.dumps(dict(world=world, utc=qr.utc_now(), status='complete')) + '\n')
    report.write_csv(out / 'runs.csv', [row for world in args.worlds for row in completed[world]])
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    u.save(out / 'inputs.json', inputs)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_qk_online', inputs=inputs, settings=settings, sources=hashes, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=replay.ARCHIVE_WORLDS, required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
