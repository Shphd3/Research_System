"""Average learned router weights at joint, using only pre-update parameters."""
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

import qk_consolidate as replay


base, data, qr, ar, report = replay.base, replay.data, replay.qr, replay.ar, replay.report
qc, fb = replay.qc, replay.fb
READS = replay.READS
HEAD = ('gate.head.weight', 'gate.head.bias')
ROUTER = ('A', 'B', *HEAD)
WINDOWS = {'mean_all': (97, 384, ROUTER), 'mean_head': (97, 384, HEAD),
           'last96': (289, 384, ROUTER), 'lag48': (337, 337, ROUTER)}
POLICIES = ('unedited', *WINDOWS)
PRIMARY = ('mean_all', 'hard')


def router_parameters(model):
    return dict(zip(ROUTER, (model.A, model.B, model.gate.head.weight, model.gate.head.bias), strict=True))


class Smoothing:
    """Store one accumulator or snapshot per policy, observing parameters alone."""

    def __init__(self):
        self.buffers = {policy: {} for policy in WINDOWS}
        self.counts = dict.fromkeys(WINDOWS, 0)
        self.seconds = {policy: [] for policy in WINDOWS}

    @torch.no_grad()
    def observe(self, model, mix_step):
        for policy, (first, last, names) in WINDOWS.items():
            if first <= mix_step <= last:
                started = perf_counter()
                params = router_parameters(model)
                buffer = self.buffers[policy]
                if policy == 'lag48':
                    buffer.update({name: params[name].detach().clone() for name in names})
                else:
                    if not buffer:
                        buffer.update({name: torch.zeros_like(params[name], dtype=torch.float64) for name in names})
                    for name in names:
                        buffer[name].add_(params[name])
                self.counts[policy] += 1
                self.seconds[policy].append((mix_step, perf_counter() - started))

    @torch.no_grad()
    def finalize(self, model):
        plans = {'unedited': {}}
        audit = {'unedited': dict(observations=0, observation_seconds=0., finalization_seconds=0.,
                                  buffer_bytes=0, scalar_additions=0)}
        for policy, (first, last, _) in WINDOWS.items():
            started = perf_counter()
            params = router_parameters(model)
            buffer = self.buffers[policy]
            count = self.counts[policy]
            assert count == last - first + 1
            plans[policy] = (dict(buffer) if policy == 'lag48' else
                             {name: (value / count).to(params[name]) for name, value in buffer.items()})
            seconds = perf_counter() - started
            audit[policy] = dict(observations=count, observation_seconds=self.seconds_through(policy, data.MIX),
                                 finalization_seconds=seconds,
                                 buffer_bytes=sum(t.numel() * t.element_size() for t in buffer.values()),
                                 scalar_additions=0 if policy == 'lag48' else count * sum(t.numel() for t in buffer.values()))
        return plans, audit

    def seconds_through(self, policy, k):
        if policy == 'unedited':
            return 0.
        return sum(seconds for step, seconds in self.seconds[policy] if step <= k)


@torch.no_grad()
def install(model, plan):
    params = router_parameters(model)
    for name, value in plan.items():
        params[name].copy_(value)


def router_snapshot(model):
    return {name: value.detach().clone() for name, value in router_parameters(model).items()}


def tensor_hash(digest, tensors):
    return digest(*(tensors[name].detach().numpy() for name in sorted(tensors)))


@torch.no_grad()
def routes(model):
    features = (model.A[:, None] * model.B[None]).flatten(0, 1)
    return model.gate(features).log_softmax(-1).argmax(-1)


def route_audit(before, after, seen):
    changed = before.ne(after)
    return dict(before_counts=before.bincount(minlength=4).tolist(),
                after_counts=after.bincount(minlength=4).tolist(),
                changed_seen=int((changed & seen).sum()), changed_unsupported=int((changed & ~seen).sum()),
                changed_ids=changed.nonzero(as_tuple=True)[0].tolist())


def world_run(out, tag, pins, setup, record, item, joint_points, saved_runs, saved_curves):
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
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    assert stream == cfg['stream_sha256'] == record['stream_sha256']
    fork, _ = base.st.load_fork(source, cfg, training)
    warm = qc.c.warm_head(source, cfg)
    assert {key: value for key, value in fork.spec.items() if key != 'write'} == ar.agg.SPEC
    torch.manual_seed(config['seed'])
    model, adam = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    assert qr.weights_hash(model) == config['fork_sha256']
    options = archive.manifest['config']
    schedule = ar.update_schedule(cfg, *(options[key] for key in ('lr', 'gate_lr', 'v_lr')))
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    base_mac = ar.forward_mac(model, 'channels', diagnostic=False)
    history = fb.RecentFeedback('recent', 'cpu', probe_mac)
    trace = qc.side.csv_rows(archive.file(folder + '/updates.csv'))
    original, probes, credits, macs = qc.probe_ledger(trace, 'recent', probe_mac)
    qc.check_adam(trace, credits)
    smoother = Smoothing()
    snapshots = {data.WARM: deepcopy(model.state_dict())}
    mix_seconds = []
    for i, step in enumerate(replay.MIX_STEPS):
        smoother.observe(model, step - data.WARM)
        row, seconds, _ = replay.update(model, adam, history, training[:2], step, schedule[i])
        replay.match_csv(trace[i], row)
        mix_seconds.append(seconds)
        if step < qr.JOINT and ar.evaluation_panels(step):
            snapshots[step] = deepcopy(model.state_dict())
    plans, accounting = smoother.finalize(model)

    # The loader evaluates held panels, so finalize every policy before calling it.
    joint, joint_adam, _, _, _, joint_file_sha = base.load_joint(
        archive, source, dataset, setup, record, item, joint_points, saved_runs['channels'])
    replay.same(model.state_dict(), joint.state_dict())
    replay.same(adam.state_dict(), joint_adam.state_dict())
    assert qr.weights_hash(model) == saved_runs['channels']['joint_sha256']
    final_file = folder + '/final.pt'
    final = torch.load(archive.file(final_file), map_location='cpu', weights_only=True)
    assert final['config'] == config and final['step'] == final['data_cursor'] == data.STEPS
    assert final['tokens'] == data.STEPS * data.BATCH
    assert final['weights_sha256'] == saved_runs['channels']['final_sha256']
    raw = qc.c.raw_arm(source, record, None, setup, dataset, item, stream, u)
    assert raw['cfg'] == cfg

    prior_points, prior_hits = ({read: {} for read in READS} for _ in range(2))
    for step, weights in snapshots.items():
        joint.load_state_dict(weights, strict=True)
        replay.score_step(joint, panels, step, prior_points, prior_hits, reference=saved_curves)
    del joint, joint_adam, snapshots
    assert all(prior_points[read].keys() == {key for key in saved_curves[read] if key[0] < qr.JOINT} for read in READS)
    clocks = dict(warm_seconds=float(raw['seconds'][:data.WARM].sum()), prior_seconds=raw['prior'][3],
                  original_mix_seconds=float(original[:data.MIX].sum()),
                  original_review_seconds=float(original[data.MIX:].sum()), replay_mix_seconds=sum(mix_seconds))
    dest = out / f'w{world}'
    dest.mkdir()
    seen = history.exposures.gt(0)
    before = routes(model)
    runs, curves, reviews, audits = [], [], {}, {}
    joint_adam_sha = tensor_hash(u.digest, adam.state_dict())
    for policy in POLICIES:
        arm, state, recent = deepcopy(model), deepcopy(adam), deepcopy(history)
        install_seconds = 0.
        if policy != 'unedited':
            started = perf_counter()
            install(arm, plans[policy])
            install_seconds = perf_counter() - started
        for name, value in model.state_dict().items():
            if name not in ROUTER:
                replay.same(arm.state_dict()[name], value)
        replay.same(state.state_dict(), adam.state_dict())
        joint_router = router_snapshot(arm)
        joint_hash = qr.weights_hash(arm)
        exact = joint_hash == saved_runs['channels']['joint_sha256']
        assert policy != 'unedited' or exact
        reference = saved_curves if exact else None
        route_changes = route_audit(before, routes(arm), seen)
        points = {read: prior_points[read].copy() for read in READS}
        correct = {read: prior_hits[read].copy() for read in READS}
        replay.score_step(arm, panels, qr.JOINT, points, correct, reference=reference)
        review = []
        for step in replay.REVIEW_STEPS:
            i = step - data.WARM - 1
            row, seconds, _ = replay.update(arm, state, recent, training[:2], step, schedule[i])
            assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
            if exact:
                replay.match_csv(trace[i], row)
            review.append(dict(row, seconds=seconds, original_seconds=float(original[i])))
            replay.score_step(arm, panels, step, points, correct, reference=reference)
        reviews[policy] = review
        replay.same(recent.exposures, history.exposures)
        replay.same(recent.recent_bits, history.recent_bits)
        final_hash = qr.weights_hash(arm)
        if exact:
            replay.same(arm.state_dict(), final['model'])
            replay.same(state.state_dict(), final['optimizer'])
            assert final_hash == final['weights_sha256']
            assert qr.weights_hash(arm, canonical=True) == final['canonical_sha256']
        if policy == 'unedited':
            final_before = routes(arm)
        final_router = router_snapshot(arm)
        stamps = dict(joint_sha256=joint_hash, final_sha256=final_hash, joint_adam_sha256=joint_adam_sha,
                      final_adam_sha256=tensor_hash(u.digest, state.state_dict()),
                      joint_router_sha256=tensor_hash(u.digest, joint_router),
                      final_router_sha256=tensor_hash(u.digest, final_router))
        path = dest / f'{policy}.pt'
        torch.save(dict(joint=joint_router, final=final_router, **stamps), path)
        budget = dict(accounting[policy], installation_seconds=install_seconds, extra_training_matrix_mac=0)
        audits[policy] = dict(**stamps, **budget, checkpoint_sha256=u.sha(path),
                              installed_tensors=list(plans[policy]), joint_routes=route_changes,
                              final_routes=route_audit(final_before, routes(arm), seen))
        review_seconds = sum(row['seconds'] for row in review)
        setup_seconds = budget['finalization_seconds'] + install_seconds
        common_seconds = clocks['warm_seconds'] + clocks['prior_seconds']
        full_clock = common_seconds + clocks['original_mix_seconds'] + budget['observation_seconds'] + setup_seconds + review_seconds
        for read in READS:
            assert points[read].keys() == saved_curves[read].keys()
            quality = ar.acceptance(points[read], correct[read])
            quality = {key: value.item() if isinstance(value, np.generic) else value for key, value in quality.items()}
            if exact:
                replay.match_csv(saved_runs[read], quality)
            k = quality['restricted_k']
            at_k = smoother.seconds_through(policy, k)
            setup_at_k = setup_seconds if k == data.MIX else 0.
            key = dict(**identity, arm='kblend', policy=policy, inference=read, primary=(policy, read) == PRIMARY)
            runs.append(dict(**key, **quality, **clocks, **stamps, **budget, fork_sha256=config['fork_sha256'],
                             exact_archive_model=exact, review_seconds=review_seconds, observation_seconds_at_k=at_k,
                             installation_and_finalization_seconds_at_k=setup_at_k, seconds_full=full_clock,
                             seconds_at_k=common_seconds + float(original[:k].sum()) + at_k + setup_at_k,
                             probes_at_k=int(probes[:k].sum()), probes_full=int(probes.sum()),
                             credits_at_k=int(credits[:k].sum()), credits_full=int(credits.sum()),
                             probe_forward_mac_at_k=int(macs[:k].sum()), probe_forward_mac_full=int(macs.sum()),
                             mix_forward_mac=data.MIX * data.BATCH * base_mac + int(macs.sum()),
                             review_forward_mac=data.REVIEW * data.BATCH * base_mac,
                             forward_mac=ar.forward_mac(arm, read, diagnostic=True)))
            curves.extend(dict(**key, step=step, tokens=step * data.BATCH, panel=panel, e=e, **value)
                          for (step, panel, e), value in sorted(points[read].items()))
    u.save(dest / 'evidence.json', dict(runs=runs, reviews=reviews, policies=audits,
           mix=dict(**clocks, replay_update_seconds=mix_seconds, original_update_seconds=original[:data.MIX].tolist(),
                    observation_seconds_by_mix_step=smoother.seconds, joint_file_sha256=joint_file_sha,
                    final_file_sha256=archive.used[final_file], joint_adam_sha256=joint_adam_sha,
                    seen_count=int(seen.sum()), unsupported_count=int((~seen).sum()))))
    return runs, curves, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive and args.workers > 0
    expected_worlds = replay.validate_worlds(args.archive, args.worlds)
    assert data.MIX == 384
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, setup, records, items, points, primary, access = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    manifest = archive.manifest
    assert tuple(sorted(manifest['worlds'])) == expected_worlds
    options, archived_settings = manifest['config'], manifest['settings']
    assert options['arms'] == ['kblend'] and options['feedback'] == 'recent'
    assert archived_settings['feedback'] == fb.settings('recent')
    assert archived_settings['thresholds'] == dict(warm_accuracy=report.BASE_ACC, warm_risk=report.WARM_R,
        protection_margin=report.PROTECTION_MARGIN, tail_accuracy=report.TAIL_ACC, tail_risk=report.TAIL_R,
        streak=report.STREAK, mix_grid=list(report.MIX_GRID), review_grid=list(report.REVIEW_GRID), target_entropy=report.ENTROPY)
    assert u.sha(archive.file('access.json')) == manifest['access_sha256']
    for name, digest in manifest['sources'].items():
        archive.file('src/' + name)
        assert archive.used['src/' + name] == digest
    saved_curves, saved_runs = replay.read_curves(archive, args.worlds, primary)
    r = replay.r
    modules = (*qc.source_modules(u, util), sys.modules[__name__], replay, r, r.cache, r.credit, r.credit.s,
               r.profile, base, base.dose, sys.modules['syn_report'])
    paths, hashes = base.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    pins = archive.sha, source.sha, dataset.sha
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    python=sys.version, torch=str(torch.__version__), numpy=np.__version__, deterministic=True,
                    policies=POLICIES, primary=PRIMARY, windows=WINDOWS, reads=READS, source_config=setup,
                    archived_config=options, archived_settings=archived_settings,
                    manifest_sha256=dict(zip(upstream, pins, strict=True)),
                    stages=dict(warm=data.WARM, joint=qr.JOINT, final=data.STEPS),
                    observation='Inclusive one-based pre-update mix windows. Each observer receives router parameters and the step number. Means accumulate in FP64 and convert at joint. Lag keeps the native snapshot after update 336.',
                    review='Install once at joint. Inherit the joint Adam and recent feedback state and replay the original review schedule. Score both reads under the archived evaluation schedule and acceptance rule.',
                    accounting='Use archived warm, prior and mix clocks, per-policy observed smoothing time, finalization and installation, and measured review updates. Charge observation through restricted k inclusively and charge finalization and installation at the mix endpoint. Record mix replay separately. Buffer bytes count retained policy tensors. Exclude scoring, audit, cloning and I/O.',
                    route_diagnostic='Enumerate visible pairs only for posthoc gate argmax comparison. Seen means a positive inherited mix exposure. Pair IDs are in row-major A by B order.',
                    curve_order='World completion order, then fixed policy, read and evaluation key order.')
    u.save(out / 'settings.json', settings)
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1, encoding='utf-8') as progress, \
            (out / 'curves.csv').open('x', newline='') as curve_file, ProcessPoolExecutor(
                max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
                initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, args.archive, pins, setup, records[w], items[w], points[w],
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
    u.seal(out, dict(kind='v5_qk_smooth', inputs=inputs, settings=settings, sources=hashes, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=replay.ARCHIVE_WORLDS, required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=3)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
