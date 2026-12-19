"""Trigger guarded K-only teaching on disagreement with a causal router mean."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import json
import multiprocessing as mp
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_smooth as smooth


replay = smooth.replay
base, data, qr, ar, report = smooth.base, smooth.data, smooth.qr, smooth.ar, smooth.report
qc, fb, READS = smooth.qc, smooth.fb, smooth.READS
GUARD_ONLY = {'q58recent': 'q58base', 'q62recent': 'q62base'}
POLICIES = ('drift', 'uncertain', 'cyclic')
PRIMARY = ('drift', 'hard')
FIRST_MEAN = 97
FIRST_PROBE = FIRST_MEAN + 1


class RouterMean:
    """Retain the FP64 sum and count of completed pre-update observations."""

    def __init__(self):
        self.sums = {}
        self.count = 0

    @torch.no_grad()
    def add(self, params):
        if self.count == 0:
            self.sums = {name: value.detach().to(dtype=torch.float64, copy=True) for name, value in params.items()}
        else:
            for name, value in params.items():
                self.sums[name].add_(value)
        self.count += 1

    @property
    def buffer_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.sums.values())

    @torch.no_grad()
    def log_gate(self, x):
        a_table, b_table, weight, bias = ((self.sums[name] / self.count).float() for name in smooth.ROUTER)
        _, _, _, a, b = fb.latent.core.cue_features(x, weight.dtype)
        return F.linear(a_table[a] * b_table[b], weight, bias).log_softmax(-1)


def select_errors(policy, drift, log_gate):
    """Return a mask in the original order of the current batch's mistakes."""
    if policy == 'drift':
        return drift
    if policy == 'cyclic':
        return drift.roll(1)
    top = log_gate.exp().topk(2, dim=-1).values
    order = (top[:, 0] - top[:, 1]).argsort(stable=True)
    chosen = torch.zeros_like(drift)
    chosen[order[:int(drift.sum())]] = True
    return chosen


class DriftFeedback:
    """Supply a probe mask to the original observed-answer feedback step."""

    def __init__(self, model, policy, probe_mac):
        self.policy, self.mode, self.probe_mac = policy, 'rescue', probe_mac
        self.params = smooth.router_parameters(model)
        self.mean = RouterMean()
        self.scores = None
        self.event = None

    def capture_gate(self, module, inputs, output):
        if self.scores is None:
            self.scores = output.detach()

    @torch.no_grad()
    def observe(self, x, correct, mix_step):
        probe = torch.zeros_like(correct)
        if not FIRST_MEAN <= mix_step <= data.MIX:
            return probe
        started = perf_counter()
        assert self.mean.count == mix_step - FIRST_MEAN
        rows = historical = current = correct.new_empty(0, dtype=torch.long)
        drift = correct[:0]
        if mix_step >= FIRST_PROBE:
            rows, = (~correct).nonzero(as_tuple=True)
            if rows.numel():
                live = self.scores[rows].log_softmax(-1)
                current = live.argmax(-1)
                historical = self.mean.log_gate(x[rows]).argmax(-1)
                drift = current.ne(historical)
                probe[rows] = select_errors(self.policy, drift, live)
        observations = self.mean.count
        self.mean.add(self.params)
        seconds = perf_counter() - started
        self.event = dict(mix_step=mix_step, historical_observations=observations,
                          errors=int((~correct).sum()), error_rows=rows.tolist(),
                          historical_winners=historical.tolist(), current_winners=current.tolist(),
                          disagreement_rows=rows[drift].tolist(), disagreements=int(drift.sum()),
                          probe_rows=probe.nonzero(as_tuple=True)[0].tolist(),
                          overlap_with_own_drift=int((probe[rows] & drift).sum()),
                          observer_gate_mac=rows.numel() * self.params['gate.head.weight'].numel(),
                          observer_seconds=seconds)
        return probe

    def update(self, model, adam, train, step, rates):
        self.event = None
        if not FIRST_PROBE <= step - data.WARM <= data.MIX:
            row, seconds, _ = replay.update(model, adam, self, train, step, rates)
            return row, seconds
        started = perf_counter()
        try:
            with model.gate.register_forward_hook(self.capture_gate):
                row, _, _ = replay.update(model, adam, self, train, step, rates)
        finally:
            self.scores = None
        return row, perf_counter() - started


def costs(read, model, k, trace, warm_mac, warm_seconds, prior):
    base_mac = ar.forward_mac(model, 'channels', diagnostic=False)
    aux_targets, aux_forward, aux_train, aux_seconds = prior
    result = dict(warm_seconds=warm_seconds, prior_seconds=aux_seconds,
                  warm_forward_mac=warm_mac, aux_targets=aux_targets, aux_forward_mac=aux_forward,
                  aux_train_matmul_mac=aux_train, train_forward_mac_per_example=base_mac,
                  review_seconds=sum(row['seconds'] for row in trace[data.MIX:]),
                  forward_mac=ar.forward_mac(model, read, diagnostic=True))
    for suffix, stop in (('at_k', k), ('mix', data.MIX), ('full', len(trace))):
        prefix = trace[:stop]
        base_forward = stop * data.BATCH * base_mac
        probe = sum(row['extra_forward_mac'] for row in prefix)
        shadow = sum(row['observer_gate_mac'] for row in prefix)
        credits = sum(row['recoverable'] for row in prefix)
        examples = (data.WARM + stop) * data.BATCH
        result.update({f'{key}_{suffix}': value for key, value in dict(
            seconds=warm_seconds + aux_seconds + sum(row['seconds'] for row in prefix),
            observer_seconds=sum(row['observer_seconds'] for row in prefix),
            probes=sum(row['probed'] for row in prefix), credits=credits,
            observed_examples=examples, total_supervision_events=examples + aux_targets + credits,
            base_forward_mac=base_forward, probe_forward_mac=probe, observer_gate_mac=shadow,
            extra_forward_mac=probe + shadow, forward_mac=warm_mac + aux_forward + base_forward + probe + shadow,
        ).items()})
    result.update(mix_forward_mac=result['base_forward_mac_mix'] + result['extra_forward_mac_mix'],
                  review_forward_mac=data.REVIEW * data.BATCH * base_mac,
                  main_forward_mac=result['base_forward_mac_full'] + result['extra_forward_mac_full'])
    return result


def world_run(out, archive_name, pins, setup, record, item, saved_runs, saved_curves):
    import universal as u

    world = record['world']
    source_tag, dataset_tag = base.ARCHIVES[archive_name]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, archive_name)
    assert (archive.sha, source.sha, dataset.sha) == pins
    reference = dict(archive=archive_name, archive_manifest_sha256=archive.sha,
                     guard_only_reference=GUARD_ONLY[archive_name])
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
    assert qr.weights_hash(warm, canonical=True) == cfg['warm_sha256'] == record['warm_sha256']
    assert {key: value for key, value in fork.spec.items() if key != 'write'} == ar.agg.SPEC
    assert config['source_fork_sha256'] == cfg['fork_weight_sha256'] == qr.weights_hash(fork)
    torch.manual_seed(config['seed'])
    model, adam = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    fork_sha = qr.weights_hash(model)
    assert fork_sha == config['fork_sha256'] == saved_runs['channels']['fork_sha256']
    assert model.gate.kind == 'linear' and not model.gate.split and not model.spec['split']
    options = archive.manifest['config']
    schedule = ar.update_schedule(cfg, *(options[key] for key in ('lr', 'gate_lr', 'v_lr')))
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    original_name = folder + '/updates.csv'
    original_path = archive.file(original_name)
    original = qc.side.csv_rows(original_path)
    original_seconds, original_probes, original_credits, original_macs = qc.probe_ledger(original, 'recent', probe_mac)
    qc.check_adam(original, original_credits)
    train = training[:2]
    del training

    prefix_points, prefix_hits = ({read: {} for read in READS} for _ in range(2))
    replay.score_step(model, panels, data.WARM, prefix_points, prefix_hits)
    prefix = []
    inactive = DriftFeedback(model, 'drift', probe_mac)
    for i, step in enumerate(replay.MIX_STEPS[:FIRST_MEAN - 1]):
        row, seconds = inactive.update(model, adam, train, step, schedule[i])
        replay.match_csv(original[i], row)
        prefix.append(dict(row, seconds=seconds, observer_gate_mac=0, observer_seconds=0.))
        replay.score_step(model, panels, step, prefix_points, prefix_hits)
    prefix_sha = qr.weights_hash(model)
    prefix_adam_sha = smooth.tensor_hash(u.digest, adam.state_dict())
    dest = out / f'w{world}'
    dest.mkdir()
    original_copy = dest / 'recent_updates.csv'
    shutil.copyfile(original_path, original_copy)
    assert u.sha(original_copy) == archive.used[original_name]
    warm_mac = data.WARM * data.BATCH * warm.budget()['forward_mac_per_example']
    warm_seconds = float(raw['seconds'][:data.WARM].sum())
    runs, curves = [], []
    for policy in POLICIES:
        arm, state = deepcopy(model), deepcopy(adam)
        assert qr.weights_hash(arm) == prefix_sha
        assert smooth.tensor_hash(u.digest, state.state_dict()) == prefix_adam_sha
        feedback = DriftFeedback(arm, policy, probe_mac)
        points = {read: prefix_points[read].copy() for read in READS}
        hits = {read: prefix_hits[read].copy() for read in READS}
        trace, events, stamps = list(prefix), [], {}
        checkpoint_config = dict(config, **reference, feedback_policy=policy,
                                 prefix_sha256=prefix_sha, prefix_adam_sha256=prefix_adam_sha)
        policy_dir = dest / policy
        policy_dir.mkdir()
        for i in range(FIRST_MEAN - 1, len(schedule)):
            step = data.WARM + i + 1
            row, seconds = feedback.update(arm, state, train, step, schedule[i])
            event = feedback.event
            observer_mac, observer_seconds = 0, 0.
            if event is not None:
                observer_mac, observer_seconds = event['observer_gate_mac'], event['observer_seconds']
                assert row['probed'] == len(event['probe_rows']) == event['disagreements']
                events.append(dict(event, step=step, recoverable=row['recoverable'],
                                   public_rescued=row['public_rescued'], aux_loss=row['aux_loss'],
                                   teacher_vs_gate_disagreements=row['teacher_vs_gate_disagreements'],
                                   probe_forward_mac=row['extra_forward_mac']))
            if step < data.WARM + FIRST_PROBE or step > qr.JOINT:
                assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == observer_mac == 0
            trace.append(dict(row, seconds=seconds, observer_gate_mac=observer_mac, observer_seconds=observer_seconds))
            replay.score_step(arm, panels, step, points, hits)
            if step in ar.ENDPOINTS:
                endpoint = ar.ENDPOINTS[step]
                assert not arm.gate._forward_hooks and feedback.scores is None
                arm.verify_base(warm)
                replay.same(arm.Q, model.Q)
                replay.same(arm.K[0], model.K[0])
                assert state.qk_steps[0].item() == 0
                path = policy_dir / f'{endpoint}.pt'
                stamps[f'{endpoint}_sha256'] = ar.checkpoint(path, arm, state, checkpoint_config, step)
                stamps[f'{endpoint}_file_sha256'] = u.sha(path)
                stamps[f'{endpoint}_adam_sha256'] = smooth.tensor_hash(u.digest, state.state_dict())
        assert feedback.mean.count == data.MIX - FIRST_MEAN + 1 and len(events) == feedback.mean.count
        assert len(trace) == data.MIX + data.REVIEW
        report.write_csv(policy_dir / 'updates.csv', trace)
        u.save(policy_dir / 'events.json', dict(**reference, recent_updates_sha256=archive.used[original_name],
               first_mean_mix_step=FIRST_MEAN, first_probe_mix_step=FIRST_PROBE,
               prefix_sha256=prefix_sha, prefix_adam_sha256=prefix_adam_sha, **stamps,
               final_accumulator_sha256=smooth.tensor_hash(u.digest, feedback.mean.sums),
               cumulative={field: sum(event[field] for event in events) for field in (
                   'errors', 'disagreements', 'overlap_with_own_drift', 'recoverable', 'observer_gate_mac', 'probe_forward_mac')},
               by_step=events))
        for read in READS:
            assert points[read].keys() == saved_curves[read].keys()
            quality = {key: val.item() if isinstance(val, np.generic) else val
                       for key, val in ar.acceptance(points[read], hits[read]).items()}
            key = dict(**identity, **reference, arm='kblend', init='identity', train_read='channels', parts='k', value='shared',
                       write='guard', policy=policy, inference=read, primary=(policy, read) == PRIMARY)
            recent = saved_runs[read]
            recent_k = int(recent['restricted_k'])
            runs.append(dict(**key, **quality, **stamps, fork_sha256=fork_sha, prefix_sha256=prefix_sha,
                             recent_updates_sha256=archive.used[original_name], buffer_bytes=feedback.mean.buffer_bytes,
                             prefix_adam_sha256=prefix_adam_sha, verified_prefix_steps=FIRST_MEAN - 1,
                             **costs(read, arm, quality['restricted_k'], trace, warm_mac, warm_seconds, raw['prior']),
                             recent_restricted_k=recent_k, recent_strict=recent['strict'] == 'True',
                             recent_seconds_at_k=warm_seconds + raw['prior'][3] + float(original_seconds[:recent_k].sum()),
                             recent_seconds_full=warm_seconds + raw['prior'][3] + float(original_seconds.sum()),
                             recent_probes_at_k=int(original_probes[:recent_k].sum()), recent_probes_full=int(original_probes.sum()),
                             recent_credits_at_k=int(original_credits[:recent_k].sum()), recent_credits_full=int(original_credits.sum()),
                             recent_probe_forward_mac_at_k=int(original_macs[:recent_k].sum()),
                             recent_probe_forward_mac_full=int(original_macs.sum())))
            curves.extend(dict(**key, step=step, tokens=step * data.BATCH, panel=panel, e=e, **value)
                          for (step, panel, e), value in sorted(points[read].items()))
    return runs, curves, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive and args.workers > 0
    assert (data.MIX, data.REVIEW, fb.PROBE_START) == (384, 128, FIRST_MEAN)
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
                    policies=POLICIES, primary=PRIMARY, reads=READS, source_config=setup, archived_config=options,
                    archived_settings=archived, manifest_sha256=dict(zip(upstream, pins, strict=True)),
                    stages=dict(warm=data.WARM, joint=qr.JOINT, final=data.STEPS),
                    mean_tensors=smooth.ROUTER, first_mean_mix_step=FIRST_MEAN, first_probe_mix_step=FIRST_PROBE,
                    feedback='At mix step j compare first native gate to the Float32 gate of the FP64 parameter mean over pre-update steps 97 through j-1. Use visible factor inputs only. Commit the current parameters after selection and before Adam. Only observed-answer channel mistakes enter the comparison.',
                    controls='Uncertain takes the smallest probability gaps with stable input-order ties. Cyclic rolls the drift mask by one among ordered mistakes. Each arm matches its own drift count. Both use the original detached recoverable-answer teacher.',
                    accounting='Clocks include logical archived warm and prior work plus measured updates. At k includes the confirming update. Forward MACs include the warm forward, prior forward, native updates, paid shadow gate on mistakes and all probe reads. Prior training MACs are separate. Exclude backward, pointwise operations, evaluation and I/O from forward MACs. Buffer bytes count retained FP64 parameter sums.',
                    references=dict(recent=args.archive, guard_only=GUARD_ONLY[args.archive]))
    u.save(out / 'settings.json', settings)
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, \
            (out / 'curves.csv').open('x', newline='') as handle, ProcessPoolExecutor(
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
                writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
                writer.writeheader()
            writer.writerows(curves)
            handle.flush()
            completed[world] = rows
            progress.write(json.dumps(dict(world=world, utc=qr.utc_now(), status='complete')) + '\n')
    report.write_csv(out / 'runs.csv', [row for world in args.worlds for row in completed[world]])
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    u.save(out / 'inputs.json', inputs)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_qk_drift', inputs=inputs, settings=settings, sources=hashes, access_sha256=access))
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
