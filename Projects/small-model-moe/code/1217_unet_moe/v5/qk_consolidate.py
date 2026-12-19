"""Consolidate successful online channel assignments into the archived gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import multiprocessing as mp
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import qk_cue_repair as r
import qk_feedback_cost as qc
import qk_feedback as fb


base, data, qr, ar, report = r.base, qc.data, qc.qr, qc.ar, qc.report
READS = base.READS
POLICIES = ('unedited', 'success_equal', 'all_equal', 'success_displaced', 'success_euclidean')
MIX_STEPS = range(data.WARM + 1, qr.JOINT + 1)
REVIEW_STEPS = range(qr.JOINT + 1, data.STEPS + 1)
GATE_KEYS = {'gate.head.weight', 'gate.head.bias'}
POINT_FIELDS = (*report.STAT_FIELDS, 'confidence', 'target_probability')
ARCHIVE_WORLDS = {'q58recent': r.Q58_WORLDS, 'q62recent': tuple(range(174401, 174561))}


class Votes:
    def __init__(self):
        self.all = torch.zeros((r.PAIR_COUNT, r.ROUTES), dtype=torch.long)
        self.success = torch.zeros_like(self.all)

    @torch.no_grad()
    def add(self, x, log_gate, correct):
        key = r.ROUTES * fb.cue_ids(x) + log_gate.argmax(-1)
        self.all.view(-1).index_add_(0, key, torch.ones_like(key))
        self.success.view(-1).index_add_(0, key, correct.long())

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.all, self.success))


def vote_targets(votes, current):
    count, winner = votes.max(-1)
    eligible = (count >= 3) & (2 * count > votes.sum(-1)) & winner.ne(current)
    return torch.where(eligible, winner, r.CHANNELS)


def displace(targets, count):
    seen = count.gt(0)
    moved = targets.clone()
    moved[seen] = targets[seen].roll(1)
    return moved


def same(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def match_csv(saved, actual):
    for field, value in actual.items():
        expected = saved[field]
        if isinstance(value, list):
            assert json.loads(expected) == value, (field, expected, value)
        else:
            assert expected == ('' if value is None else str(value)), (field, expected, value)


def update(model, adam, feedback, training, step, rates, *, votes=None):
    x, y = (field[step - 1] for field in training)
    tally_seconds = 0.

    def capture(_, __, ___, prior, correct):
        nonlocal tally_seconds
        started = perf_counter()
        votes.add(x, prior, correct)
        tally_seconds = perf_counter() - started

    capture_votes = votes is not None and fb.PROBE_START <= step - data.WARM <= data.MIX
    started = perf_counter()
    result = fb.step(model, adam, x, y, number=step, rates=rates, feedback=feedback,
                     capture=capture if capture_votes else None)
    seconds = perf_counter() - started
    row = dict(step=step, loss=float(result['loss']), lr_q=list(rates['lr_q']), lr_c=rates['lr_c'],
               lr_v=rates['lr_v'], lr_private_v=0., private_value_steps=None,
               condition_steps=adam.condition_steps.item(), value_steps=adam.value_steps.item(),
               qk_steps=adam.qk_steps.tolist(), admitted=result['admitted'], **result['feedback'])
    for key in ('loads', 'gate_loads', 'assigned_load', 'responsibility_mass'):
        row[key] = result[key].tolist()
    assert np.isfinite(row['loss'])
    return row, seconds, tally_seconds


def head_state(model):
    return {key: value.detach().clone() for key, value in model.gate.head.state_dict().items()}


@torch.no_grad()
def install_head(model, fit):
    for key in ('weight', 'bias'):
        parameter = getattr(model.gate.head, key)
        parameter.copy_(parameter.new_tensor(fit[key]))


@torch.no_grad()
def fit_edits(model, votes, digest):
    start = perf_counter()
    ids = torch.arange(r.PAIR_COUNT)
    prior = r.profile.old_gate(model, ids // r.WORDS, ids % r.WORDS)
    current = prior.argmax(-1)
    count = votes.all.sum(-1)
    success = vote_targets(votes.success, current)
    plans = dict(success_equal=success, all_equal=vote_targets(votes.all, current),
                 success_displaced=displace(success, count))
    planning_seconds = perf_counter() - start
    heads = {'unedited': None}
    audits = {'unedited': dict(planned=0, changed=0, edit_mac=0, fit_seconds=0.)}
    for name, target in plans.items():
        start = perf_counter()
        choices = dict(native_hard=current, channels_repair=target)
        decisions, audit = r.edit_gate(model, prior, SimpleNamespace(count=count), choices, digest)
        elapsed = perf_counter() - start
        methods = [(name, 'hard_equal')]
        if name == 'success_equal':
            methods.append(('success_euclidean', 'hard_euclidean'))
        for policy, method in methods:
            fit = audit['policies'][method]
            heads[policy] = fit
            mac = (r.PAIR_COUNT * model.gate.head.weight.numel() + audit['original_gate_check_mac']
                   + audit['target_logit_mac'] + sum(fit[key] for key in
                   ('covariance_mac', 'solve_product_mac', 'equality_check_mac', 'gate_application_mac')))
            audits[policy] = dict(fit, planned=fit['correction_count'], edit_mac=mac,
                                  changed=int(decisions[method].ne(current).sum()), routes=decisions[method].tolist(),
                                  correction_cues=audit['correction_cues'], targets=audit['targets'],
                                  solver_call_seconds=elapsed, planning_seconds=planning_seconds)
    return heads, audits


def score_step(model, panels, step, points, correct, *, reference=None):
    for panel in ar.evaluation_panels(step):
        for read in READS:
            rows, hits = ar.score_panel(model, panels[panel], read, 'k')
            for e, row in enumerate(rows):
                key = step, panel, e
                if reference is not None:
                    assert row == reference[read][key], (read, key)
                points[read][key] = row
            if step in qr.BOUNDARIES:
                correct[read][step, panel] = hits


def read_curves(archive, worlds, primary):
    curves = {world: {read: {} for read in READS} for world in worlds}
    runs = {world: {} for world in worlds}
    for row in qc.side.csv_rows(archive.file('runs.csv')):
        world = int(row['world'])
        if world in runs and row['arm'] == 'kblend':
            read = row['inference']
            assert read not in runs[world]
            runs[world][read] = row
    for row in qc.side.csv_rows(archive.file('curves.csv')):
        world = int(row['world'])
        if world in curves and row['arm'] == 'kblend':
            read = row['inference']
            step, panel, e = int(row['step']), row['panel'], int(row['e'])
            key = step, panel, e
            points = curves[world][read]
            assert key not in points and int(row['tokens']) == step * data.BATCH
            shared = ('source', 'label', 'data', 'world', 'stream_sha256', 'data_sha256',
                      'warm_sha256', 'prior_sha256', 'arm', 'init', 'train_read')
            assert all(row[field] == primary[world][field] for field in shared)
            points[key] = dict(n=int(row['n']), **{field: float(row[field]) for field in POINT_FIELDS})
    expected = {(step, panel, e) for step in qr.OLD_STEPS for panel in ar.evaluation_panels(step) for e in range(r.ROUTES)}
    for world in worlds:
        assert runs[world].keys() == set(READS) and runs[world]['channels'] == primary[world]
        for read in READS:
            assert curves[world][read].keys() == expected
            match_csv(runs[world][read], {key: primary[world][key] for key in
                      ('source', 'label', 'data', 'world', 'stream_sha256', 'data_sha256', 'warm_sha256',
                       'prior_sha256', 'arm', 'init', 'train_read', 'fork_sha256', 'joint_sha256', 'final_sha256')})
    return curves, runs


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
    training, _, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    raw = qc.c.raw_arm(source, record, None, setup, dataset, item, stream, u)
    assert raw['cfg'] == cfg
    fork, _ = base.st.load_fork(source, cfg, training)
    warm = qc.c.warm_head(source, cfg)
    assert {key: val for key, val in fork.spec.items() if key != 'write'} == ar.agg.SPEC
    torch.manual_seed(config['seed'])
    model, adam = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    assert qr.weights_hash(model) == config['fork_sha256']
    options = archive.manifest['config']
    schedule = ar.update_schedule(cfg, options['lr'], options['gate_lr'], options['v_lr'])
    train = training[:2]
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    base_mac = ar.forward_mac(model, 'channels', diagnostic=False)
    history = fb.RecentFeedback('recent', 'cpu', probe_mac)
    archived_trace = qc.side.csv_rows(archive.file(folder + '/updates.csv'))
    original_seconds, probes, credits, macs = qc.probe_ledger(archived_trace, 'recent', probe_mac)
    qc.check_adam(archived_trace, credits)
    votes, mixed = Votes(), []
    for step in MIX_STEPS:
        i = step - data.WARM - 1
        row, elapsed, tally = update(model, adam, history, train, step, schedule[i], votes=votes)
        match_csv(archived_trace[i], row)
        mixed.append(dict(row, original_seconds=float(original_seconds[i]), replay_seconds=elapsed, tally_seconds=tally))
    assert votes.all.sum().item() == (data.MIX - fb.PROBE_START + 1) * data.BATCH
    assert (votes.success <= votes.all).all()
    assert qr.weights_hash(model) == saved_runs['channels']['joint_sha256']
    heads, audits = fit_edits(model, votes, u.digest)

    # The loader's held-panel checks run only after all edits have been fixed.
    joint, joint_adam, _, panels, _, joint_file_sha = base.load_joint(
        archive, source, dataset, setup, record, item, joint_points, saved_runs['channels'])
    same(model.state_dict(), joint.state_dict())
    same(adam.state_dict(), joint_adam.state_dict())
    final_file = folder + '/final.pt'
    final = torch.load(archive.file(final_file), map_location='cpu', weights_only=True)
    assert final['config'] == config and final['step'] == final['data_cursor'] == data.STEPS
    assert final['tokens'] == data.STEPS * data.BATCH
    assert final['weights_sha256'] == saved_runs['channels']['final_sha256']
    warm_hits = {read: {} for read in READS}
    warm_points = {read: {} for read in READS}
    warm_model, _ = ar.new_arm(warm, fork, config['seed'], 'kblend', init='identity')
    score_step(warm_model, panels, data.WARM, warm_points, warm_hits, reference=saved_curves)

    def adam_hash(state):
        return u.digest(*(value.numpy() for _, value in sorted(state.state_dict().items())))

    original_mix = float(original_seconds[:data.MIX].sum())
    replay_mix = sum(row['replay_seconds'] for row in mixed)
    tally = sum(row['tally_seconds'] for row in mixed)
    original_review = float(original_seconds[data.MIX:].sum())
    clocks = dict(warm_seconds=float(raw['seconds'][:data.WARM].sum()), prior_seconds=raw['prior'][3],
                  original_mix_seconds=original_mix, original_review_seconds=original_review,
                  replay_mix_seconds=replay_mix)
    dest = out / f'w{world}'
    dest.mkdir()
    u.save(dest / 'mix.json', dict(identity=identity, trace=mixed, votes_all=votes.all.tolist(),
           votes_success=votes.success.tolist(), vote_bytes=votes.bytes, tally_seconds=tally,
           recent_bytes=history.counter_bytes, exposures=history.exposures.tolist(), recent_bits=history.recent_bits.tolist(),
           joint_file_sha256=joint_file_sha, final_file_sha256=archive.used[final_file],
           joint_adam_sha256=adam_hash(adam), **clocks))
    all_runs, all_curves = [], []
    for policy in POLICIES:
        arm, state, recent = deepcopy(model), deepcopy(adam), deepcopy(history)
        fit, audit = heads[policy], audits[policy]
        edit_seconds = 0.
        if fit is not None:
            started = perf_counter()
            install_head(arm, fit)
            edit_seconds = perf_counter() - started + audit['planning_seconds'] + fit['fit_seconds']
            assert u.digest(*(value.numpy() for value in head_state(arm).values())) == fit['head_sha256']
        for name, value in model.state_dict().items():
            if name not in GATE_KEYS:
                same(value, arm.state_dict()[name])
        same(state.state_dict(), adam.state_dict())
        joint_hash = qr.weights_hash(arm)
        exact = joint_hash == saved_runs['channels']['joint_sha256']
        if audit['planned'] == 0:
            assert exact
        snapshots = {'joint': head_state(arm)}
        points = {read: {key: value for key, value in saved_curves[read].items() if key[0] < qr.JOINT} for read in READS}
        correct = {read: warm_hits[read].copy() for read in READS}
        reference = saved_curves if exact else None
        score_step(arm, panels, qr.JOINT, points, correct, reference=reference)
        review = []
        for step in REVIEW_STEPS:
            i = step - data.WARM - 1
            row, elapsed, _ = update(arm, state, recent, train, step, schedule[i])
            assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
            if exact:
                match_csv(archived_trace[i], row)
            review.append(dict(row, seconds=elapsed, original_seconds=float(original_seconds[i])))
            score_step(arm, panels, step, points, correct, reference=reference)
        same(recent.exposures, history.exposures)
        same(recent.recent_bits, history.recent_bits)
        final_hash = qr.weights_hash(arm)
        if exact:
            same(arm.state_dict(), final['model'])
            same(state.state_dict(), final['optimizer'])
            assert final_hash == final['weights_sha256']
            assert qr.weights_hash(arm, canonical=True) == final['canonical_sha256']
        snapshots['final'] = head_state(arm)
        stamps = dict(joint_sha256=joint_hash, final_sha256=final_hash,
                      joint_adam_sha256=adam_hash(adam), final_adam_sha256=adam_hash(state))
        checkpoint = dest / f'{policy}.pt'
        torch.save(dict(heads=snapshots, **stamps), checkpoint)
        review_seconds = sum(row['seconds'] for row in review)
        tally_charge = tally if fit is not None else 0.
        full_clock = (clocks['warm_seconds'] + clocks['prior_seconds'] + original_mix + tally_charge
                      + edit_seconds + review_seconds)
        runs, curves = [], []
        for read in READS:
            quality = ar.acceptance(points[read], correct[read])
            quality = {key: val.item() if isinstance(val, np.generic) else val for key, val in quality.items()}
            if exact:
                match_csv(saved_runs[read], quality)
            k = quality['restricted_k']
            tally_at_k = sum(row['tally_seconds'] for row in mixed[:k]) if fit is not None else 0.
            edit_at_k = int(k == data.MIX)
            keys = dict(**identity, arm='kblend', policy=policy, inference=read,
                        primary=policy == 'success_equal' and read == 'hard')
            runs.append(dict(**keys, **quality, **stamps, **clocks, exact_archive_model=exact,
                             fork_sha256=config['fork_sha256'],
                             tally_seconds=tally_charge, edit_seconds=edit_seconds, review_seconds=review_seconds,
                             seconds_at_k=(clocks['warm_seconds'] + clocks['prior_seconds'] + float(original_seconds[:k].sum())
                                           + tally_at_k + edit_at_k * edit_seconds), seconds_full=full_clock,
                             probes_at_k=int(probes[:k].sum()), probes_full=int(probes.sum()),
                             credits_at_k=int(credits[:k].sum()), credits_full=int(credits.sum()),
                             probe_forward_mac_at_k=int(macs[:k].sum()), probe_forward_mac_full=int(macs.sum()),
                             edit_matrix_mac=audit['edit_mac'], edit_matrix_mac_at_k=edit_at_k * audit['edit_mac'],
                             mix_forward_mac=data.MIX * data.BATCH * base_mac + int(macs.sum()),
                             review_forward_mac=data.REVIEW * data.BATCH * base_mac,
                             forward_mac=ar.forward_mac(arm, read, diagnostic=True),
                             planned_cues=audit['planned'], changed_cues=audit['changed']))
            curves.extend(dict(**keys, step=step, tokens=step * data.BATCH, panel=panel, e=e, **value)
                          for (step, panel, e), value in sorted(points[read].items()))
        u.save(dest / f'{policy}.json', dict(runs=runs, curves=curves, review=review, edit=audit,
                                           checkpoint_sha256=u.sha(checkpoint)))
        all_runs.extend(runs)
        all_curves.extend(curves)
    return all_runs, all_curves, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def validate_worlds(archive, worlds):
    expected = ARCHIVE_WORLDS[archive]
    assert len(worlds) == len(set(worlds)) and set(worlds) <= set(expected)
    return expected


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive and args.workers > 0
    expected_worlds = validate_worlds(args.archive, args.worlds)
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, setup, records, items, points, primary, access = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    assert tuple(sorted(archive.manifest['worlds'])) == expected_worlds
    options = archive.manifest['config']
    assert options['arms'] == ['kblend'] and options['feedback'] == 'recent'
    assert archive.manifest['settings']['feedback'] == fb.settings('recent')
    assert u.sha(archive.file('access.json')) == archive.manifest['access_sha256']
    for name, digest in archive.manifest['sources'].items():
        archive.file('src/' + name)
        assert archive.used['src/' + name] == digest
    archived_curves, archived_runs = read_curves(archive, args.worlds, primary)
    modules = (*qc.source_modules(u, util), sys.modules[__name__], r, r.cache, r.credit, r.credit.s,
               r.profile, base, base.dose, sys.modules['syn_report'])
    paths, hashes = base.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    pins = archive.sha, source.sha, dataset.sha
    completed = {}
    with (out / 'progress.jsonl').open('x', buffering=1, encoding='utf-8') as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, args.archive, pins, setup, records[w], items[w], points[w],
                            archived_runs[w], archived_curves[w]): w for w in args.worlds}
        for job in as_completed(jobs):
            world = jobs[job]
            completed[world] = job.result()
            progress.write(json.dumps(dict(world=world, utc=qr.utc_now(), status='complete')) + '\n')
    runs, curves = [], []
    for world in args.worlds:
        rows, curve, bindings = completed[world]
        assert all(row['world'] == world for row in rows)
        runs.extend(rows)
        curves.extend(curve)
        for role, binding in bindings.items():
            parent = upstream[role]
            assert (binding['path'], binding['sha256']) == (str(parent.path), parent.sha)
            for name, digest in binding['files'].items():
                assert parent.manifest['files'][name] == digest
                if role != 'analysis':
                    assert archive.manifest['inputs'][role]['files'][name] == digest
                parent.used[name] = digest
    report.write_csv(out / 'runs.csv', runs)
    report.write_csv(out / 'curves.csv', curves)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads=1,
                    torch=str(torch.__version__), numpy=np.__version__, policies=POLICIES,
                    primary=['success_equal', 'hard'], vote_mix_steps=[fb.PROBE_START, data.MIX], minimum_votes=3,
                    learning_rates={key: options[key] for key in ('lr', 'gate_lr', 'v_lr')},
                    votes='The pre-update gate argmax receives one exposure vote and one success vote if the current channel blend predicts the observed noisy target. Displacement rolls the entire proposal table over sorted supported cues, including its sentinels.',
                    scoring='Use archived points for each read before joint and the original acceptance rule on that read. At joint and in review use the actual edited head with native readout and inherited Adam state.',
                    clocks='Charge the original mix clock, live tally, measured edit planning, selected fit and installation, and newly measured review. Record the complete diagnostic solver call and replay mix separately. Charge the joint edit at step 384 when computing time at restricted k.',
                    mac='Probe cost charges actual four-branch reads. Edit MACs include shared gate and target projections plus the selected covariance, solve products, equality audit and gate application. Linear solver internals and scalar vote operations are outside matrix MACs.')
    u.save(out / 'inputs.json', inputs)
    u.save(out / 'settings.json', settings)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_qk_consolidate', inputs=inputs, settings=settings, sources=hashes, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=ARCHIVE_WORLDS, required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=3)
    return parser.parse_args(argv)


def main(argv=None):
    return run(parse_args(argv))


if __name__ == '__main__':
    main()
