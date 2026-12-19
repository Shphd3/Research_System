"""Audit Q58 cost through the original sustained rare-learning confirmation."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

import qk_compute as c
import qk_aggregate_run as ar
import qk_feedback as fb


agg, data, qr, side, report = c.agg, c.data, c.qr, c.side, c.report
WORLDS = tuple(range(174201, 174361))
RAW = (*c.BASE_ARMS, 'afree')
MODES = {'base': 'none', 'recent': 'recent', 'recent_late': 'recent_late',
         'posterior': 'posterior', 'rescue': 'rescue'}
POLICIES = ar.ARMS['kblend'][3]
MAIN = data.MIX + data.REVIEW


def probe_ledger(trace, mode, probe_mac):
    """Return the recorded main clock, probe counts, auxiliary credits and probe MACs."""
    np.testing.assert_array_equal([int(row['step']) for row in trace], np.arange(data.WARM + 1, data.STEPS + 1))
    seconds = np.array([float(row['seconds']) for row in trace])
    assert np.isfinite(seconds).all() and (seconds >= 0).all(), 'Invalid update seconds'
    assert all(np.isfinite(float(row['loss'])) for row in trace), 'Invalid update loss'
    if mode == 'none':
        zero = np.zeros(MAIN, dtype=np.int64)
        return seconds, zero, zero, zero
    fields = ('probed', 'recoverable', 'extra_forward_mac')
    probed, credits, macs = np.array([[int(row[key]) for key in fields] for row in trace], dtype=np.int64).T
    assert ((0 <= credits) & (credits <= probed) & (probed <= data.BATCH)).all(), 'Invalid probe counts'
    np.testing.assert_array_equal(macs, probed * probe_mac, err_msg='Probe MAC ledger')
    start = fb.LATE_START if mode == 'recent_late' else fb.PROBE_START
    assert not probed[:start - 1].any() and not probed[data.MIX:].any(), 'Probes outside the scheduled mix window'
    return seconds, probed, credits, macs


def check_adam(trace, credits):
    q = np.asarray([json.loads(row['lr_q']) for row in trace])
    load = np.asarray([json.loads(row['assigned_load']) for row in trace])
    admitted = np.array([int(row['admitted']) for row in trace])
    assert ((0 <= admitted) & (admitted <= data.BATCH)).all()
    advancing = (q != 0) & (load > 0)
    advancing[:, 0] = False
    gate = np.array([float(row['lr_c']) != 0 for row in trace]) & ((admitted > 0) | (credits > 0))
    value = np.array([float(row['lr_v']) != 0 for row in trace])
    np.testing.assert_array_equal([json.loads(row['qk_steps']) for row in trace], advancing.cumsum(0))
    np.testing.assert_array_equal([int(row['condition_steps']) for row in trace], gate.cumsum())
    np.testing.assert_array_equal([int(row['value_steps']) for row in trace], value.cumsum())


def charged_costs(k, rare, seconds, warm, main, inference, forward, prior, ledger, counter_bytes):
    """Charge the confirming update inclusively. A probe is a forward-only extra read."""
    probed, credits, macs = ledger
    result = c.costs(k, rare, seconds, warm['mac'], main['first']['mac'], inference,
                     warm['forward_mac_per_example'], forward, prior)
    for suffix, stop in (('at_k', k), ('full', MAIN), ('mix', data.MIX)):
        probe_count, credit_count, extra = (int(values[:stop].sum()) for values in ledger)
        result.update({f'probes_{suffix}': probe_count, f'feedback_credits_{suffix}': credit_count,
                       f'probe_forward_mac_{suffix}': extra})
    for stem, stop in (('mix', data.MIX), ('main', MAIN)):
        extra = int(macs[:stop].sum())
        result[f'{stem}_forward_mac'] += extra
        result[f'{stem}_train_matmul_mac'] += extra
    for suffix, updates in (('at_k', k), ('full', MAIN)):
        extra = result[f'probe_forward_mac_{suffix}']
        result[f'forward_mac_{suffix}'] += extra
        result[f'train_matmul_mac_{suffix}'] += extra
        examples = (data.WARM + updates) * data.BATCH
        result[f'observed_examples_{suffix}'] = examples
        result[f'total_supervision_events_{suffix}'] = examples + prior[0] + result[f'feedback_credits_{suffix}']
    result['feedback_counter_bytes'] = counter_bytes
    return result


def profile_probes(model, state, x, rates, base_batch_mac):
    """Run disposable real feedback steps with the first 0, 1, 12 or 64 rows selected."""
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    assert len(x) == data.BATCH
    with torch.no_grad():
        _, branches, _, _ = agg._read(model, x, 'probability', 'k', 'native')
        observed = branches[:, 0].argmax(-1)
    cases = []
    for n in (0, 1, 12, data.BATCH):
        arm, adam = deepcopy(model), deepcopy(state)
        probe = torch.arange(len(x), device=x.device) < n
        stub = SimpleNamespace(mode='rescue', probe_mac=probe_mac, observe=lambda x, correct, step: probe)
        result, ops = c.profile(lambda: fb.step(arm, adam, x, observed, rates=rates,
                                                number=data.WARM + fb.PROBE_START, feedback=stub))
        metrics = result['feedback']
        assert metrics['probed'] == metrics['recoverable'] == n
        extra = ops['mac'] - base_batch_mac
        assert extra == metrics['extra_forward_mac'] == n * probe_mac, (
            'Feedback matmul profile disagrees with the base and probe ledger', n, ops['mac'], base_batch_mac, probe_mac)
        cases.append(dict(ops, probed=n, recoverable=n, extra_mac=extra))
    return dict(probe_mac_per_example=probe_mac, base_mac_per_batch=base_batch_mac, cases=cases)


def audited_quality(curve, saved, identity, policy):
    read, parts, value, _ = ar.ARMS['kblend']
    key = dict(**identity, arm='kblend', init='identity', train_read=read, inference=policy)
    side.check_fields(saved, dict(**key, write='guard', primary=policy == POLICIES[0],
                                  parts=parts, value=value, exact_source_replay=False))
    for point in curve:
        side.check_fields(point, key)
    points = side.read_side_points(curve)
    quality = report.thresholds(points)
    joint = [points[qr.JOINT, 'old_seen', e] for e in (1, 2, 3)]
    quality.update(tail_joint_worst_risk=max(point['risk'] for point in joint),
                   tail_joint_worst_accuracy=min(point['accuracy'] for point in joint))
    derived = c.confirmation.confirmation(quality)
    side.check_fields(saved, dict(**quality, strict=derived['strict'], joint_ok=derived['joint'],
                                 miss=not quality['hit'], answer_count_at_k=derived['answer_count_at_k']))
    warm = {f'e0_warm_{name}': points[data.WARM, 'old_seen', 0][name] for name in report.STAT_FIELDS}
    side.check_fields(saved, warm)
    return {key: quality[key] for key in ('restricted_k', 'confirm_k', 'hit', 'warm_ok')} | dict(strict=derived['strict']), warm


def side_entry(analysis, mode, world, raw, item, source, baseline, probe_mac, u):
    archive, options, rows, curves = analysis
    cfg = raw['cfg']
    folder = f'w{world}/kblend'
    settings = u.read(archive.file(folder + '/config.json'))
    assert settings == baseline['settings'], (world, mode, 'K-only fork config')
    trace_path = archive.file(folder + '/updates.csv')
    trace = side.csv_rows(trace_path)
    seconds, probed, credits, macs = probe_ledger(trace, mode, probe_mac)
    scheduled, _ = side.side_trace(trace_path, cfg, options)
    np.testing.assert_array_equal(seconds, scheduled)
    check_adam(trace, credits)
    assert float(trace[0]['loss']) == baseline['first_loss'] and int(trace[0]['admitted']) == baseline['first_admitted']
    warm, prior = raw['seconds'][:data.WARM], raw['prior']
    mix, review = seconds[:data.MIX].sum(), seconds[data.MIX:].sum()
    clock_fields = ('warm_seconds', 'prior_seconds', 'mix_seconds', 'review_seconds', 'main_seconds',
                    'logical_seconds_with_prior')
    clocks = (warm.sum(), prior[3], mix, review, mix + review, warm.sum() + prior[3] + mix + review)
    forward = baseline['forward']
    totals = dict(mix_forward_mac=forward * data.MIX * data.BATCH + int(macs[:data.MIX].sum()),
                  main_forward_mac=forward * MAIN * data.BATCH + int(macs.sum()))
    counter_bytes = 0
    if mode != 'none':
        history = fb.RecentFeedback if mode in fb.RECENT_MODES else fb.Feedback
        counter_bytes = history(mode, 'cpu', probe_mac).counter_bytes
        totals.update(feedback=mode, total_probes=int(probed.sum()), probe_forward_mac_per_example=probe_mac,
                      mix_extra_forward_mac=int(macs[:data.MIX].sum()), extra_forward_mac=int(macs.sum()),
                      feedback_counter_bytes=counter_bytes)
    configs = settings['identity']
    assert configs == dict(source=source.root.name, label='afree', data=cfg['data'], world=world,
                           stream_sha256=cfg['stream_sha256'], data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                           prior_sha256=cfg['prior_checkpoint_sha256'])
    shared_fields = dict(fork_sha256=settings['fork_sha256'], params=baseline['logical'],
                         stored_params=baseline['stored'], trainable_params=baseline['trainable'],
                         train_forward_mac_per_example=forward)
    stamps = {key: rows[world, 'kblend', POLICIES[0]][key] for key in ('joint_sha256', 'final_sha256')}
    quality = {}
    for policy in POLICIES:
        key = world, 'kblend', policy
        saved = rows[key]
        side.check_fields(saved, dict(**shared_fields, **stamps, **totals))
        if mode == 'none':
            assert 'feedback' not in saved
        np.testing.assert_allclose([float(saved[field]) for field in clock_fields], clocks, atol=1e-10, rtol=0)
        quality[policy], start = audited_quality(curves[key], saved, configs, policy)
        if mode == 'none':
            baseline['warm_points'][policy] = start
        else:
            assert start == baseline['warm_points'][policy], (world, mode, policy, 'Warm evaluation differs')
    if mode == 'none':
        assert quality[POLICIES[0]] == dict(baseline['quality'], warm_ok=quality[POLICIES[0]]['warm_ok'])
    return quality, np.r_[warm, seconds], (probed, credits, macs), counter_bytes


def output_row(world, arm, policy, run_name, mode, raw, entry, quality, cost, fork):
    cfg = raw['cfg']
    return dict(world=world, arm=arm, policy=policy, run=run_name, feedback=mode, stream=cfg['stream_sha256'],
                data_sha256=cfg['data_file_sha256'], warm_sha256=cfg['warm_sha256'],
                prior_sha256=cfg['prior_checkpoint_sha256'] if 'prior' in cfg['arm'] else None,
                fork_sha256=fork, trainable_params=entry['trainable'], logical_params=entry['logical'],
                stored_params=entry['stored'], nominal_active_params=entry['active'] - (3 * 24 if policy == 'hard' and arm == 'kblend' else 0),
                **quality, **cost)


MEAN_METRICS = (
    'trainable_params', 'logical_params', 'stored_params', 'nominal_active_params', 'restricted_k',
    'rare_examples_at_k', 'main_examples_at_k', 'warm_examples', 'examples_with_warm_at_k',
    'aux_targets', 'aux_forward_mac', 'aux_train_matmul_mac', 'aux_seconds', 'infer_mac_per_example',
    'warm_train_matmul_mac_per_batch', 'main_train_matmul_mac_per_batch', 'train_forward_mac_per_example',
    'mix_forward_mac', 'main_forward_mac', 'forward_mac_at_k', 'forward_mac_full',
    'mix_train_matmul_mac', 'main_train_matmul_mac', 'train_matmul_mac_at_k', 'train_matmul_mac_full',
    'warm_seconds', 'mix_seconds', 'review_seconds', 'seconds_at_k', 'seconds_full',
    *(f'{metric}_{suffix}' for suffix in ('at_k', 'full', 'mix')
      for metric in ('probes', 'feedback_credits', 'probe_forward_mac')),
    'observed_examples_at_k', 'total_supervision_events_at_k',
    'observed_examples_full', 'total_supervision_events_full', 'feedback_counter_bytes',
)


def summarize(rows):
    groups = {}
    for row in rows:
        key = row['arm'], row['policy'], row['run'], row['feedback']
        confirm = row['confirm_k']
        hit = bool(row['hit'])
        assert (confirm is not None) == hit, ('Confirmation disagrees with hit', key, row['world'])
        assert row['restricted_k'] == (confirm if hit else data.MIX), ('Invalid restricted_k', key, row['world'])
        groups.setdefault(key, []).append(row)
    for (arm, policy, run_name, mode), group in groups.items():
        assert [row['world'] for row in group] == list(WORLDS)
        yield dict(arm=arm, policy=policy, run=run_name, feedback=mode, n=len(group),
                   **{f'{flag}_n': sum(row[flag] for row in group) for flag in ('hit', 'strict', 'warm_ok')},
                   **{f'{name}_mean': float(np.mean([row[name] for row in group])) for name in MEAN_METRICS})


def source_modules(u, util):
    # copy_sources adds its own syn_confirm.py before copying these modules.
    prefix_bank = sys.modules[c.st.latent.PrefixRouter.__module__]
    return (sys.modules[__name__], c, ar, fb, agg, qr, report, side, c.confirmation, data, c.core,
            c.st, c.st.gain, c.st.latent, c.st.prior, prefix_bank, prefix_bank.learn,
            sys.modules[c.st.TopKSAE.__module__], u, util)


def run(args, u):
    import util

    tags = {args.prefix + suffix: mode for suffix, mode in MODES.items()}
    names = (args.tag, args.base, args.report, *tags)
    assert all(name.isidentifier() for name in names) and len(names) == len(set(names))
    out = u.ROOT / 'analysis' / args.tag
    out.mkdir(parents=True, exist_ok=False)
    source_rel, data_rel = 'v5/' + args.base, 'inputs/' + ar.SOURCE_DATASETS[args.base]
    receipt = out / 'access.json'
    flags = [arg for rel in (source_rel, data_rel) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source = c.st.Archive(u, source_rel, 'v5_qk_run')
    dataset = c.st.Archive(u, data_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id'] and source.manifest['data_manifest_sha256'] == dataset.sha
    keys = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in keys) == (45, data.BATCH, data.WARM, data.MIX, data.REVIEW,
                                                           data.EVAL_ROWS, data.NOISE)
    assert (source.manifest['steps'], source.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    assert source.manifest['panel_order'] == list(qr.PANELS)
    assert source.manifest['old_seen_steps'] == list(qr.OLD_STEPS) and source.manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    setup = u.read(source.file('config.json'))
    assert data_rel == 'inputs/' + setup['data']
    assert sorted(setup['worlds']) == sorted(dataset.manifest['worlds']) == list(WORLDS)
    assert sorted(arm['label'] for arm in setup['arms']) == sorted(RAW)
    wanted = set(product(WORLDS, RAW))
    items = side.indexed(dataset.manifest['records'], lambda row: row['world'], set(WORLDS))
    records = side.indexed(source.manifest['records'], lambda row: (row['world'], row['label']), wanted)
    archived = c.SealedFiles(u.ROOT / 'v5_reports' / args.report, 'v5_qk_report', u)
    assert archived.manifest['sources'].keys() == {args.base}
    origin = archived.manifest['sources'][args.base]
    assert Path(origin['manifest']).resolve() == source.path.resolve()
    assert (origin['asset'], origin['sha256']) == (source.manifest['id'], source.sha)
    parameters = u.read(archived.file('parameters.json'))
    expected = dict(panel='old_seen', stages=dict(zip(report.MARKS, qr.BOUNDARIES, strict=True)),
                    mix_grid=list(report.MIX_GRID), review_grid=list(report.REVIEW_GRID),
                    warm_min_accuracy=report.BASE_ACC, warm_max_risk=report.WARM_R,
                    protection_risk_margin=report.PROTECTION_MARGIN, tail_min_accuracy=report.TAIL_ACC,
                    tail_max_risk=report.TAIL_R, consecutive_points=report.STREAK, tokens_per_step=data.BATCH,
                    target_entropy=report.ENTROPY)
    assert {key: parameters[key] for key in expected} == expected
    raw_rows = side.csv_rows(archived.file('runs.csv'))
    assert len(raw_rows) == archived.manifest['runs'] and all(row['source'] == args.base for row in raw_rows)
    saved = side.indexed(raw_rows, lambda row: (int(row['world']), row['label']), wanted)
    paths, hashes = c.sc.copy_sources(out, u, source_modules(u, util))
    qr.cpu_setup()
    profiles, raw_worlds, rows = {}, {}, []
    zeros = np.zeros(MAIN, dtype=np.int64)
    design_keys = ('forward', 'inference', 'trainable', 'logical', 'stored', 'active')
    for world in WORLDS:
        item = items[world]
        assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']]
        training, _, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
        rare = (training[2] != 0).sum(1).numpy()
        assert not rare[:data.WARM].any() and not rare[qr.JOINT:].any()
        assert (rare[data.WARM:qr.JOINT] == data.MIX_COUNTS[1:].sum()).all()
        entries = {label: c.raw_arm(source, records[world, label], saved[world, label], setup, dataset, item, stream, u)
                   for label in RAW}
        afree, shared = entries['afree'], entries['shared']
        cfg = afree['cfg']
        for entry in entries.values():
            for field in ('warm_checkpoint', 'warm_sha256'):
                assert entry['cfg'][field] == cfg[field]
            np.testing.assert_array_equal(entry['seconds'][:data.WARM], shared['seconds'][:data.WARM])
        fixed = {label: tuple(entry[key] for key in design_keys) for label, entry in entries.items()}
        if world == WORLDS[0]:
            raw_design = fixed
            warmed = c.warm_head(source, cfg)
            forked, _ = c.st.load_fork(source, cfg, training)
            warm_profile = c.profile_warm(shared, training, warmed)
            profiles.update({label: c.profile_arm(label, entry, warmed, forked, training) for label, entry in entries.items()})
        assert fixed == raw_design
        for label, entry in entries.items():
            quality = dict(entry['quality'], warm_ok=saved[world, label]['warm_ok'] == 'True')
            cost = charged_costs(quality['restricted_k'], rare, entry['seconds'], warm_profile, profiles[label],
                                 entry['inference'], entry['forward'], entry['prior'], (zeros, zeros, zeros), 0)
            fork = entry['cfg']['fork_weight_sha256'] if 'prior' in entry['cfg']['arm'] else None
            rows.append(output_row(world, label, 'native', args.base, 'none', entry, entry, quality, cost, fork))
        raw_worlds[world] = afree, rare

    base_entries, inputs = {}, {}
    for tag, mode in tags.items():
        analysis = c.read_analysis(tag, ('kblend',), 'identity', 'guard', WORLDS, setup, source, dataset, u)
        archive, options, saved_side, _ = analysis
        assert ('feedback' not in options if mode == 'none' else options['feedback'] == mode)
        manifest_settings = archive.manifest['settings']
        if mode == 'none':
            assert 'feedback' not in manifest_settings
            rate_recipe = tuple(options[key] for key in ('lr', 'gate_lr', 'v_lr'))
        else:
            assert manifest_settings['feedback'] == fb.settings(mode)
            assert tuple(options[key] for key in ('lr', 'gate_lr', 'v_lr')) == rate_recipe
        for world in WORLDS:
            afree, rare = raw_worlds[world]
            item, cfg = items[world], afree['cfg']
            if mode == 'none':
                base = c.side_arm(analysis, 'kblend', afree, source, item, u)
                base['warm_points'] = {}
                base_entries[world] = base
                if world == WORLDS[0]:
                    training, _, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
                    assert stream == cfg['stream_sha256']
                    profiles['kblend'] = c.profile_arm('kblend', base, warmed, forked, training)
                    model, state = ar.new_arm(warmed, forked, base['settings']['seed'], 'kblend', init='identity')
                    first = data.WARM + 1
                    x = c.batch_at(training, first)[0]
                    rates = ar.update_schedule(cfg, *rate_recipe)[0]
                    feedback_profile = profile_probes(model, state, x, rates, profiles['kblend']['first']['mac'])
                    with torch.no_grad():
                        _, hard_profile = c.profile(lambda: agg.predict(model, x, 'hard', 'k'))
                    assert hard_profile['mac'] == data.BATCH * ar.forward_mac(model, 'hard', diagnostic=True)
                    inference = {policy: profile['mac'] // data.BATCH for policy, profile in
                                 zip(POLICIES, (profiles['kblend']['inference'], hard_profile), strict=True)}
                    side_design = tuple(base[key] for key in design_keys)
                    del training, model, state
                assert tuple(base[key] for key in design_keys) == side_design
            base = base_entries[world]
            quality, seconds, ledger, counter_bytes = side_entry(
                analysis, mode, world, afree, item, source, base, feedback_profile['probe_mac_per_example'], u)
            for policy in POLICIES:
                assert int(saved_side[world, 'kblend', policy]['forward_mac']) == inference[policy]
                current = quality[policy]
                cost = charged_costs(current['restricted_k'], rare, seconds, warm_profile, profiles['kblend'],
                                     inference[policy], base['forward'], afree['prior'], ledger, counter_bytes)
                rows.append(output_row(world, 'kblend', policy, tag, mode, afree, base, current, cost,
                                       base['settings']['fork_sha256']))
        inputs[tag] = archive.finish()
        del analysis, archive, saved_side
    u.save(out / 'profiles.json', dict(world=WORLDS[0], stream=raw_worlds[WORLDS[0]][0]['cfg']['stream_sha256'],
                                      warm=warm_profile, main=profiles, hard=hard_profile, feedback=feedback_profile))
    means = list(summarize(rows))
    report.write_csv(out / 'runs.csv', rows)
    report.write_csv(out / 'means.csv', means)
    bindings = dict(source=source.finish(), dataset=dataset.finish(), report=archived.finish(), analyses=inputs)
    for tag, binding in inputs.items():
        archive = c.SealedFiles(u.ROOT / 'analysis' / tag, 'v5_qk_aggregate', u)
        assert archive.sha == binding['sha256']
        u.check_files(archive.root, binding['files'])
        assert u.sha(archive.path) == archive.sha
    c.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    settings = dict(command=[sys.executable, *sys.argv], worlds=WORLDS, analyses=tags, device='cpu',
                    torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                    confirmation='Original restricted confirmation step, inclusive. Misses cost the full mixed phase. Means use all worlds in each group. Optional confirm_k is recorded in runs.csv only. Strict also checks the joint and review criteria.',
                    accounting='Profiled ATen matmuls only, excluding scalar operations. Charge logical public warmup, archived prior work, base updates and all recorded forward-only probes. Update clocks already include online feedback work.',
                    supervision='Observed examples count once. Total supervision events add prior targets and recoverable feedback credits. Probe reads and auxiliary credits are reported separately.',
                    active='Channel and hard policies share training cost for each update. Hard nominal active counts one K gain slot and inference cost is profiled separately.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_feedback_cost', inputs=bindings, sources=hashes, settings=settings, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    import universal as u

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--base', default='q58a')
    parser.add_argument('--report', default='p58a')
    parser.add_argument('--prefix', default='q58')
    return run(parser.parse_args(argv), u)


if __name__ == '__main__':
    main()
