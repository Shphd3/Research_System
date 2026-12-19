"""Recount Q24 cost from sealed curves, original clocks and CPU update probes."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

import qk_aggregate as agg
import qk_aggregate_run as ar
import qk_confirmation as confirmation
import qk_core as core
import qk_data as data
import qk_report as report
import qk_run as qr
import qk_side_report as side
import syn_confirm as sc
import syn_transfer as st


BASE_ARMS = ('shared', 'tiedEqual', 'safe')
LIGHT_ARMS = ('qonly', 'kinit')
CHEAP_ARMS = ('qblend', 'kblend')
SEED, DRAWS = 121830, 20_000
MATRIX_OPS = {'mm', 'addmm', 'bmm'}
METRICS = ('restricted_k', 'rare_examples_at_k', 'main_examples_at_k', 'examples_with_warm_at_k',
           'forward_mac_at_k', 'train_matmul_mac_at_k', 'train_matmul_mac_full',
           'seconds_at_k', 'seconds_full')


class MatrixShapes(TorchDispatchMode):
    def __init__(self):
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        name = func._schema.name.removeprefix('aten::')
        if name in MATRIX_OPS:
            operands = dict(zip((arg.name for arg in func._schema.arguments), args))
            operands.update(kwargs)
            shapes = tuple((key, tuple(value.shape)) for key, value in operands.items()
                           if isinstance(value, torch.Tensor))
            self.calls[name, shapes] += 1
        return func(*args, **kwargs)


def profile(call):
    shapes = MatrixShapes()
    counter = FlopCounterMode(display=False)
    with shapes, counter:
        result = call()
    flops = {str(op).split('.')[-1]: int(count)
             for op, count in counter.get_flop_counts()['Global'].items()}
    assert flops.keys() <= MATRIX_OPS and flops.keys() == {name for name, _ in shapes.calls}, flops
    assert all(value % 2 == 0 for value in flops.values())
    mac = {name: value // 2 for name, value in flops.items()}
    return result, dict(mac=sum(mac.values()), mac_by_operator=mac,
                        shapes=[dict(operator=name, operands=dict(shape), calls=calls)
                                for (name, shape), calls in sorted(shapes.calls.items())])


def check_counts(reference, probes):
    for probe in probes:
        assert probe['mac_by_operator'] == reference['mac_by_operator'], (reference, probe)


def costs(k, rare_by_step, seconds, warm_mac, main_mac, infer_mac, warm_forward, main_forward, prior):
    """Charge recorded batches through restricted k, plus a separate auxiliary ledger."""
    warm, batch, end = data.WARM, data.BATCH, data.STEPS
    stop = warm + k
    assert seconds.shape == rare_by_step.shape == (end,)
    assert np.isfinite(seconds).all() and (seconds >= 0).all()
    aux, aux_forward, aux_mac, aux_seconds = prior
    return dict(rare_examples_at_k=int(rare_by_step[warm:stop].sum()), main_examples_at_k=k * batch,
                warm_examples=warm * batch, examples_with_warm_at_k=stop * batch,
                aux_targets=aux, aux_forward_mac=aux_forward, aux_train_matmul_mac=aux_mac,
                aux_seconds=aux_seconds, infer_mac_per_example=infer_mac,
                warm_train_matmul_mac_per_batch=warm_mac, main_train_matmul_mac_per_batch=main_mac,
                train_forward_mac_per_example=main_forward,
                mix_forward_mac=batch * data.MIX * main_forward,
                main_forward_mac=batch * (end - warm) * main_forward,
                forward_mac_at_k=batch * (warm * warm_forward + k * main_forward) + aux_forward,
                forward_mac_full=batch * (warm * warm_forward + (end - warm) * main_forward) + aux_forward,
                mix_train_matmul_mac=data.MIX * main_mac,
                main_train_matmul_mac=(end - warm) * main_mac,
                train_matmul_mac_at_k=warm * warm_mac + k * main_mac + aux_mac,
                train_matmul_mac_full=warm * warm_mac + (end - warm) * main_mac + aux_mac,
                warm_seconds=float(seconds[:warm].sum(dtype=np.float64)),
                mix_seconds=float(seconds[warm:qr.JOINT].sum(dtype=np.float64)),
                review_seconds=float(seconds[qr.JOINT:].sum(dtype=np.float64)),
                seconds_at_k=float(seconds[:stop].sum(dtype=np.float64) + aux_seconds),
                seconds_full=float(seconds.sum(dtype=np.float64) + aux_seconds))


def bootstrap(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n))


def paired_rows(arms):
    base = arms['shared']
    for label, rows in arms.items():
        if label == 'shared':
            continue
        pairs = list(zip(rows, base, strict=True))
        assert all((a['world'], a['stream']) == (b['world'], b['stream']) for a, b in pairs)
        for subset, flag in (('all', None), ('both_hit', 'hit'), ('both_strict', 'strict')):
            chosen = pairs if flag is None else [(a, b) for a, b in pairs if a[flag] and b[flag]]
            draws = bootstrap(len(chosen)) if chosen else None
            for metric in METRICS:
                left = [a[metric] for a, _ in chosen]
                right = [b[metric] for _, b in chosen]
                for statistic, ratio in (('difference', False), ('ratio_of_means', True)):
                    if ratio and chosen and np.any(np.asarray(right)[draws].sum(1) == 0):
                        continue
                    result = confirmation.paired_stat(left, right, draws, favor=-1, ratio=ratio)
                    yield dict(arm=label, base='shared', subset=subset, metric=metric, statistic=statistic,
                               median_difference=float(np.median(np.subtract(left, right))) if chosen else None,
                               **result)


class SealedFiles:
    """Read files addressed by a sealed manifest that has no registry ID."""
    def __init__(self, root, kind, u):
        self.root = root
        self.path = root / 'manifest.json'
        self.sha = u.sha(self.path)
        self.manifest = u.read(self.path)
        assert self.manifest['kind'] == kind
        self.u = u
        self.used = {}

    def file(self, name):
        path = self.root / name
        digest = self.manifest['files'][name]
        assert self.u.sha(path) == digest, path
        self.used[name] = digest
        return path

    def finish(self):
        return st.Archive.finish(self)


def analysis_keys(arms, labels, worlds):
    requested, archived = set(labels), set(arms)
    assert len(arms) == len(archived)
    allowed = (requested, requested | {'qanswer', 'kanswer'}) if requested == set(CHEAP_ARMS) else (requested,)
    assert archived in allowed, (archived, allowed)
    return {(world, name, policy) for world in worlds for name in arms for policy in ar.ARMS[name][3]}


def read_analysis(tag, labels, init, write, worlds, source_cfg, source, dataset, u):
    archive = SealedFiles(u.ROOT / 'analysis' / tag, 'v5_qk_aggregate', u)
    manifest = archive.manifest
    options = manifest['config']
    assert (options['name'], options['source'], options['label'], options['operation'], options['init'],
            options['write'], options['lr']) == (tag, source.root.name, 'afree', 'train', init, write, .08)
    expected = analysis_keys(options['arms'], labels, worlds)
    assert len(options['worlds']) == len(manifest['worlds']) == len(worlds)
    assert set(options['worlds']) == set(manifest['worlds']) == set(worlds)
    assert u.read(archive.file('settings.json')) == manifest['settings']
    assert manifest['settings']['source_config'] == source_cfg and manifest['settings']['options'] == options
    assert u.read(archive.file('inputs.json')) == manifest['inputs']
    assert u.sha(archive.file('access.json')) == manifest['access_sha256']
    for key, upstream in (('source', source), ('dataset', dataset)):
        bound = manifest['inputs'][key]
        assert Path(bound['path']).resolve() == upstream.path.resolve() and bound['sha256'] == upstream.sha
        for name, sha in bound['files'].items():
            assert sha == upstream.manifest['files'][name]
    runs = side.indexed(side.csv_rows(archive.file('runs.csv')),
                        lambda row: (int(row['world']), row['arm'], row['inference']), expected)
    curves = {key: [] for key in runs}
    for row in side.csv_rows(archive.file('curves.csv')):
        curves[int(row['world']), row['arm'], row['inference']].append(row)
    return archive, options, runs, curves


def warm_head(source, cfg):
    recipe = cfg['arm']
    with torch.random.fork_rng(devices=[]):
        head = core.Head(recipe['d'], recipe['c'], dtype=torch.float32, device='cpu')
    saved = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    assert saved['step'] == saved['data_cursor'] == data.WARM and saved['tokens'] == data.WARM * data.BATCH
    expected = dict(world=cfg['world'], seed=cfg['seed'], mode='shared', d=recipe['d'], c=recipe['c'],
                    warm=cfg['warm'], stream_sha256=cfg['stream_sha256'])
    assert saved['config'] == expected
    head.load_state_dict(saved['model'], strict=True)
    assert qr.weights_hash(head) == saved['weights_sha256']
    assert qr.weights_hash(head, canonical=True) == saved['canonical_sha256'] == cfg['warm_sha256']
    return head


def raw_arm(source, record, saved, source_cfg, dataset, item, stream, u):
    folder = 'train/' + record['dir']
    cfg = u.read(source.file(folder + '/config.json'))
    metrics = u.read(source.file(folder + '/metrics.json'))
    world, label = record['world'], record['label']
    assert record['dir'] == f'w{world}_{label}'
    recipe, = (arm for arm in source_cfg['arms'] if arm['label'] == label)
    assert cfg == metrics['config'] and (cfg['world'], cfg['arm']) == (world, recipe)
    assert cfg['seed'] == world + source_cfg['seed_offset'] and cfg['warm'] == source_cfg['warm']
    assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
    assert cfg['data_file_sha256'] == item['sha'] and cfg['stream_sha256'] == record['stream_sha256'] == stream
    assert cfg['warm_sha256'] == record['warm_sha256'] == metrics['warm']['warm_sha256']
    assert cfg['warm_checkpoint'] == metrics['warm']['file']
    for endpoint in ('joint', 'final'):
        assert metrics['checkpoints'][endpoint] == record[endpoint]
        assert record[endpoint]['file_sha256'] == source.manifest['files'][f'{folder}/{endpoint}.pt']
    assert metrics['step'] == data.STEPS and metrics['tokens'] == data.STEPS * data.BATCH
    budget = metrics['budget']
    prior = (0, 0, 0, 0.)
    if 'prior' in recipe:
        meta = metrics['prior']
        name = cfg['prior_checkpoint']
        source.file(name)
        assert name == meta['file'] and source.used[name] == meta['file_sha256'] == cfg['prior_checkpoint_sha256']
        assert meta['prior'] == recipe['prior'] and meta['condition_init_sha256'] == cfg['condition_init_sha256']
        prior = tuple(meta[key] for key in ('auxiliary_targets', 'auxiliary_forward_mac',
                                             'auxiliary_train_matmul_mac', 'step_seconds'))
        assert prior[0] == data.WARM * data.BATCH and prior[2] >= prior[1] > 0
        assert np.isfinite(prior[3]) and prior[3] >= 0
    with np.load(source.file(folder + '/updates.npz'), allow_pickle=False) as updates:
        np.testing.assert_array_equal(updates['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(updates['tokens'], updates['step'] * data.BATCH)
        seconds, losses = updates['step_seconds'], updates['loss']
        q, gate, value = (updates[key][data.WARM:] for key in ('lr_q', 'lr_c', 'lr_v'))
    np.testing.assert_allclose([seconds[:data.WARM].sum(), seconds[data.WARM:].sum(), seconds.sum()],
                               [metrics[key] for key in ('warm_step_seconds', 'main_step_seconds', 'logical_step_seconds')],
                               atol=1e-10, rtol=0)
    if 'prior' in recipe:
        np.testing.assert_allclose(seconds.sum() + prior[3], metrics['prior']['logical_seconds_with_prior'],
                                   atol=1e-10, rtol=0)
    result = dict(cfg=cfg, seconds=seconds, losses=losses, prior=prior, budget=budget)
    if saved is not None:
        for name in ('metrics.csv', 'snapshots.npz'):
            source.file(folder + '/' + name)
        row, _ = report.read_run(source.root, source.root.name, source.manifest, record, u)
        side.check_fields(saved, row)
        derived = confirmation.confirmation(row)
        mode = recipe['mode']
        slots = int(np.count_nonzero((q != 0).any(0)))
        if mode == 'tied':
            slots = int(slots > 0)
        trainable = slots * 56 * (1 if mode == 'gain' else recipe['d'])
        trainable += budget['condition_parameters'] if gate.any() else 0
        trainable += budget['value_parameters'] if value.any() else 0
        result.update(quality=dict(restricted_k=row['restricted_k'], confirm_k=row['confirm_k'], hit=row['hit'],
                                   strict=derived['strict']), trainable=trainable, logical=row['params'],
                      stored=row['stored_params'], active=row['params'] - (3 * 56 if mode == 'gain' else 0),
                      inference=row['forward_mac'], forward=budget['train_forward_mac_per_example'] if mode == 'gain'
                      else budget['forward_mac_per_example'])
    return result


def side_arm(analysis, label, afree, source, item, u):
    archive, options, rows, curves = analysis
    cfg = afree['cfg']
    read, parts, value, deploy = ar.ARMS[label]
    key = cfg['world'], label, deploy[0]
    saved = rows[key]
    identity = dict(source=source.root.name, label='afree', data=cfg['data'], world=cfg['world'],
                    stream_sha256=cfg['stream_sha256'], data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                    prior_sha256=cfg['prior_checkpoint_sha256'])
    quality_by_policy = {}
    for policy in deploy:
        policy_key = cfg['world'], label, policy
        recorded = rows[policy_key]
        side.check_fields(recorded, dict(**identity, arm=label, init=options['init'], write=options['write'],
                                         train_read=read, inference=policy, primary=policy == deploy[0],
                                         parts=parts, value=value, exact_source_replay=False))
        for point in curves[policy_key]:
            side.check_fields(point, dict(**identity, arm=label, init=options['init'], train_read=read, inference=policy))
        points = side.read_side_points(curves[policy_key])
        quality = report.thresholds(points)
        quality.update(tail_joint_worst_risk=max(points[qr.JOINT, 'old_seen', e]['risk'] for e in (1, 2, 3)),
                       tail_joint_worst_accuracy=min(points[qr.JOINT, 'old_seen', e]['accuracy'] for e in (1, 2, 3)))
        derived = confirmation.confirmation(quality)
        side.check_fields(recorded, dict(**quality, strict=derived['strict'], joint_ok=derived['joint'],
                                         miss=not quality['hit'], answer_count_at_k=derived['answer_count_at_k']))
        quality_by_policy[policy] = {key: quality[key] for key in ('restricted_k', 'confirm_k', 'hit')}
        quality_by_policy[policy]['strict'] = derived['strict']
    folder = f'w{cfg["world"]}/{label}'
    settings = u.read(archive.file(folder + '/config.json'))
    expected = dict(identity=identity, source_config=cfg, arm=label, training_read=read, parts=parts, value=value,
                    init=options['init'], evaluation_reads=list(deploy), primary_read=deploy[0], seed=cfg['seed'] + 700000,
                    fork_sha256=saved['fork_sha256'], source_fork_sha256=cfg['fork_weight_sha256'],
                    exact_replay_required=False, write=options['write'])
    assert settings == expected
    trace_path = archive.file(folder + '/updates.csv')
    main, _ = side.side_trace(trace_path, cfg, options)
    trace = side.csv_rows(trace_path)
    warm = afree['seconds'][:data.WARM]
    mix, review = main[:data.MIX].sum(), main[data.MIX:].sum()
    prior = afree['prior']
    clocks = (warm.sum(), prior[3], mix, review, mix + review, warm.sum() + prior[3] + mix + review)
    fields = ('warm_seconds', 'prior_seconds', 'mix_seconds', 'review_seconds', 'main_seconds', 'logical_seconds_with_prior')
    np.testing.assert_allclose(clocks, [float(saved[name]) for name in fields], atol=1e-10, rtol=0)
    forward = int(saved['train_forward_mac_per_example'])
    assert int(saved['mix_forward_mac']) == forward * data.MIX * data.BATCH
    assert int(saved['main_forward_mac']) == forward * len(main) * data.BATCH
    logical = int(saved['params'])
    unused_side = {'q': 24, 'k': 32}[parts]
    inactive = (3 * 56 + unused_side) if deploy[0] == 'hard' else 4 * unused_side
    return dict(cfg=cfg, settings=settings, options=options, seconds=np.r_[warm, main], prior=prior,
                first_loss=float(trace[0]['loss']), first_admitted=int(trace[0]['admitted']),
                quality=quality_by_policy[deploy[0]],
                trainable=int(saved['trainable_params']), logical=logical, stored=int(saved['stored_params']),
                active=logical - inactive, inference=int(saved['forward_mac']), forward=forward)


def batch_at(training, number):
    return tuple(field[number - 1] for field in training)


def force_prior(model, x, case):
    """Exercise admission branches on disposable weights with the original text and labels."""
    if case == 'mixed':
        first, second = x[:, 42] - 71, x[:, 43] - 83
        column = 0 if first.unique().numel() > 1 else 1
        ids = (first, second)[column]
        assert ids.unique().numel() > 1
        varying, unit = (model.A, model.B) if column == 0 else (model.B, model.A)
    with torch.no_grad():
        head = model.gate.head
        head.weight.zero_()
        head.bias.zero_()
        if case != 'all':
            head.bias[0] = 16.
        if case == 'mixed':
            varying[:, 0].zero_()
            varying[ids[0], 0] = 1.
            unit[:, 0].fill_(1.)
            head.weight[0, 0] = -16.


def profile_arm(label, entry, warmed, forked, training):
    cfg = entry['cfg']
    warm, first = data.WARM, data.WARM + 1
    side_path = label in (*LIGHT_ARMS, *CHEAP_ARMS)
    if side_path:
        settings, options = entry['settings'], entry['options']
        model, state = ar.new_arm(warmed, forked, settings['seed'], label, init=options['init'])
        assert qr.weights_hash(model) == settings['fork_sha256']
        read, parts, value, policies = ar.ARMS[label]
        schedule = ar.update_schedule(cfg, options['lr'], options['gate_lr'], options['v_lr'])
        assert entry['forward'] == ar.forward_mac(model, read, diagnostic=False)
        assert entry['inference'] == ar.forward_mac(model, policies[0], diagnostic=True)
        assert entry['trainable'] == ar.parameter_counts(model, parts, value, read)['trainable_params']

        def update(arm, adam, batch, number):
            return agg.step(arm, adam, *batch[:2], rates=schedule[number - first], read=read, parts=parts,
                            value=value, write=options['write'])

        def infer(words):
            return agg.predict(model, words, policies[0], parts)

        expected_loss = entry['first_loss']
        mask_cut = agg.PUBLIC_WRITE_CUT
    else:
        recipe = cfg['arm']
        tables = (forked.A, forked.B) if 'prior' in recipe else None
        model, state = qr.start_arm(warmed, cfg, prior_tables=tables)
        if recipe['mode'] in qr.SPEC_MODES or 'prior' in recipe:
            assert qr.weights_hash(model) == cfg['fork_weight_sha256']
        backend = qr.backend_for(model.mode)

        def update(arm, adam, batch, number):
            rates = qr.learning_rates(number, cfg['warm'], recipe)
            return qr.update_batch(arm, adam, *batch, rates)[0]

        def infer(words):
            return backend.evaluate(model, words)

        expected_loss = float(entry['losses'][warm])
        mask_cut = recipe['spec']['write']['cut'] if label == 'safe' else None

    def measure(number, case=None):
        arm, adam = deepcopy(model), deepcopy(state)
        batch = batch_at(training, number)
        admitted = None
        if case is not None:
            force_prior(arm, batch[0], case)
            with torch.no_grad():
                log_gate = st.latent._inputs(arm, batch[0], None)[0]
                admitted = int((log_gate[:, 0].exp() < mask_cut).sum())
            if case == 'mixed':
                assert 0 < admitted < data.BATCH
            else:
                assert admitted == (data.BATCH if case == 'all' else 0)
        result, ops = profile(lambda: update(arm, adam, batch, number))
        if side_path:
            if case is not None:
                assert result['admitted'] == admitted
            admitted = result['admitted']
        return dict(ops, step=number, case=case, loss=float(result['loss']), admitted=admitted)

    actual = measure(first)
    assert actual['loss'] == expected_loss, (label, actual['loss'], expected_loss)
    if side_path:
        assert actual['admitted'] == entry['first_admitted']
    probes = [measure(qr.JOINT + 1)]
    if mask_cut is not None:
        probes.extend(measure(first, case) for case in ('all', 'mixed', 'none'))
    check_counts(actual, probes)
    with torch.no_grad():
        _, inference = profile(lambda: infer(batch_at(training, first)[0]))
    assert inference['mac'] == data.BATCH * entry['inference']
    return dict(arm=label, batch=data.BATCH, first=actual, archive_first_loss=expected_loss,
                first_loss_exact=True, probes=probes, inference=inference)


def profile_warm(shared, training, warmed):
    cfg = shared['cfg']
    recipe = cfg['arm']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed'])
        model = core.Head(recipe['d'], recipe['c'], dtype=torch.float32, device='cpu')
    state = core.AdamState(model)
    rates = qr.learning_rates(1, cfg['warm'], recipe)
    result, ops = profile(lambda: qr.update_batch(model, state, *batch_at(training, 1), rates)[0])
    loss = float(result['loss'])
    assert loss == shared['losses'][0]
    return dict(ops, batch=data.BATCH, step=1, loss=loss, archive_first_loss=float(shared['losses'][0]),
                first_loss_exact=True, forward_mac_per_example=warmed.budget()['forward_mac_per_example'])


def ordered_index(rows, worlds, labels, key):
    wanted = {(world, label) for world in worlds for label in labels}
    return side.indexed([row for row in rows if key(row) in wanted], key, wanted)


def run(args, u):
    names = (args.tag, args.base, args.report, args.light) + ((args.cheap,) if args.cheap else ())
    assert all(name.isidentifier() for name in names) and len(names) == len(set(names))
    out = u.ROOT / 'analysis' / args.tag
    out.mkdir(parents=True, exist_ok=False)
    source_rel, data_rel = 'v5/' + args.base, 'inputs/' + ar.SOURCE_DATASETS[args.base]
    receipt = out / 'access.json'
    flags = [arg for rel in (source_rel, data_rel) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source = st.Archive(u, source_rel, 'v5_qk_run')
    dataset = st.Archive(u, data_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id'] and source.manifest['data_manifest_sha256'] == dataset.sha
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX, data.REVIEW,
                                                               data.EVAL_ROWS, data.NOISE)
    assert source.manifest['steps'] == data.STEPS and source.manifest['tokens_per_arm'] == data.STEPS * data.BATCH
    assert source.manifest['panel_order'] == list(qr.PANELS)
    assert source.manifest['old_seen_steps'] == list(qr.OLD_STEPS) and source.manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    source_cfg = u.read(source.file('config.json'))
    assert data_rel == 'inputs/' + source_cfg['data']
    worlds = source_cfg['worlds']
    assert len(worlds) == len(set(worlds)) == 40
    items = side.indexed([row for row in dataset.manifest['records'] if row['world'] in worlds],
                         lambda row: row['world'], set(worlds))
    records = ordered_index(source.manifest['records'], worlds, (*BASE_ARMS, 'afree'), lambda r: (r['world'], r['label']))
    archived_report = SealedFiles(u.ROOT / 'v5_reports' / args.report, 'v5_qk_report', u)
    assert archived_report.manifest['sources'].keys() == {args.base}
    bound = archived_report.manifest['sources'][args.base]
    assert Path(bound['manifest']).resolve() == source.path.resolve()
    assert bound['asset'] == source.manifest['id'] and bound['sha256'] == source.sha
    parameters = u.read(archived_report.file('parameters.json'))
    for key, value in dict(panel='old_seen', stages=dict(zip(report.MARKS, qr.BOUNDARIES, strict=True)),
                           mix_grid=list(report.MIX_GRID), review_grid=list(report.REVIEW_GRID),
                           warm_min_accuracy=report.BASE_ACC, warm_max_risk=report.WARM_R,
                           protection_risk_margin=report.PROTECTION_MARGIN, tail_min_accuracy=report.TAIL_ACC,
                           tail_max_risk=report.TAIL_R, consecutive_points=report.STREAK, tokens_per_step=data.BATCH,
                           target_entropy=report.ENTROPY).items():
        assert parameters[key] == value
    raw_rows = side.csv_rows(archived_report.file('runs.csv'))
    assert len(raw_rows) == archived_report.manifest['runs'] and all(row['source'] == args.base for row in raw_rows)
    saved = ordered_index(raw_rows, worlds, BASE_ARMS, lambda r: (int(r['world']), r['label']))
    analyses = [(LIGHT_ARMS, read_analysis(args.light, LIGHT_ARMS, 'native', 'both', worlds, source_cfg, source, dataset, u))]
    if args.cheap:
        analyses.append((CHEAP_ARMS, read_analysis(args.cheap, CHEAP_ARMS, 'identity', 'guard', worlds,
                                                  source_cfg, source, dataset, u)))
    import util

    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], ar, agg, qr, report, side, confirmation,
                                            data, core, st, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                            sys.modules[st.TopKSAE.__module__], u, util))
    qr.cpu_setup()
    labels = (*BASE_ARMS, *(label for group, _ in analyses for label in group))
    world_rows, arms = [], {label: [] for label in labels}
    design = None
    for world in worlds:
        item = items[world]
        assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']]
        training, _, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
        rare = (training[2] != 0).sum(1).numpy()
        assert not rare[:data.WARM].any() and not rare[qr.JOINT:].any()
        assert (rare[data.WARM:qr.JOINT] == data.MIX_COUNTS[1:].sum()).all()
        entries = {label: raw_arm(source, records[world, label], saved[world, label] if label in BASE_ARMS else None,
                                  source_cfg, dataset, item, stream, u) for label in (*BASE_ARMS, 'afree')}
        afree, shared = entries['afree'], entries['shared']
        cfg = afree['cfg']
        assert all(entry['cfg']['warm_checkpoint'] == cfg['warm_checkpoint'] and
                   entry['cfg']['warm_sha256'] == cfg['warm_sha256'] for entry in entries.values())
        assert all(np.array_equal(entry['seconds'][:data.WARM], shared['seconds'][:data.WARM]) for entry in entries.values())
        assert tuple(entries[label]['cfg']['arm']['mode'] for label in BASE_ARMS) == ('shared', 'tied', 'gain')
        warmed = warm_head(source, cfg)
        for group, analysis in analyses:
            _, options, _, _ = analysis
            for label in options['arms']:
                checked = side_arm(analysis, label, afree, source, item, u)
                if label in group:
                    entries[label] = checked
        fixed = {label: (entries[label]['cfg']['arm'], entries[label]['forward'], entries[label]['inference'],
                         entries[label]['trainable'], entries[label]['logical'], entries[label]['stored']) for label in labels}
        if world == worlds[0]:
            design = fixed
            forked, _ = st.load_fork(source, cfg, training)
            warm_profile = profile_warm(shared, training, warmed)
            profiles = {label: profile_arm(label, entries[label], warmed, forked, training) for label in labels}
            u.save(out / 'profiles.json', dict(world=world, stream=stream, warm=warm_profile, main=profiles))
        assert fixed == design
        for label in labels:
            entry = entries[label]
            quality = entry['quality']
            budget = costs(quality['restricted_k'], rare, entry['seconds'], warm_profile['mac'],
                           profiles[label]['first']['mac'], entry['inference'], warm_profile['forward_mac_per_example'],
                           entry['forward'], entry['prior'])
            row = dict(world=world, arm=label, stream=stream, warm_sha256=cfg['warm_sha256'],
                       data_sha256=item['sha'], trainable_params=entry['trainable'], logical_params=entry['logical'],
                       stored_params=entry['stored'], nominal_active_params=entry['active'], **quality, **budget)
            arms[label].append(row)
            world_rows.append(row)
    metrics = (*METRICS, 'trainable_params', 'logical_params', 'stored_params', 'nominal_active_params',
               'infer_mac_per_example', 'train_forward_mac_per_example', 'aux_targets', 'aux_train_matmul_mac',
               'mix_forward_mac', 'forward_mac_full', 'mix_train_matmul_mac', 'warm_seconds', 'mix_seconds',
               'review_seconds', 'aux_seconds')
    means = [dict(arm=label, worlds=len(rows), hit_n=sum(row['hit'] for row in rows),
                  strict_n=sum(row['strict'] for row in rows),
                  **{f'{metric}_{stat}': float(reduce([row[metric] for row in rows]))
                     for metric in metrics for stat, reduce in (('mean', np.mean), ('median', np.median))})
             for label, rows in arms.items()]
    for name, rows in (('world', world_rows), ('by_arm', means), ('paired', list(paired_rows(arms)))):
        report.write_csv(out / f'{name}.csv', rows)
    inputs = dict(source=source.finish(), dataset=dataset.finish(), report=archived_report.finish(),
                  analyses={analysis[0].root.name: analysis[0].finish() for _, analysis in analyses})
    sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    settings = dict(worlds=worlds, command=[sys.executable, *sys.argv], device='cpu', torch=str(torch.__version__),
                    numpy=np.__version__, threads=torch.get_num_threads(), bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    quality='Original confirmation and protection criteria. A miss is charged 384 mix updates and retains a blank confirm_k. Strict also uses the joint and review checks.',
                    samples='Observed training answers through restricted k. Rare uses archived function IDs. Warm examples and auxiliary prompt targets have separate denominators.',
                    arithmetic='ATen mm, addmm and bmm FLOPs divided by two. Update probes include backward. Check first real loss exactly and matrix counts at review rates and forced admission branches. Extrapolate these fixed-shape counts by stage. Auxiliary matrix work comes from the prior ledger.',
                    exclusions='Exclude softmax, scalar operations including Adam, indexing, and initial construction or merging of cached weights. No reported operation counts are hardware counters.',
                    parameters='Main-stage LR-enabled logical trainables. Nominal active hard gain counts one route and includes fixed public gains on a public read. One-sided arms remove the no-op side. Blends count all four gain slots of their active side, including the fixed public slot.',
                    timing='Sum original CPU update clocks and auxiliary step seconds. Charge shared warm and prior work logically per arm. Excludes evaluation, I/O and profiling elapsed time. Archive runs may differ in worker contention.',
                    pairing='Paired world bootstrap in base order. All uses restricted costs; both_hit and both_strict condition on both arms meeting the named condition. Differences are arm minus shared. Ratios divide the paired arm mean by the paired shared mean; omit ratios with zero reference support in any draw.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_compute', inputs=inputs, sources=hashes, settings=settings, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    import universal as u

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--base', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--light', required=True)
    parser.add_argument('--cheap')
    run(parser.parse_args(), u)
