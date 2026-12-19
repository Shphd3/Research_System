"""Q59 shared Adam control with one differentiable QK fold per main batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

import qk_feedback_cost as qc


c, ar, qr, data, side, report = qc.c, qc.ar, qc.qr, qc.data, qc.side, qc.report
core = c.core
WORLDS = qc.WORLDS
SOURCE, DATASET, BASELINE = 'v5/q58a', 'inputs/v5h2', 'q58cost'
CONTROLS = {'shared': ('q58a', 'shared', 'native'), 'recent': ('q58recent', 'kblend', 'channels')}
SEED, DRAWS = 121853, 20_000
INFER_MAC, FOLD_MAC = 1952, 32 * 32 * 24
WARM_ATOL = 5e-6
FIRST = data.WARM + 1
MAIN_STEPS = range(FIRST, data.STEPS + 1)
IDENTITY = ('stream', 'data_sha256', 'warm_sha256', 'prior_sha256')
COMPARE = (*c.METRICS, 'forward_mac_full', 'total_supervision_events_at_k', 'total_supervision_events_full',
           'infer_mac_per_example', 'hit', 'strict')


class FoldedHead(core.Head):
    """Keep the shared parameter layout and the original optimizer dispatch."""

    @classmethod
    def from_shared(cls, original):
        assert original.mode == 'shared'
        with torch.random.fork_rng(devices=[]):
            model = cls(original.width, original.cond_width, dtype=original.Q.dtype, device=original.Q.device)
        model.load_state_dict(original.state_dict(), strict=True)
        return model.train(original.training)

    def fold(self):
        return self.Q[0] @ self.K[0].T

    def read(self, x, w):
        visible, keys, colors, a, b = core.cue_features(x, self.Q.dtype)
        condition = (self.A[a] * self.B[b]) @ self.U
        query = (visible * (1 + condition)) @ w
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.width)
        attention = scores.softmax(dim=1)
        logits = torch.bmm(attention.unsqueeze(1), self.V[colors]).squeeze(1)
        return logits, attention

    def _predict(self, x, group):
        assert group is None
        return self.read(x, self.fold())


def first_batch_audit(original, folded, x, y, archived_loss):
    values = []
    for model in (original, folded):
        logits, attention = model(x)
        loss = F.cross_entropy(logits, y)
        grads = torch.autograd.grad(loss, tuple(getattr(model, key) for key in core.PARAMETERS))
        row = dict(logits=logits, attention=attention, ce=loss, **dict(zip(core.PARAMETERS, grads, strict=True)))
        assert all(torch.isfinite(value).all() for value in row.values())
        values.append(row)
    old, new = values
    assert float(old['ce'].detach()) == float(archived_loss), 'Original first main CE differs from archive'
    return dict(original_ce=float(old['ce'].detach()), folded_ce=float(new['ce'].detach()),
                max_abs={key: float((old[key] - value).detach().abs().max()) for key, value in new.items()})


def profile_batch(model, state, batch, rates, first_ce):
    x = batch[0]
    assert len(x) == data.BATCH == 64
    with torch.no_grad():
        w, conversion = c.profile(model.fold)
        _, inference = c.profile(lambda: model.read(x, w))
        _, forward = c.profile(lambda: model(x))
    assert conversion['mac'] == FOLD_MAC
    assert inference['mac'] == data.BATCH * INFER_MAC
    assert forward['mac'] == data.BATCH * INFER_MAC + FOLD_MAC
    probe, adam = deepcopy(model), deepcopy(state)
    (update, _), training = c.profile(lambda: qr.update_batch(probe, adam, *batch, rates))
    assert float(update['loss']) == first_ce and training['mac'] > forward['mac']
    return dict(conversion=conversion, inference=inference, forward=forward, training=training)


def costs(k, rare, seconds, warm, training_mac, prior):
    zeros = np.zeros(qc.MAIN, dtype=np.int64)
    info = qc.charged_costs(k, rare, seconds, warm, dict(first=dict(mac=training_mac)),
                            INFER_MAC, INFER_MAC, prior, (zeros, zeros, zeros), 0)
    # The update profile already includes the fold and its backward products.
    for key, batches in (('mix_forward_mac', data.MIX), ('main_forward_mac', qc.MAIN),
                         ('forward_mac_at_k', k), ('forward_mac_full', qc.MAIN)):
        info[key] += batches * FOLD_MAC
    return dict(info, train_forward_mac_per_batch=data.BATCH * INFER_MAC + FOLD_MAC,
                train_fold_mac_per_batch=FOLD_MAC, offline_inference_conversion_mac=FOLD_MAC)


def prior_tables(source, cfg, train):
    name = cfg['prior_checkpoint']
    saved = torch.load(source.file(name), map_location='cpu', weights_only=True)
    assert source.used[name] == cfg['prior_checkpoint_sha256']
    assert saved['step'] == data.WARM and saved['targets'] == data.WARM * data.BATCH
    prompts = train[0][:data.WARM, :, 42:44].contiguous().numpy()
    expected = {key: cfg[key] for key in ('world', 'seed', 'stream_sha256', 'warm_sha256')}
    expected.update({key: cfg['arm'][key] for key in ('d', 'c', 'prior')})
    expected['prompt_sha256'] = source.u.digest(prompts)
    assert {key: saved['config'][key] for key in expected} == expected
    tables = tuple(saved['condition'][key] for key in ('A', 'B'))
    assert c.st.prior.condition_hash(*tables) == saved['condition_init_sha256'] == cfg['condition_init_sha256']
    return tables


@torch.no_grad()
def score(model, panel, read):
    """Use the original scorer and independently check clean-answer hits in torch."""
    preds = []

    def evaluate_fn(_, x, group):
        assert group is None
        logits, attention = read(x)
        preds.append(logits.argmax(-1))
        return logits, attention

    rows, scored = qr.score_panel(model, panel, evaluate_fn=evaluate_fn)
    pred = torch.stack(preds)
    clean = panel['y']
    np.testing.assert_array_equal(pred.numpy(), scored['pred'])
    correct = scored['pred'] == clean
    np.testing.assert_array_equal(pred.eq(torch.as_tensor(clean)).numpy(), correct)
    return rows, scored, correct


def score_warm(original, model, panels, recorded, control):
    points, correct, audit = {}, {}, {}
    with torch.no_grad():
        w = model.fold()
    for panel in ar.evaluation_panels(data.WARM):
        actual, old_scores, correct[data.WARM, panel] = score(original, panels[panel], original)
        folded, new_scores, _ = score(model, panels[panel], lambda x: model.read(x, w))
        np.testing.assert_allclose(new_scores['nll'], old_scores['nll'], rtol=0, atol=WARM_ATOL,
                                   err_msg=f'{panel} warm per-example NLL')
        audit[panel] = dict(nll_max_abs=float(np.abs(new_scores['nll'] - old_scores['nll']).max()),
                            answer_disagreements=int(np.count_nonzero(new_scores['pred'] != old_scores['pred'])))
        for native, candidate in zip(actual, folded, strict=True):
            e = native['e']
            key = data.WARM, panel, e
            point = {name: native[name] for name in ('n', *report.STAT_FIELDS)}
            assert point == recorded[key], key
            points[key] = point
            if (panel, e) == ('old_seen', 0):
                for row in (native, candidate):
                    warm_ok = row['accuracy'] >= report.BASE_ACC and row['risk'] <= report.WARM_R
                    assert str(warm_ok) == control['warm_ok'], ('warm threshold', row)
    return points, correct, audit


def verify_checkpoint(path, model, state, number, cfg, u, *, expected=None):
    digest = u.sha(path)
    if expected is not None:
        assert digest == expected['file_sha256'], path
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == number, path
    assert saved['tokens'] == number * data.BATCH, path
    torch.testing.assert_close(saved['model'], model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(saved['optimizer'], state.state_dict(), atol=0, rtol=0)
    assert saved['weights_sha256'] == qr.weights_hash(model), path
    assert saved['canonical_sha256'] == qr.weights_hash(model, canonical=True), path
    stamp = dict(file_sha256=digest, weights_sha256=saved['weights_sha256'], canonical_sha256=saved['canonical_sha256'])
    if expected is not None:
        assert stamp == expected, path
    return stamp


def checkpoint(path, model, state, number, cfg, u):
    qr.checkpoint(path, model, state, number, cfg, lambda dest, blob: torch.save(blob, dest))
    return verify_checkpoint(path, model, state, number, cfg, u)


def snapshot_files(root, u):
    return {path.relative_to(root).as_posix(): u.sha(path) for path in sorted(root.rglob('*')) if path.is_file()}


def open_replay(root, u):
    """Pin the original run using its progress ledger and a read-only file snapshot."""
    root = root.resolve(strict=True)
    files = snapshot_files(root, u)
    path = root / 'progress.jsonl'
    with path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    assert u.sha(path) == files['progress.jsonl']
    progress = side.indexed(rows, lambda row: row['world'], set(WORLDS))
    files['access.json']
    files['src/qk_folded.py']
    worlds = {}
    for world in WORLDS:
        folder = f'w{world}'
        stamps = progress[world]['checkpoints']
        assert stamps.keys() == set(ar.ENDPOINTS.values()), world
        for name, stamp in stamps.items():
            assert files[f'{folder}/{name}.pt'] == stamp['file_sha256'], (world, name)
        worlds[world] = dict(root=root / folder, checkpoints=stamps, trace_sha256=files[f'{folder}/updates.npz'])
    return dict(path=str(root), files=files), worlds


def verify_trace(path, trace):
    """Verify every archived field and return the original update clock."""
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == trace.keys(), path
        for key, actual in trace.items():
            archived = saved[key]
            assert archived.dtype == actual.dtype and archived.shape == actual.shape, (path, key)
            if key == 'step_seconds':
                seconds = archived
                assert np.isfinite(seconds).all() and (seconds >= 0).all(), path
            else:
                # NumPy compares NaN padding by position and all finite entries exactly.
                np.testing.assert_array_equal(actual, archived, err_msg=f'{path}: {key}')
    return seconds


def run_world(out, setup, source_sha, data_sha, record, item, controls, warm, replay=None):
    import universal as u

    source = c.st.Archive(u, SOURCE, 'v5_qk_run')
    dataset = c.st.Archive(u, DATASET, 'v5_qk_evidence')
    assert (source.sha, dataset.sha) == (source_sha, data_sha)
    world = record['world']
    assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']]
    train, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    raw = c.raw_arm(source, record, None, setup, dataset, item, stream, u)
    cfg, prior = raw['cfg'], raw['prior']
    assert (cfg['arm']['mode'], cfg['arm']['d'], cfg['arm']['c']) == ('shared', 32, 32)
    warmed = c.warm_head(source, cfg)
    original, state = qr.start_arm(warmed, cfg, prior_tables=prior_tables(source, cfg, train))
    model = FoldedHead.from_shared(original)
    fork = qr.weights_hash(model)
    shared = controls['shared']
    assert fork == qr.weights_hash(original) == cfg['fork_weight_sha256'] == record['fork_weight_sha256'] == shared['fork_sha256']
    identity = dict(world=world, stream=stream, data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                    prior_sha256=cfg['prior_checkpoint_sha256'])
    warm_seconds = raw['seconds'][:data.WARM]
    assert warm['forward_mac_per_example'] == warmed.budget()['forward_mac_per_example']
    for row in controls.values():
        side.check_fields(row, dict(**identity, warm_examples=data.WARM * data.BATCH,
                                    warm_train_matmul_mac_per_batch=warm['mac'], aux_targets=prior[0],
                                    aux_forward_mac=prior[1], aux_train_matmul_mac=prior[2]))
        np.testing.assert_allclose([float(row['warm_seconds']), float(row['aux_seconds'])],
                                   [warm_seconds.sum(), prior[3]], atol=1e-10, rtol=0)
    if world == WORLDS[0]:
        assert json.loads(json.dumps(c.profile_warm(raw, train, warmed))) == warm
    batch = c.batch_at(train, FIRST)
    diagnostics = first_batch_audit(original, model, *batch[:2], raw['losses'][data.WARM])
    rates = qr.learning_rates(FIRST, cfg['warm'], cfg['arm'])
    profiles = profile_batch(model, state, batch, rates, diagnostics['folded_ce'])
    recorded = report.read_metrics(source.file('train/' + record['dir'] + '/metrics.csv'))
    points, correct, warm_audit = score_warm(original, model, panels, recorded, shared)
    dest = out / f'w{world}'
    dest.mkdir()
    checkpoint_cfg = dict(cfg, contraction='folded')
    updates, stamps = [], {}
    trainable = set()
    for number in MAIN_STEPS:
        rates = qr.learning_rates(number, cfg['warm'], cfg['arm'])
        result, elapsed = qr.update_batch(model, state, *c.batch_at(train, number), rates)
        updates.append(qr.record_update(result, elapsed, rates))
        if number == FIRST:
            assert updates[-1]['loss'] == diagnostics['folded_ce']
        for rate, names in (('lr_q', ('Q', 'K')), ('lr_c', ('A', 'B', 'U')), ('lr_v', ('V',))):
            if rates[rate] != 0:
                trainable.update(names)
        if number in qr.OLD_STEPS:
            with torch.no_grad():
                w = model.fold()
            for panel in ar.evaluation_panels(number):
                rows, _, hits = score(model, panels[panel], lambda x: model.read(x, w))
                points.update({(number, panel, row['e']): {key: value for key, value in row.items() if key != 'e'}
                               for row in rows})
                if number in qr.BOUNDARIES:
                    correct[number, panel] = hits
        if number in ar.ENDPOINTS:
            name = ar.ENDPOINTS[number]
            filename = f'{name}.pt'
            if replay is not None:
                verify_checkpoint(replay['root'] / filename, model, state, number, checkpoint_cfg, u,
                                  expected=replay['checkpoints'][name])
            stamps[name] = checkpoint(dest / filename, model, state, number, checkpoint_cfg, u)
    assert len(updates) == qc.MAIN == 512
    steps = np.asarray(MAIN_STEPS)
    trace = dict(step=steps, tokens=steps * data.BATCH, parameters=np.asarray(core.PARAMETERS),
                 **{key: np.stack([row[key] for row in updates]) for key in updates[0]})
    replay_seconds = None
    if replay is not None:
        path = replay['root'] / 'updates.npz'
        assert u.sha(path) == replay['trace_sha256'], path
        replay_seconds = trace['step_seconds']
        trace['step_seconds'] = verify_trace(path, trace)
    np.savez_compressed(dest / 'updates.npz', **trace)
    quality = ar.acceptance(points, correct)
    assert quality['restricted_k'] == (quality['confirm_k'] if quality['hit'] else data.MIX)
    rare = (train[2] != 0).sum(1).numpy()
    assert not rare[:data.WARM].any() and not rare[qr.JOINT:].any()
    assert (rare[data.WARM:qr.JOINT] == data.MIX_COUNTS[1:].sum()).all()
    seconds = np.r_[warm_seconds, trace['step_seconds']]
    cost = costs(quality['restricted_k'], rare, seconds, warm, profiles['training']['mac'], prior)
    budget = model.budget()
    counts = dict(logical=budget['effective_parameters'], stored=budget['stored_parameters'],
                  active=budget['effective_parameters'], trainable=sum(getattr(model, key).numel() for key in trainable))
    side.check_fields(shared, {column: counts[key] for column, key in
                              (('logical_params', 'logical'), ('stored_params', 'stored'),
                               ('nominal_active_params', 'active'), ('trainable_params', 'trainable'))})
    row = qc.output_row(world, 'folded', 'folded', out.name, 'none', raw, counts, quality, cost, fork)
    row.update(joint_sha256=stamps['joint']['weights_sha256'], final_sha256=stamps['final']['weights_sha256'],
               measured_main_seconds=float(trace['step_seconds'].sum()))
    curves = [dict(**identity, arm='folded', policy='folded', step=step, tokens=step * data.BATCH,
                   panel=panel, e=e, **point) for (step, panel, e), point in points.items()]
    audit = dict(world=world, first=diagnostics, profiles=profiles, warm=warm_audit, checkpoints=stamps)
    if replay is not None:
        audit['replay'] = dict(original_checkpoints=replay['checkpoints'], original_trace_sha256=replay['trace_sha256'],
                               verified_updates=len(updates), replay_main_seconds=float(replay_seconds.sum()),
                               replay_step_seconds=replay_seconds.tolist())
    row = {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
    used = dict(source=source.finish(), dataset=dataset.finish())
    path = dest / 'result.json'
    pending = path.with_suffix('.tmp')
    with pending.open('x', encoding='utf-8') as handle:
        json.dump(dict(row=row, curves=curves, audit=audit, inputs=used), handle, allow_nan=False)
        handle.write('\n')
    pending.rename(path)
    return u.sha(path), stamps


def bind(archive, binding):
    assert Path(binding['path']).resolve() == archive.path.resolve() and binding['sha256'] == archive.sha
    assert all(archive.manifest['files'][key] == sha for key, sha in binding['files'].items())


def bind_worker_files(archive, role, binding, upstream, recent_inputs):
    bind(archive, binding)
    for member, digest in binding['files'].items():
        parent = recent_inputs if role == 'source' and member.startswith('warm/') else upstream
        assert parent[role]['files'][member] == digest, (role, member)
    archive.used.update(binding['files'])


def comparison_rows(rows, controls):
    metrics = list(dict.fromkeys((*COMPARE, *qc.MEAN_METRICS)))
    draws = np.random.default_rng(SEED).integers(len(WORLDS), size=(DRAWS, len(WORLDS)))
    values, paired = {}, []
    for label, group in groups_in_world_order(rows, controls).items():
        table = {metric: np.array([float(row[metric]) for row in group])
                 for metric in metrics if metric not in ('hit', 'strict')}
        for flag in ('hit', 'strict', 'warm_ok'):
            flags = [row[flag] for row in group]
            table[flag] = np.array([float({'True': True, 'False': False}[value] if isinstance(value, str) else value)
                                    for value in flags])
        values[label] = table
    means = [dict(arm=label, n=len(WORLDS), hit_n=int(table['hit'].sum()), strict_n=int(table['strict'].sum()),
                  warm_ok_n=int(table['warm_ok'].sum()), **{key + '_mean': float(table[key].mean()) for key in metrics})
             for label, table in values.items()]
    for label in CONTROLS:
        for metric in COMPARE:
            left, right = values['folded'][metric], values[label][metric]
            favor = 1 if metric in ('hit', 'strict') else -1
            result = c.confirmation.paired_stat(left.tolist(), right.tolist(), draws, favor=favor, ratio=False)
            paired.append(dict(arm='folded', base=label, subset='all', metric=metric, statistic='difference', **result))
    return means, paired


def groups_in_world_order(rows, controls):
    assert tuple(row['world'] for row in rows) == WORLDS
    groups = {'folded': rows}
    for label, design in CONTROLS.items():
        groups[label] = [controls[(world, *design)] for world in WORLDS]
        for row, base in zip(rows, groups[label], strict=True):
            side.check_fields(base, {key: row[key] for key in ('world', *IDENTITY)})
            assert base['hit'] in ('True', 'False') and base['strict'] in ('True', 'False') and base['warm_ok'] in ('True', 'False')
            assert int(base['restricted_k']) == (int(base['confirm_k']) if base['hit'] == 'True' else data.MIX)
            assert bool(base['confirm_k']) == (base['hit'] == 'True')
    return groups


def run(args, u):
    import util

    assert args.name.isidentifier() and args.name not in ('q58a', BASELINE, 'q58recent') and args.workers > 0
    out = u.ROOT / 'analysis' / args.name
    replay_binding, replay_worlds = None, dict.fromkeys(WORLDS)
    if args.replay is not None:
        assert args.replay.isidentifier() and args.replay != args.name
        replay_binding, replay_worlds = open_replay(out.parent / args.replay, u)
        assert out.resolve() != Path(replay_binding['path'])
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = ('um1217_v5_q58a', 'um1217_inputs_v5h2')
    assert assets == tuple(u.registry_id(rel) for rel in (SOURCE, DATASET))
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', assets[0], '--asset', assets[1],
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source = c.st.Archive(u, SOURCE, 'v5_qk_run')
    dataset = c.st.Archive(u, DATASET, 'v5_qk_evidence')
    baseline = c.SealedFiles(u.ROOT / 'analysis' / BASELINE, 'v5_qk_feedback_cost', u)
    setup = u.read(source.file('config.json'))
    qr.validate_config(setup)
    assert setup['data'] == ar.SOURCE_DATASETS['q58a'] == 'v5h2'
    assert tuple(sorted(setup['worlds'])) == tuple(sorted(dataset.manifest['worlds'])) == WORLDS
    assert source.manifest['data_asset'] == dataset.manifest['id'] and source.manifest['data_manifest_sha256'] == dataset.sha
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX, data.REVIEW,
                                                             data.EVAL_ROWS, data.NOISE)
    assert (source.manifest['steps'], source.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    assert source.manifest['panel_order'] == list(qr.PANELS)
    assert source.manifest['old_seen_steps'] == list(qr.OLD_STEPS) and source.manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    assert tuple(baseline.manifest['settings']['worlds']) == WORLDS
    upstream = baseline.manifest['inputs']
    bind(source, upstream['source'])
    bind(dataset, upstream['dataset'])
    recent = c.SealedFiles(u.ROOT / 'analysis/q58recent', 'v5_qk_aggregate', u)
    bind(recent, upstream['analyses']['q58recent'])
    recent_inputs = recent.manifest['inputs']
    bind(source, recent_inputs['source'])
    bind(dataset, recent_inputs['dataset'])
    options = recent.manifest['config']
    assert (options['source'], options['label'], options['feedback'], options['arms']) == ('q58a', 'afree', 'recent', ['kblend'])
    assert tuple(sorted(options['worlds'])) == WORLDS
    paths, hashes = c.sc.copy_sources(out, u, (sys.modules[__name__], *qc.source_modules(u, util)))
    records = side.indexed([row for row in source.manifest['records'] if row['label'] == 'shared'],
                           lambda row: row['world'], set(WORLDS))
    items = side.indexed(dataset.manifest['records'], lambda row: row['world'], set(WORLDS))
    controls = side.indexed([row for row in side.csv_rows(baseline.file('runs.csv'))
                             if (row['run'], row['arm'], row['policy']) in CONTROLS.values()],
                            lambda row: (int(row['world']), row['run'], row['arm'], row['policy']),
                            {(world, *design) for world, design in product(WORLDS, CONTROLS.values())})
    profile = u.read(baseline.file('profiles.json'))
    assert profile['world'] == WORLDS[0] and profile['stream'] == controls[(WORLDS[0], *CONTROLS['shared'])]['stream']
    warm = profile['warm']
    finished = {}
    workers = min(args.workers, len(WORLDS))
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        futures = {pool.submit(run_world, out, setup, source.sha, dataset.sha, records[world], items[world],
                               {key: controls[(world, *design)] for key, design in CONTROLS.items()},
                               warm, replay_worlds[world]): world for world in WORLDS}
        for future in as_completed(futures):
            world = futures[future]
            digest, stamps = future.result()
            finished[world] = digest
            progress.write(json.dumps(dict(utc=qr.utc_now(), world=world, checkpoints=stamps,
                                           result_sha256=digest), allow_nan=False) + '\n')
    rows, curves, audits = [], [], []
    for world in WORLDS:
        path = out / f'w{world}' / 'result.json'
        assert u.sha(path) == finished[world], path
        result = u.read(path)
        assert result['row']['world'] == result['audit']['world'] == world
        rows.append(result['row'])
        curves.extend(result['curves'])
        audits.append(result['audit'])
        for key, archive in (('source', source), ('dataset', dataset)):
            bind_worker_files(archive, key, result['inputs'][key], upstream, recent_inputs)
    means, paired = comparison_rows(rows, controls)
    for name, values in (('runs', rows), ('curves', curves), ('means', means), ('paired', paired)):
        report.write_csv(out / f'{name}.csv', values)
    u.save(out / 'diagnostics.json', dict(warm_profile=warm, worlds=audits))
    inputs = dict(source=source.finish(), dataset=dataset.finish(), baseline=baseline.finish(),
                  recent_manifest=recent.finish())
    if replay_binding is not None:
        inputs['replay'] = replay_binding
        assert snapshot_files(Path(replay_binding['path']), u) == replay_binding['files']
    u.save(out / 'inputs.json', inputs)
    settings = dict(command=[sys.executable, *sys.argv], worlds=WORLDS, device='cpu', dtype='float32',
                    torch=str(torch.__version__), numpy=np.__version__, worker_threads=1, workers=workers,
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    quality='Original warm evaluation and acceptance criteria. A miss costs the full mixed phase.',
                    arithmetic='One differentiable fold per main update. Inference fold is a separate one-off cost per frozen model. Update MACs include backward. Warm and prior costs are charged from the archive.',
                    timing='Main QR update clocks exclude scoring, profiling, and checkpoint I/O. Controls retain their recorded clocks.')
    if replay_binding is not None:
        settings['replay'] = args.replay
        settings['timing'] += ' Replay charges the pinned original update clocks and records replay clocks in diagnostics.'
    u.save(out / 'settings.json', settings)
    c.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_folded', sources=hashes, inputs=inputs, settings=settings, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    import universal as u

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--replay', help='completed Q59 worker run to verify and reuse for update clocks')
    return run(parser.parse_args(argv), u)


if __name__ == '__main__':
    main()
