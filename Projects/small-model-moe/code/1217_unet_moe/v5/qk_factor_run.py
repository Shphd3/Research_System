"""Train Q74 adapters on sealed V5 worlds using the native frozen rows model."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qk_align_probe as align
import qk_factor as factor


bridge, data, qr, report, standard = align.bridge, align.data, align.qr, align.report, align.standard
ARM_FIELDS = {'label', 'table', 'read', 'lr', 'router_lr', 'init', 'guard', 'prior', 'site'}


def validate_config(cfg):
    """Validate the fixed archive CLI schema and arm compatibility before creating output."""
    assert cfg.keys() == bridge.CONFIG_FIELDS
    assert all(cfg[key].isidentifier() for key in ('warm_run', 'warm_label', 'prior_run'))
    worlds = cfg['worlds']
    assert isinstance(worlds, list) and worlds and all(type(world) is int for world in worlds)
    assert len(set(worlds)) == len(worlds)
    labels = []
    for arm in cfg['arms']:
        assert arm.keys() == ARM_FIELDS and arm['label'].isidentifier()
        assert arm['table'] in factor.TABLES and arm['read'] in factor.READS
        assert arm['site'] in ('all', 'first') and arm['prior'] in ('causal', 'permuted')
        assert arm['init'] in factor.INITIALIZATIONS[arm['read']]
        assert type(arm['guard']) is bool and (not arm['guard'] or arm['read'] in factor.LEARNED)
        assert all(type(arm[key]) in (int, float) and math.isfinite(arm[key]) and arm[key] >= 0
                   for key in ('lr', 'router_lr'))
        labels.append(arm['label'])
    assert labels and len(set(labels)) == len(labels)


def compact_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith('backbone.')}


def restore_compact(model, state):
    full = model.state_dict()
    assert state.keys() == {key for key in full if not key.startswith('backbone.')}
    model.load_state_dict(full | state, strict=True)


def verify_clock(optimizer, writes):
    if writes:
        bridge.verify_clock(optimizer, writes)
    else:
        assert not optimizer.state


@torch.no_grad()
def verify_warm(base, model, panels):
    oracle = model.read == 'oracle'
    private_parity = oracle and model.init == 'identity'
    if model.read in factor.LEARNED:
        assert model.gate_grid().argmax(-1).eq(0).all(), 'Initial gate must select public on all visible cue pairs'
    if oracle:
        bank = model.coefficients()
        expected_bank = torch.full_like(bank, 0. if private_parity else -1.)
        expected_bank[0].zero_()
        torch.testing.assert_close(bank, expected_bank, atol=0., rtol=0., msg='Oracle initial coefficients differ')
    for panel in panels.values():
        for e, x in enumerate(panel['x']):
            logits, mass = bridge.predictions(base, x, bf16=True, native=True)
            expected = logits[:, standard.COLORS], mass
            public = torch.zeros(len(x), dtype=torch.long) if oracle else None
            torch.testing.assert_close(factor.evaluate(model, x, public), expected, atol=0., rtol=0.)
            if oracle and (e == 0 or private_parity):
                torch.testing.assert_close(factor.evaluate(model, x, panel['e'][e]), expected, atol=0., rtol=0.)
            if private_parity:
                for route in range(1, factor.ROUTES):
                    forced = torch.full_like(public, route)
                    torch.testing.assert_close(factor.evaluate(model, x, forced), expected, atol=0., rtol=0.)
    return dict(warm_parity=not oracle or private_parity, public_parity=True,
                heldout_private_route_step0_parity_guaranteed=private_parity if oracle else None)


@torch.no_grad()
def route_diagnostics(model, panel, device, identity):
    """Stratify after dispatch. Four-read posterior conditions on the clean panel answer."""
    rows = []
    if model.read == 'direct':
        return rows
    for e, x in enumerate(panel['x']):
        x = x.to(device)
        rule = panel['e'][e].to(device) if model.read == 'oracle' else None
        posterior = None
        if model.read == 'four':
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits, _, log_gate, picked = model(x, training_read=True)
            _, posterior = factor.answer_terms(logits, torch.as_tensor(panel['y'][e], device=device).long(), log_gate)
        elif model.read == 'blend':
            log_gate = model.gate(model.condition(x)).log_softmax(-1)
            picked = log_gate.argmax(-1)
        else:
            log_gate, picked = None, rule
        counts = (picked[:, None] == torch.arange(factor.ROUTES, device=device)).sum(0).tolist()
        prior = log_gate.exp().mean(0).tolist() if log_gate is not None else [None] * factor.ROUTES
        mass = posterior.mean(0).tolist() if posterior is not None else [None] * factor.ROUTES
        margin = None if log_gate is None else float(-log_gate.topk(2, dim=-1).values.diff(dim=-1).mean())
        for route in range(factor.ROUTES):
            rows.append(dict(**identity, e=e, route=route, n=len(x), selected=counts[route],
                             mean_prior=prior[route], mean_clean_answer_posterior=mass[route], mean_log_margin=margin))
    return rows


def checkpoint(path, model, optimizer, build, cfg, step, writes, panels, snapshots, engine, u, telemetry):
    verify_clock(optimizer, writes)
    weights = compact_state(model)
    state = engine.snapshot(optimizer.state_dict())
    payload = dict(adapter=weights, optimizer=state, config=cfg, step=step, writes=writes,
                   tokens=step * data.BATCH, rng=engine.snapshot(telemetry.store_rng('cuda')))
    torch.save(payload, path)
    digest = u.sha(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('config', 'step', 'writes', 'tokens', 'adapter', 'optimizer'):
        standard.assert_state_equal(saved[key], payload[key], key)
    restored = build().eval()
    restore_compact(restored, saved['adapter'])
    opt = factor.optimizer_for(restored, cfg['arm'])
    opt.load_state_dict(saved['optimizer'])
    verify_clock(opt, writes)
    standard.assert_state_equal(compact_state(restored), weights)
    standard.assert_state_equal(engine.snapshot(opt.state_dict()), state)
    assert qr.weights_hash(restored.backbone) == cfg['warm_sha256']
    if model.read in factor.LEARNED:
        with torch.no_grad():
            torch.testing.assert_close(restored.gate_grid(), model.gate_grid(), atol=0., rtol=0.)
    for name in qr.PANELS:
        _, raw = qr.score_panel(restored, panels[name], evaluate_fn=factor.evaluate)
        coordinate, expected = snapshots[name][-1]
        assert coordinate == step
        for key, values in raw.items():
            np.testing.assert_array_equal(values, expected[key])
    assert u.sha(path) == digest
    return dict(file_sha256=digest, adapter_sha256=standard.state_hash(weights, u), writes=writes)


def train_arm(dest, cfg, base, prior_tables, lookup, warm, prior_record, training, panels, engine, u, telemetry):
    dest.mkdir(parents=True)
    arm = cfg['arm']
    tables, permutation = bridge.select_tables(prior_tables, arm['prior'], cfg['seed'])
    cfg = dict(cfg, permutation=permutation, prior_file=prior_record['file'],
               prior_file_sha256=prior_record['file_sha256'], condition_init_sha256=bridge.prior.condition_hash(*tables))
    u.save(dest / 'config.json', cfg)

    def build():
        return factor.Factor(base, tables, lookup, arm, cfg['seed'])

    model = build().eval()
    parity = verify_warm(base, model, panels)
    optimizer = factor.optimizer_for(model, arm)
    device = base.pos_emb.device
    x, y = (values.to(device) for values in training[:2])
    group = training[2].to(device) if model.read == 'oracle' else None
    snapshots = {name: [] for name in qr.PANELS}
    metrics, routing, gates, traces, events = [], [], [], [], []
    stamps = {}
    evaluation_seconds = 0.
    writes, updates_before = 0, 0

    def observe(step):
        nonlocal evaluation_seconds
        started = perf_counter()
        model.eval()
        identity = dict(step=step, tokens=step * data.BATCH)
        if model.read in factor.LEARNED:
            with torch.no_grad():
                gates.append((step, model.gate_grid().cpu().numpy()))
        selected = qr.PANELS if step in qr.BOUNDARIES else qr.PANELS[:1]
        for name in selected:
            points, raw = qr.score_panel(model, panels[name], evaluate_fn=factor.evaluate)
            snapshots[name].append((step, raw))
            metrics.extend(dict(**identity, panel=name, **row) for row in points)
            routing.extend(route_diagnostics(model, panels[name], device, dict(**identity, panel=name)))
        evaluation_seconds += perf_counter() - started

    observe(data.WARM)
    started = perf_counter()
    for step in range(data.WARM + 1, data.STEPS + 1):
        model.train()
        begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        host = perf_counter()
        begin.record()
        e = group[step - 1] if group is not None else None
        result = factor.update(model, optimizer, x[step - 1], y[step - 1], e)
        finish.record()
        events.append((begin, finish))
        elapsed = perf_counter() - host
        writes += int(result['admitted'] > 0)
        if step == qr.JOINT:
            updates_before = writes
        traces.append(dict(step=step, tokens=step * data.BATCH, adam_steps=writes, host_step_seconds=elapsed, **result))
        if step in qr.OLD_STEPS:
            observe(step)
        if step in (qr.JOINT, data.STEPS):
            name = 'joint' if step == qr.JOINT else 'final'
            stamps[name] = checkpoint(dest / f'{name}.pt', model, optimizer, build, cfg, step, writes,
                                      panels, snapshots, engine, u, telemetry)
    torch.cuda.synchronize(device)
    main_wall = perf_counter() - started
    gpu = np.asarray([begin.elapsed_time(finish) / 1000 for begin, finish in events])
    trace = {key: np.stack([torch.as_tensor(row[key]).detach().cpu().numpy() for row in traces]) for key in traces[0]}
    trace['gpu_step_seconds'] = gpu
    assert all(np.isfinite(values).all() for values in trace.values())
    np.testing.assert_array_equal(trace['adam_steps'], (trace['admitted'] > 0).cumsum())
    np.savez_compressed(dest / 'updates.npz', **trace)
    if routing:
        report.write_csv(dest / 'routing.csv', routing)
    if gates:
        steps, values = zip(*gates, strict=True)
        log_prior = np.stack(values)
        np.savez_compressed(dest / 'gate_grid.npz', step=steps, log_prior=log_prior,
                            probabilities=np.exp(log_prior), selected=log_prior.argmax(-1),
                            a_tokens=np.arange(data.PAIR_WORDS) + 71, b_tokens=np.arange(data.PAIR_WORDS) + 83)
    qr.write_snapshots(dest / 'snapshots.npz', panels, snapshots)
    report.write_csv(dest / 'metrics.csv', metrics)
    with np.load(dest / 'snapshots.npz', allow_pickle=False) as raw:
        points, correctness = report.recount(raw, report.read_metrics(dest / 'metrics.csv'))
    quality = report.run_metrics(points, correctness)
    strict = (all(quality[k] for k in ('warm_ok', 'gate_mix', 'gate_post', 'hit', 'tail_post_ok'))
              and quality['tail_joint_worst_accuracy'] >= report.TAIL_ACC
              and quality['tail_joint_worst_risk'] <= report.TAIL_R)
    assert qr.weights_hash(base) == qr.weights_hash(model.backbone) == cfg['warm_sha256']
    budget = model.budget()
    accounting = dict(mix_writes=updates_before, review_writes=writes - updates_before, adam_steps=writes,
                      admitted_mixed=int(trace['admitted'][:data.MIX].sum()),
                      admitted_review=int(trace['admitted'][data.MIX:].sum()),
                      warm_targets=data.WARM * data.BATCH, main_targets=len(traces) * data.BATCH,
                      warm_gpu_seconds=float(warm['gpu_step_seconds'].sum()),
                      warm_host_step_seconds=float(warm['host_step_seconds'].sum()),
                      prior_targets=prior_record['auxiliary_targets'], prior_seconds=prior_record['step_seconds'],
                      prior_parameters=prior_record['trainable_parameters'],
                      prior_forward_mac=prior_record['auxiliary_forward_mac'],
                      prior_train_matmul_mac=prior_record['auxiliary_train_matmul_mac'],
                      warm_forward_mac=data.WARM * data.BATCH * standard.budget(base)['forward_mac_per_example'],
                      main_forward_mac=len(traces) * data.BATCH * budget['train_forward_mac_per_example'],
                      main_gpu_seconds=float(gpu.sum()), main_host_step_seconds=float(trace['host_step_seconds'].sum()),
                      main_wall_seconds=main_wall, evaluation_seconds=evaluation_seconds)
    u.save(dest / 'metrics.json', dict(config=cfg, budget=budget, accounting=accounting, prior=prior_record,
                                      checkpoints=stamps, run_metrics=quality, strict=strict, **parity))
    identity = dict(world=cfg['world'], label=arm['label'], stream_sha256=cfg['stream_sha256'], warm_sha256=cfg['warm_sha256'])
    record = dict(**identity, dir=dest.name, **parity, **stamps)
    run = dict(**identity, **{k: v for k, v in arm.items() if k != 'label'}, **budget, **accounting, **quality,
               **parity, strict=strict)
    curves = [dict(**identity, inference='oracle' if model.read == 'oracle' else 'hard', **row) for row in metrics]
    return record, run, curves


def run(tag, config_path):
    import engine
    import telemetry
    import universal as u
    import util

    started = perf_counter()
    assert tag.isidentifier()
    config_sha = u.sha(config_path)
    cfg = u.read(config_path)
    validate_config(cfg)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, out / 'config.json')
    warm_rel, prior_rel = ('v5/' + cfg[key] for key in ('warm_run', 'prior_run'))
    bridge.check_assets(out, u, [u.registry_id(rel) for rel in (warm_rel, prior_rel)], 'source_access.json')
    warm, replay = (bridge.Archive(u, rel) for rel in (warm_rel, prior_rel))
    warm_cfg, prior_cfg = (archive.read('config.json') for archive in (warm, replay))
    standard.validate_config(warm_cfg)
    qr.validate_config(prior_cfg)
    warm_arm, = (arm for arm in warm_cfg['arms'] if arm['label'] == cfg['warm_label'])
    arch = standard.architecture(warm_arm)
    assert (arch['dim'], arch['heads'], arch['span']) == (64, 4, 5)
    assert warm_arm['layout'] == 'rows'
    assert warm_cfg['data'] == prior_cfg['data'] and warm_cfg['seed_offset'] == prior_cfg['seed_offset']
    rel = 'inputs/' + warm_cfg['data']
    bridge.check_assets(out, u, [u.registry_id(rel)], 'data_access.json')
    corpus = bridge.Archive(u, rel)
    assert corpus.manifest['kind'] == 'v5_qk_evidence'
    fields = ('span', 'vocab', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(corpus.manifest[key] for key in fields) == (standard.SPAN, data.VOCAB, data.BATCH, data.WARM,
                                                           data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    for archive in (warm, replay):
        manifest = archive.manifest
        assert manifest['kind'] == 'v5_qk_run'
        assert manifest['data_asset'] == corpus.asset and manifest['data_manifest_sha256'] == corpus.manifest_sha
        assert (manifest['steps'], manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
        assert manifest['panel_order'] == list(qr.PANELS)
        assert manifest['old_seen_steps'] == list(qr.OLD_STEPS) and manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    index = {row['world']: row for row in corpus.manifest['records']}
    assert len(index) == len(corpus.manifest['records']) and index.keys() == set(corpus.manifest['worlds'])
    assert set(cfg['worlds']) <= index.keys() & set(warm_cfg['worlds']) & set(prior_cfg['worlds'])
    receipts = {name: u.sha(out / name) for name in ('source_access.json', 'data_access.json')}
    sources = align.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_qk_factor.py'), Path(factor.__file__).resolve(), Path(engine.__file__).resolve(),
                 Path(telemetry.__file__).resolve()):
        sources[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    settings = dict(command=[sys.executable, *sys.argv], architecture=arch, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    bf16_native=True, fp32_adapter=True, graph=False, deterministic=True, tf32=False,
                    config_validation='Exact top-level and arm fields, unique integer worlds and arm identifiers, finite nonnegative rates, enumerated reads, tables, sites and priors. Guard and cancel require learned routing. Identity is available for every read. Neutral and rule IDs are oracle-only.',
                    initialization='Oracle route 0 always has zero correction. Identity starts each private route at zero. Neutral starts all three at exactly (-1, -1) without noise to subtract both matching factors from the query source.',
                    learned_gate_initialization='Initialize the linear gate on CPU in float32 with the world seed, independently of the private draw. Weights are normal with mean 0 and standard deviation 0.01. Bias is log(0.55 / 0.45) + log(3) for route 0 and zero for private routes. Move the initialized gate to the backbone device.',
                    warm_verification='Oracle verifies the forced public route on every panel row and actual dispatch on public rows. Identity oracle also verifies private routes on every panel row. warm_parity covers the deployed start across the panels and is false for neutral. Private-route parity is guaranteed only for identity oracle. Step 0 metrics always use actual dispatch at the warm boundary.',
                    objective='Observed color CE. Four-read uses a marginal over four independent color distributions. Guard masks the entire per-example gradient and divides by the original batch size. No backbone or auxiliary-loss updates.',
                    diagnostics='Panel allocations use rule only after learned dispatch. Four-read posterior here uses the clean panel answer for diagnosis. Deployed metrics use one hard branch. Direct uses one shared modulation.',
                    accounting='MAC is one multiply-accumulate. Native forward charges all FFN expert matrices under causal-triangle or full-square attention conventions. Theoretical Top-2 is a separate estimate. Main forward MAC includes skipped-write batches and excludes backward, Adam, evaluation, and scalar operations. Nominal active counts use two selected FFN experts, one row from each of A and B, and the applicable correction slots. Lookup storage is listed separately.')
    u.save(out / 'settings.json', settings)
    records, runs, curves = [], [], []
    needs_lookup = any(arm['table'] != 'role' for arm in cfg['arms'])
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for world in cfg['worlds']:
            item = index[world]
            filename = f'w{world}.npz'
            assert item['file'] == filename and item['sha'] == corpus.manifest['files'][filename]
            training, panels, stream = qr.read_world(corpus.file(filename), item['sha'], u)
            seed = world + warm_cfg['seed_offset']
            expected = dict(world=world, seed=seed, data=warm_cfg['data'], data_manifest_sha256=corpus.manifest_sha,
                            data_file_sha256=item['sha'], stream_sha256=stream)
            base, warm_updates, warm_record = bridge.load_warm(warm, expected, warm_arm, device)
            base.eval().requires_grad_(False)
            tables, prior_record = bridge.load_prior(replay, world, seed, stream, training[0])
            lookup_record = None
            if needs_lookup:
                lookups, details, cost = align.build_lookup_tables(base, training[0], seed)
                path = out / 'lookup' / filename
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, methods=align.TABLE_METHODS, association_methods=align.ASSOCIATIONS,
                                    tables=torch.stack([lookups[name] for name in align.TABLE_METHODS]).numpy(),
                                    **{key: value.numpy() for key, value in details.items()})
                lookup_record = dict(file=path.relative_to(out).as_posix(), sha256=u.sha(path), cost=cost,
                                     calibration_sha256=u.digest(training[0][:align.probe.CALIBRATION_BATCHES].numpy()))
            for arm in cfg['arms']:
                name = f'w{world}_{arm["label"]}'
                lookup = None if arm['table'] == 'role' else lookups[arm['table']]
                arm_cfg = dict(expected, arm=arm, warm_sha256=warm_record['warm_sha256'], warm=warm_record,
                               lookup=None if lookup is None else lookup_record)
                record, row, series = train_arm(out / 'train' / name, arm_cfg, base, tables, lookup, warm_updates,
                                                prior_record, training, panels, engine, u, telemetry)
                records.append(record)
                runs.append(row)
                curves.extend(series)
                progress.write(json.dumps(record, allow_nan=False) + '\n')
                print(world, arm['label'], 'verified', flush=True)
    report.write_csv(out / 'runs.csv', runs)
    report.write_csv(out / 'curves.csv', curves)
    for archive in (warm, replay, corpus):
        archive.verify()
    assert u.sha(config_path) == u.sha(out / 'config.json') == config_sha
    assert all(u.sha(Path(path)) == u.sha(out / 'src' / Path(path).name) == sha for path, sha in sources.items())
    u.check_files(out, receipts)
    inputs = dict(warm=warm.identity(), prior=replay.identity(), data=corpus.identity())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(id=u.registry_id('analysis/' + tag), kind='v5_qk_factor_run', config_sha256=config_sha,
                     inputs=inputs, sources=sources, access_sha256=receipts, settings=settings, records=records,
                     data_asset=corpus.asset, data_manifest_sha256=corpus.manifest_sha, steps=data.STEPS,
                     tokens_per_arm=data.STEPS * data.BATCH, panel_order=qr.PANELS, old_seen_steps=qr.OLD_STEPS,
                     other_panel_steps=qr.BOUNDARIES, elapsed_seconds=perf_counter() - started))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    args = parser.parse_args(argv)
    return run(args.tag, args.config)


if __name__ == '__main__':
    main()
