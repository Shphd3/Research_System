"""Continue Q4f from sealed V5 backbone and prompt-prior checkpoints.

Run from the project directory with python v5/qk_bridge_run.py TAG CONFIG.
Outputs live under analysis/TAG. Update coordinates include the archived
warmup. Bridge optimizer clocks count only updates after the fork.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qk_bridge
import qk_data as data
import qk_prior as prior
import qk_report as report
import qk_role_evidence as evidence
import qk_run as qr
import qk_standard as standard


CONFIG_FIELDS = {'worlds', 'warm_run', 'warm_label', 'prior_run', 'arms'}
ARM_FIELDS = {'label', 'mode', 'site', 'channels', 'train_base', 'train_tables', 'prior', 'rates'}
UPDATE_FIELDS = ('ce', 'aux', 'total', 'grad_norm', 'loads', 'base_lr', 'host_step_seconds', 'gpu_step_seconds')
MAIN_STEPS = data.STEPS - data.WARM


def validate_config(cfg):
    assert cfg.keys() == CONFIG_FIELDS
    assert all(cfg[key].isidentifier() for key in ('warm_run', 'warm_label', 'prior_run'))
    worlds = cfg['worlds']
    assert type(worlds) is list and all(type(world) is int for world in worlds)
    assert len(worlds) == len(set(worlds)) > 0
    labels = []
    for arm in cfg['arms']:
        assert arm.keys() == ARM_FIELDS and arm['label'].isidentifier()
        qk_bridge.validate_adapter(arm['mode'], arm['site'], arm['channels'], train_base=arm['train_base'])
        assert arm['prior'] in ('causal', 'permuted')
        assert type(arm['train_base']) is type(arm['train_tables']) is bool
        groups = {'adapter'}
        if arm['mode'] in qk_bridge.TRAINED_GATE_MODES:
            groups.add('gate')
        if arm['train_base']:
            groups.add('base')
        if arm['train_tables']:
            groups.add('tables')
        assert arm['rates'].keys() == groups
        assert all(type(lr) in (int, float) and math.isfinite(lr) and lr >= 0 for lr in arm['rates'].values())
        labels.append(arm['label'])
    assert len(labels) == len(set(labels)) > 0


class Archive:
    """Pin one manifest and verify only the members used by this comparison."""

    def __init__(self, u, rel):
        self.u = u
        self.root = u.ROOT / rel
        self.asset = u.registry_id(rel)
        manifest_path = self.root / 'manifest.json'
        self.manifest_sha = u.sha(manifest_path)
        self.manifest = u.read(manifest_path)
        assert self.manifest['id'] == self.asset
        self.members = {}

    def file(self, name):
        expected = self.manifest['files'][name]
        path = self.root / name
        if name not in self.members:
            assert self.u.sha(path) == expected, path
            self.members[name] = expected
        return path

    def read(self, name):
        return self.u.read(self.file(name))

    def identity(self):
        return dict(asset=self.asset, root=str(self.root), manifest_sha256=self.manifest_sha, files=self.members)

    def verify(self):
        assert self.u.sha(self.root / 'manifest.json') == self.manifest_sha
        self.u.check_files(self.root, self.members)


def find_prior(archive, world):
    """Find the unique sealed causal replay among this world's d32/c32 runs."""
    pattern = f'prior/w{world}_d32_c32_*/config.json'
    candidates = []
    for name in sorted(archive.manifest['files']):
        if Path(name).match(pattern) and Path(name).parts[0] == 'prior':
            cfg = archive.read(name)
            if cfg['prior']['kind'] == 'causal':
                candidates.append((Path(name).parent.as_posix(), cfg))
    assert len(candidates) == 1, (world, 'expected one causal prior', candidates)
    return candidates[0]


def verify_prior(saved, cfg, metrics, *, world, seed, stream, prompt_sha, file_sha):
    """Verify both the logit-model tables and the applied conditioning tables."""
    assert saved['config'] == cfg
    assert (cfg['world'], cfg['seed'], cfg['d'], cfg['c'], cfg['version']) == (world, seed, 32, 32, 1)
    assert cfg['stream_sha256'] == stream and cfg['prompt_sha256'] == prompt_sha
    spec = cfg['prior']
    prior.validate_spec(spec)
    assert spec['kind'] == 'causal' and metrics['prior'] == spec and metrics['version'] == 1
    assert saved['step'] == metrics['step'] == data.WARM
    assert saved['targets'] == metrics['auxiliary_targets'] == data.WARM * data.BATCH
    assert metrics['file_sha256'] == file_sha
    for key, digest_key in (('model', 'trained_sha256'), ('condition', 'condition_init_sha256')):
        state = saved[key]
        assert state.keys() == {'A', 'B'}
        tables = state['A'], state['B']
        assert all(t.shape == (12, 32) and t.dtype == torch.float32 and torch.isfinite(t).all() for t in tables)
        assert prior.condition_hash(*tables) == saved[digest_key] == metrics[digest_key]
    assert saved['initial_sha256'] == metrics['initial_sha256']
    return tables


def select_tables(tables, kind, seed):
    if kind == 'causal':
        return tables, None
    rng = torch.Generator(device='cpu').manual_seed(seed + prior.RELABEL_SEED_OFFSET)
    indices = tuple(torch.randperm(data.PAIR_WORDS, generator=rng) for _ in range(2))
    return tuple(table[index] for table, index in zip(tables, indices, strict=True)), [i.tolist() for i in indices]


def load_prior(archive, world, seed, stream, x):
    directory, cfg = find_prior(archive, world)
    filename = directory + '/prior_v1.pt'
    saved = torch.load(archive.file(filename), map_location='cpu', weights_only=True)
    metrics = archive.read(directory + '/metrics.json')
    prompts = x[:data.WARM, :, 42:44].contiguous().numpy()
    tables = verify_prior(saved, cfg, metrics, world=world, seed=seed, stream=stream,
                          prompt_sha=archive.u.digest(prompts), file_sha=archive.members[filename])
    return tables, dict(metrics, file=filename, config=cfg)


def load_warm(archive, expected, arm, device):
    world, label = expected['world'], arm['label']
    directory = f'train/w{world}_{label}'
    record, = (r for r in archive.manifest['records'] if (r['world'], r['label']) == (world, label))
    assert record['dir'] == f'w{world}_{label}' and record['stream_sha256'] == expected['stream_sha256']
    cfg = archive.read(directory + '/config.json')
    assert all(cfg[key] == value for key, value in expected.items())
    assert cfg['arm'] == dict(arm, mode='standard', c=arm['hidden'])
    assert cfg['graph'] is True and cfg['bf16'] is True
    arch = standard.architecture(arm)
    assert arm['layout'] == 'rows'
    assert (arch['dim'], arch['depth'], arch['experts'], arch['balance']) == (64, 3, 4, 'aux')
    filename = directory + '/warm.pt'
    saved = torch.load(archive.file(filename), map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == data.WARM
    assert saved['tokens'] == data.WARM * data.BATCH and saved['coordinate'] == 'completed_optimizer_updates'
    assert standard.state_hash(saved['model'], archive.u) == saved['state_sha256']
    backbone = standard.make_model(cfg['arm'], cfg['seed'], device)
    backbone.load_state_dict(saved['model'], strict=True)
    assert qr.weights_hash(backbone) == saved['weights_sha256'] == saved['canonical_sha256']
    assert saved['weights_sha256'] == cfg['warm_sha256'] == record['warm_sha256']
    with np.load(archive.file(directory + '/updates.npz'), allow_pickle=False) as d:
        np.testing.assert_array_equal(d['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(d['tokens'], d['step'] * data.BATCH)
        warm = {key: d[key][:data.WARM] for key in (*UPDATE_FIELDS, 'qk_lr', 'vo_lr')}
    return backbone, warm, dict(warm_sha256=cfg['warm_sha256'], state_sha256=saved['state_sha256'],
                               file=filename, file_sha256=archive.members[filename])


def make_bridge(backbone, tables, arm, seed, *, role_features=None):
    model = qk_bridge.Bridge(backbone, *tables, arm['mode'], site=arm['site'], channels=arm['channels'],
                             seed=seed, train_base=arm['train_base'], train_tables=arm['train_tables'])
    model.depth, model.experts = backbone.depth, backbone.experts
    if role_features is not None:
        assert role_features.shape == model.role_features.shape
        with torch.no_grad():
            model.role_features.copy_(role_features)
    return model


def make_optimizer(model, rates):
    named = model.optimizer_groups()
    assert named.keys() == rates.keys()
    device = next(model.parameters()).device
    groups = []
    for name, params in named.items():
        for decay in (0., .1) if name == 'base' else (0.,):
            block = [p for p in params if name != 'base' or (p.ndim >= 2) == (decay != 0)]
            if block:
                groups.append(dict(name=name, params=block, scale=rates[name], weight_decay=decay,
                                   lr=torch.tensor(rates[name], dtype=torch.float32, device=device)))
    gpu = device.type == 'cuda'
    return torch.optim.AdamW(groups, lr=1., betas=(.9, .95), eps=1e-8, fused=gpu, capturable=gpu)


def main_segment(x, y):
    assert len(x) == len(y) == data.STEPS
    return x[data.WARM:], y[data.WARM:], [1.] * MAIN_STEPS


@torch.no_grad()
def predictions(model, x, *, bf16, native=False):
    """Use the native evaluation chunk size and return full-vocabulary logits."""
    device = next(model.parameters()).device
    logits, weights = [], []
    for block in x.split(192):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            trace = model(block.to(device), last=True, trace=True)
            mass = standard.position_attention(model, trace) if native else trace['attention']
        logits.append(trace['logits'].float().cpu())
        weights.append(mass.cpu())
    return torch.cat(logits), torch.cat(weights)


def evaluate(model, x, group=None, *, bf16=True):
    assert group is None
    logits, weights = predictions(model, x, bf16=bf16)
    return logits[:, standard.COLORS].contiguous(), weights


def verify_warm(backbone, model, panels):
    for panel in qr.PANELS:
        for x in panels[panel]['x']:
            expected = predictions(backbone, x, bf16=True, native=True)
            torch.testing.assert_close(predictions(model, x, bf16=True), expected, atol=0, rtol=0)


def verify_clock(optimizer, count):
    params = [p for group in optimizer.param_groups for p in group['params']]
    assert set(optimizer.state) == set(params)
    assert all(int(optimizer.state[p]['step'].item()) == count for p in params)


def verify_final(path, cfg, backbone, tables, model, optimizer, panels, snapshots, engine, u):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == data.STEPS
    assert saved['tokens'] == data.STEPS * data.BATCH and saved['coordinate'] == 'completed_optimizer_updates'
    restored = make_bridge(backbone, tables, cfg['arm'], cfg['seed']).eval()
    restored.load_state_dict(saved['model'], strict=True)
    restored_opt = make_optimizer(restored, cfg['arm']['rates'])
    restored_opt.load_state_dict(saved['optimizer'])
    verify_clock(restored_opt, MAIN_STEPS)
    standard.assert_state_equal(engine.snapshot(restored.state_dict()), engine.snapshot(model.state_dict()))
    standard.assert_state_equal(engine.snapshot(restored_opt.state_dict()), engine.snapshot(optimizer.state_dict()))
    assert qr.weights_hash(restored) == saved['weights_sha256'] == saved['canonical_sha256']
    assert standard.state_hash(saved['model'], u) == saved['state_sha256']
    for panel in qr.PANELS:
        _, scored = qr.score_panel(restored, panels[panel], evaluate_fn=evaluate)
        step, expected = snapshots[panel][-1]
        assert step == data.STEPS
        for key, value in scored.items():
            np.testing.assert_array_equal(value, expected[key])


def write_updates(dest, warm, main, rates, telemetry):
    from events import ObjectiveEvents

    updates = {key: np.concatenate((warm[key], main[key])) for key in UPDATE_FIELDS}
    steps = np.arange(1, data.STEPS + 1)
    main_lr = {f'lr_{name}': np.float32(lr) * main['base_lr'] for name, lr in rates.items()}
    np.savez_compressed(dest / 'updates.npz', step=steps, tokens=steps * data.BATCH, **updates,
                        warm_qk_lr=warm['qk_lr'], warm_vo_lr=warm['vo_lr'],
                        main_step=steps[data.WARM:], **main_lr)
    writer = ObjectiveEvents(dest)
    try:
        for step in sorted(qr.EVENT_STEPS):
            i = step - 1
            extra = {'grad_norm': float(updates['grad_norm'][i])}
            if step <= data.WARM:
                extra.update(qk_lr=float(warm['qk_lr'][i]), vo_lr=float(warm['vo_lr'][i]))
            else:
                extra.update({key: float(values[i - data.WARM]) for key, values in main_lr.items()})
            writer.log(step, step * data.BATCH, data.BATCH, float(updates['ce'][i]),
                       float(updates['base_lr'][i]), extra=extra,
                       guide={'balance': (float(updates['aux'][i]), standard.BALANCE_COEF['aux'])})
    finally:
        writer.close()
    return telemetry.check_events(dest, data.STEPS, data.STEPS * data.BATCH)


def train_arm(dest, cfg, backbone, tables, warm, warm_record, prior_record, x, y, panels, engine, u, telemetry,
              *, role_evidence=None):
    started = perf_counter()
    dest.mkdir()
    arm, seed = cfg['arm'], cfg['seed']
    applied, permutation = select_tables(tables, arm['prior'], seed)
    role_features = None
    if arm['mode'] in evidence.FEATURES:
        calibration, calibration_record = role_evidence
        role_features = evidence.feature_table(calibration, arm['mode'])
        cfg = dict(cfg, role_evidence=calibration_record, role_features_sha256=u.digest(role_features.numpy()))
    model = make_bridge(backbone, applied, arm, seed, role_features=role_features).eval()
    cfg = dict(cfg, condition_init_sha256=prior.condition_hash(model.A, model.B),
               prior_file=prior_record['file'], prior_file_sha256=prior_record['file_sha256'],
               permutation=permutation, fork_weights_sha256=qr.weights_hash(model))
    u.save(dest / 'config.json', cfg)
    verify_warm(backbone.eval(), model, panels)
    print(dest.name, 'warm replay verified', flush=True)
    optimizer = make_optimizer(model, arm['rates'])
    snapshots = {panel: [] for panel in qr.PANELS}
    rows, checkpoints = [], {}
    eval_seconds = 0.

    def observe(step):
        nonlocal eval_seconds
        if step in qr.OLD_STEPS:
            begin = perf_counter()
            model.eval()
            selected = qr.PANELS if step in qr.BOUNDARIES else qr.PANELS[:1]
            for panel in selected:
                metrics, scores = qr.score_panel(model, panels[panel], evaluate_fn=evaluate)
                snapshots[panel].append((step, scores))
                rows.extend(dict(step=step, tokens=step * data.BATCH, panel=panel, **row) for row in metrics)
            model.train()
            eval_seconds += perf_counter() - begin
            print(dest.name, 'eval', step, flush=True)
        if step in (qr.JOINT, data.STEPS):
            name = 'joint' if step == qr.JOINT else 'final'
            verify_clock(optimizer, step - data.WARM)
            checkpoints[name] = standard.save_checkpoint(dest / (name + '.pt'), model, optimizer, step,
                                                          cfg, engine, u, telemetry)

    observe(data.WARM)
    main, main_wall = standard.train_segment(model, optimizer, *main_segment(x, y), graph=True, bf16=True,
                                             start=data.WARM, observe=observe)
    began = perf_counter()
    verify_final(dest / 'final.pt', cfg, backbone, applied, model, optimizer, panels, snapshots, engine, u)
    assert qr.weights_hash(backbone) == cfg['warm_sha256']
    if not arm['train_base']:
        assert qr.weights_hash(model.backbone) == cfg['warm_sha256']
    if not arm['train_tables']:
        assert prior.condition_hash(model.A, model.B) == cfg['condition_init_sha256']
    verification_seconds = perf_counter() - began
    qr.write_snapshots(dest / 'snapshots.npz', panels, snapshots)
    with (dest / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=qr.METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with np.load(dest / 'snapshots.npz', allow_pickle=False) as raw:
        points, correctness = report.recount(raw, report.read_metrics(dest / 'metrics.csv'))
    results = report.run_metrics(points, correctness)
    strict = (all(results[key] for key in ('warm_ok', 'gate_mix', 'gate_post', 'hit', 'tail_post_ok'))
              and results['tail_joint_worst_accuracy'] >= .95 and results['tail_joint_worst_risk'] <= .10)
    u.save(dest / 'events.json', write_updates(dest, warm, main, arm['rates'], telemetry))
    budget = model.budget()
    warm_seconds = float(warm['gpu_step_seconds'].sum())
    step_seconds = float(main['gpu_step_seconds'].sum())
    throughput = MAIN_STEPS * data.BATCH / step_seconds
    u.save(dest / 'metrics.json', dict(config=cfg, step=data.STEPS, tokens=data.STEPS * data.BATCH,
           warm_steps=data.WARM, main_steps=MAIN_STEPS, warm_reused=True, warm=warm_record, prior=prior_record,
           checkpoints=checkpoints, budget=budget, run_metrics=results, strict=strict,
           warm_step_seconds=warm_seconds, step_gpu_seconds=step_seconds, main_step_seconds=step_seconds,
           main_tokens_per_second=throughput, main_wall_seconds=main_wall, evaluation_seconds=eval_seconds,
           verification_seconds=verification_seconds, arm_elapsed_seconds=perf_counter() - started))
    row = dict(world=cfg['world'], **arm, data=cfg['data'], stream=cfg['stream_sha256'],
               warm_sha=cfg['warm_sha256'], condition_init_sha256=cfg['condition_init_sha256'],
               params=budget['effective_parameters'], stored_params=budget['stored_parameters'],
               trainable_params=budget['trainable_parameters'], nominal_active_params=budget['nominal_active_parameters'],
               forward_mac=budget['forward_mac_per_example'], step_gpu_seconds=step_seconds,
               warm_step_gpu_seconds=warm_seconds, main_tokens_per_second=throughput,
               prior_targets=prior_record['auxiliary_targets'], prior_params=prior_record['trainable_parameters'],
               prior_step_seconds=prior_record['step_seconds'], prior_forward_mac=prior_record['auxiliary_forward_mac'],
               prior_train_matmul_mac=prior_record['auxiliary_train_matmul_mac'],
               prior_final_loss=prior_record['final_loss'], prior_final_accuracy=prior_record['final_accuracy'],
               **results, strict=strict)
    row['rates'] = json.dumps(arm['rates'], sort_keys=True)
    record = dict(world=cfg['world'], label=arm['label'], dir=dest.name, stream_sha256=cfg['stream_sha256'],
                  warm_sha256=cfg['warm_sha256'], **checkpoints)
    if role_features is not None:
        assert u.digest(model.role_features.cpu().numpy()) == cfg['role_features_sha256']
        record.update(role_evidence=calibration_record, role_features_sha256=cfg['role_features_sha256'])
        if arm['mode'] in evidence.GATES:
            with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
                probabilities = model.gate(model.role_features).softmax(-1).float().cpu().numpy()
            path = dest / 'role_probabilities.npz'
            np.savez_compressed(path, token_ids=np.arange(backbone.vocab), probabilities=probabilities)
            record['role_probabilities_sha256'] = u.sha(path)
    print(dest.name, 'final reload verified', 'strict', strict, flush=True)
    return record, row


def calibrate_world(out, backbone, training_x, expected, warm_record, warm_manifest_sha, u):
    table, cost = evidence.calibrate(backbone, training_x, expected['seed'])
    relative = f"role_evidence/w{expected['world']}.npz"
    path = out / relative
    np.savez_compressed(path, **{key: value.numpy() for key, value in table.items()})
    record = dict(**expected, warm=warm_record, warm_manifest_sha256=warm_manifest_sha,
                  file=relative, file_sha256=u.sha(path), cost=cost,
                  calibration_input_sha256=u.digest(training_x[:evidence.CALIBRATION_BATCHES].numpy()),
                  permutation_seed=expected['seed'] + evidence.SEED_OFFSET,
                  schema=dict(version=1, statistics=list(evidence.STATISTICS), features=evidence.FEATURES,
                              examples='First 16 batches of old training x only',
                              sal='Mean KL from the original full-vocabulary prediction to single-token deletion',
                              freq='Natural log of query occurrences',
                              echo='Fraction of occurrences also present in any visible record field',
                              standardized='Population mean and standard deviation across present token types',
                              std_floor=evidence.STD_FLOOR, absent='Zero raw and standardized statistics',
                              salience_donors='Source token IDs aligned with present_ids',
                              cost='Setup only. Seconds include the baseline check and statistics. Per-example training MACs exclude calibration.'))
    u.save(path.with_suffix('.json'), record)
    return table, record


def check_assets(out, u, assets, filename):
    flags = [value for asset in assets for value in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / filename).resolve())], cwd=u.REPO, check=True)


def run(tag, config_path):
    import universal as u
    import engine
    import events
    import per_layer
    import pyramid
    import qk_rows
    import telemetry
    import util

    started = perf_counter()
    assert tag.isidentifier()
    cfg = u.read(config_path)
    validate_config(cfg)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, out / 'config.json')
    assert u.read(out / 'config.json') == cfg
    warm_rel, prior_rel = ('v5/' + cfg[key] for key in ('warm_run', 'prior_run'))
    check_assets(out, u, [u.registry_id(rel) for rel in (warm_rel, prior_rel)], 'source_access.json')
    warm = Archive(u, warm_rel)
    replay = Archive(u, prior_rel)
    assert warm.manifest['kind'] == replay.manifest['kind'] == 'v5_qk_run'
    warm_cfg, prior_cfg = warm.read('config.json'), replay.read('config.json')
    assert set(cfg['worlds']) <= set(warm_cfg['worlds']) & set(prior_cfg['worlds'])
    warm_arm, = (arm for arm in warm_cfg['arms'] if arm['label'] == cfg['warm_label'])
    data_name = warm_cfg['data']
    assert data_name == prior_cfg['data'] and data_name.isidentifier()
    data_rel = 'inputs/' + data_name
    check_assets(out, u, [u.registry_id(data_rel)], 'data_access.json')
    corpus = Archive(u, data_rel)
    assert warm.manifest['data_manifest_sha256'] == replay.manifest['data_manifest_sha256'] == corpus.manifest_sha
    assert warm.manifest['data_asset'] == replay.manifest['data_asset'] == corpus.asset
    assert corpus.manifest['kind'] == 'v5_qk_evidence'
    fields = ('span', 'vocab', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(corpus.manifest[key] for key in fields) == (standard.SPAN, data.VOCAB, data.BATCH, data.WARM,
                                                            data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    index = {row['world']: row for row in corpus.manifest['records']}
    assert len(index) == len(corpus.manifest['records']) and index.keys() == set(corpus.manifest['worlds'])
    assert set(cfg['worlds']) <= index.keys()

    needs_evidence = any(arm['mode'] in evidence.FEATURES for arm in cfg['arms'])
    if needs_evidence:
        (out / 'role_evidence').mkdir()
    modules = (qk_bridge, qk_rows, standard, qr, qr.core, data, prior, report, evidence,
               u, util, engine, events, telemetry, per_layer, pyramid)
    paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
    src = out / 'src'
    src.mkdir()
    sources = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[str(path)]
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda', 0)
    props = torch.cuda.get_device_properties(device)
    u.save(out / 'environment.json', dict(started=qr.utc_now(), command=[sys.executable, *sys.argv],
           cwd=str(Path.cwd()), config_sha256=u.sha(out / 'config.json'), python=platform.python_version(),
           platform=platform.platform(), torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
           gpu=props.name, gpu_memory=props.total_memory, device=str(device), graph=True, bf16=True,
           float32_matmul_precision=torch.get_float32_matmul_precision()))
    train = out / 'train'
    train.mkdir()
    records, rows = [], []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, torch.cuda.device(device), \
            torch.cuda.stream(torch.cuda.Stream(device=device)):
        for world in cfg['worlds']:
            seed = world + warm_cfg['seed_offset']
            assert seed == world + prior_cfg['seed_offset']
            item = index[world]
            filename = f'w{world}.npz'
            assert item['file'] == filename and item['sha'] == corpus.manifest['files'][filename]
            training, panels, stream = qr.read_world(corpus.file(filename), item['sha'], u)
            expected = dict(world=world, seed=seed, data=data_name, data_manifest_sha256=corpus.manifest_sha,
                            data_file_sha256=item['sha'], stream_sha256=stream)
            backbone, warm_updates, warm_record = load_warm(warm, expected, warm_arm, device)
            tables, prior_record = load_prior(replay, world, seed, stream, training[0])
            role_evidence = None
            if needs_evidence:
                role_evidence = calibrate_world(out, backbone, training[0], expected, warm_record, warm.manifest_sha, u)
                evidence.verify_coverage(role_evidence[0], training[0])
                for panel in panels.values():
                    evidence.verify_coverage(role_evidence[0], panel['x'])
            x, y = (field.to(device) for field in training[:2])
            del training
            for arm in cfg['arms']:
                name = f'w{world}_{arm["label"]}'
                arm_cfg = dict(expected, arm=arm, graph=True, bf16=True, warm_sha256=warm_record['warm_sha256'])
                record, row = train_arm(train / name, arm_cfg, backbone, tables, warm_updates, warm_record,
                                        prior_record, x, y, panels, engine, u, telemetry, role_evidence=role_evidence)
                records.append(record)
                rows.append(row)
                progress.write(json.dumps(dict(utc=qr.utc_now(), **record, strict=row['strict'])) + '\n')
    assert len(records) == len(cfg['worlds']) * len(cfg['arms'])
    report.write_csv(out / 'runs.csv', rows)
    for archive in (warm, replay, corpus):
        archive.verify()
    assert all(u.sha(path) == u.sha(src / path.name) == sources[str(path)] for path in paths)
    inputs = dict(warm=warm.identity(), prior=replay.identity(), data=corpus.identity())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(id=u.registry_id('analysis/' + tag), kind='v5_qk_bridge_run', finished=qr.utc_now(),
                     elapsed_seconds=perf_counter() - started, records=records, inputs=inputs, sources=sources,
                     data_asset=corpus.asset, data_manifest_sha256=corpus.manifest_sha, steps=data.STEPS,
                     tokens_per_arm=data.STEPS * data.BATCH, panel_order=qr.PANELS,
                     old_seen_steps=qr.OLD_STEPS, other_panel_steps=qr.BOUNDARIES))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    args = cli.parse_args()
    run(args.tag, args.config)
