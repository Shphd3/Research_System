"""Run paired natural-language continuation on one CUDA device in FP32."""
import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import random as python_random
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import nat_data as data
from nat_gain import CONDITIONED, MODES, ROUTED, NaturalGain, views


FIELDS = {'lm', 'seed', 'hook', 'draw', 'batch', 'mix', 'review', 'train_start', 'test_start', 'test_rows',
          'eval_steps', 'arms'}
VIEWS = ('hidden', 'pca', 'random', 'sae', 'scores', 'prefix')
TB_BUCKETS = ('all', 'common', 'tail_first', 'tail_seen')
ASSETS = ('inputs/dclm', 'remote/n10e/results', 'remote/n11a/results')
EXPOSURES = ('inputs', 'answers', 'tails', 'tail_targets_present', 'tail_inputs')


def validate_config(cfg):
    assert cfg.keys() == FIELDS and cfg['hook'] == 'G'
    assert Path(cfg['lm']).name == cfg['lm'] and cfg['lm'] not in ('', '.', '..')
    assert all(type(cfg[key]) is int and cfg[key] > 0 for key in ('batch', 'mix', 'review', 'test_rows'))
    steps = cfg['eval_steps']
    assert steps == sorted(set(steps)) and all(type(step) is int for step in steps)
    assert steps[0] == 0 and steps[-1] == cfg['mix'] + cfg['review']
    labels = set()
    for arm in cfg['arms']:
        assert arm.keys() == {'label', 'mode', 'view', 'routes', 'lr'}
        label, mode, view = (arm[key] for key in ('label', 'mode', 'view'))
        assert label.isidentifier() and label not in labels and label != 'src'
        labels.add(label)
        assert mode in MODES and mode != 'frozen', 'step 0 provides the frozen control'
        assert view in VIEWS if mode in CONDITIONED else view == 'none'
        if mode in ROUTED:
            assert arm['routes'] >= 2
        required = {'gain'} if mode in ('static', 'linear', *ROUTED) else set()
        if mode in ('shared', 'shared_route'):
            required.add('shared')
        if mode in ROUTED:
            required.add('gate')
        assert required <= arm['lr'].keys() <= {'shared', 'gain', 'gate'}
        assert all(math.isfinite(lr) and lr >= 0 for lr in arm['lr'].values())
        assert any(arm['lr'][name] > 0 for name in required)
    assert labels


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ids(rows, device):
    return torch.as_tensor(rows.astype(np.int64), device=device)


def pca16(hidden):
    matrix = hidden.flatten(0, 1).double()
    center = matrix.mean(0)
    centered = matrix - center
    _, vectors = torch.linalg.eigh(centered.T @ centered)
    return center.float(), vectors[:, -16:].flip(1).contiguous().float()


def normalization(value):
    matrix = value.flatten(0, 1).double()
    mean = matrix.mean(0)
    scale = (matrix - mean).square().mean().sqrt()
    assert torch.isfinite(mean).all() and torch.isfinite(scale) and scale > 0
    return mean.float(), scale.float()


def raw_view(context, name, basis, encoders):
    if name in ('sae', 'random'):
        return views(context, name, encoder=encoders[name])
    if name == 'pca':
        return views(context, name, basis=basis)
    return views(context, name)


@torch.no_grad()
def calibrate_features(base, rows, batch, names, encoders, out, device):
    assert rows.shape == (data.CALIBRATION_ROWS, data.SPAN) and rows.dtype == np.uint16
    calibration = NaturalGain(base, 'frozen')
    contexts = [calibration.encode(part) for part in ids(rows, device).split(batch)]
    basis = pca16(torch.cat([context.G for context in contexts]))
    statistics = {}
    saved = dict(pca_center=basis[0].cpu().numpy(), pca_vectors=basis[1].cpu().numpy(),
                 calibration_line=np.arange(data.CALIBRATION_ROWS))
    for name in names:
        pieces = [raw_view(context, name, basis, encoders) for context in contexts]
        columns = pieces[0][1]
        mean, scale = normalization(torch.cat([value for value, _ in pieces]))
        statistics[name] = mean, scale
        saved.update({name + '_mean': mean.cpu().numpy(), name + '_scale': scale.cpu().numpy(),
                      name + '_names': np.asarray(columns)})
    np.savez(out / 'features.npz', **saved)
    return basis, statistics


def logits_for(arm, x, view, basis, statistics, encoders):
    context = arm.encode(x)
    features = None
    if view != 'none':
        raw, _ = raw_view(context, view, basis, encoders)
        mean, scale = statistics[view]
        features = (raw - mean) / scale
    return arm.decode(context, features)['logits']


def per_position_ce(logits, target):
    return F.cross_entropy(logits.flatten(0, 1), target.reshape(-1), reduction='none').reshape_as(target)


@torch.no_grad()
def evaluate(forward, held, batch):
    chunks = []
    first = None
    for rows in held.split(batch):
        logits = forward(rows[:, :-1])
        loss = per_position_ce(logits, rows[:, 1:])
        assert logits.dtype == loss.dtype == torch.float32
        if first is None:
            first = logits.cpu()
        chunks.append(loss.cpu().numpy())
    values = np.concatenate(chunks)
    assert values.shape == (len(held), data.SPAN) and np.isfinite(values).all()
    return values, first


def build_arm(base, arm_cfg, statistics, seed):
    name = arm_cfg['view']
    width = 0 if name == 'none' else len(statistics[name][0])
    arm = NaturalGain(base, arm_cfg['mode'], feature_dim=width, routes=arm_cfg['routes'], seed=seed)
    groups = arm.optimizer_groups()
    for group in groups:
        group['lr'] = arm_cfg['lr'][group['name']]
    optimizer = torch.optim.AdamW(groups, betas=(.9, .95), eps=1e-8, weight_decay=0., foreach=False)
    return arm, optimizer


def trainables(arm):
    return {name: p for name, p in arm.named_parameters() if p.requires_grad}


def save_checkpoint(path, arm, optimizer, cfg, arm_cfg, progress, references, engine, telemetry):
    for state in optimizer.state.values():
        assert int(state['step'].item()) == progress['step']
    payload = dict(weights=trainables(arm), optimizer=optimizer.state_dict(), config=cfg, arm=arm_cfg,
                   progress=progress, references=references, rng=telemetry.store_rng('cuda'))
    torch.save(engine.snapshot(payload), path)


@torch.no_grad()
def verify_final(path, base, cfg, arm_cfg, statistics, progress, references, expected_logits, first, predict):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['progress'], saved['references']) == (cfg, arm_cfg, progress, references)
    restored, restored_optimizer = build_arm(base, arm_cfg, statistics, cfg['seed'])
    params = trainables(restored)
    assert params.keys() == saved['weights'].keys()
    for name, value in saved['weights'].items():
        param = params[name]
        assert value.shape == param.shape and value.dtype == param.dtype and torch.isfinite(value).all()
        param.copy_(value)
    restored_optimizer.load_state_dict(saved['optimizer'])
    assert restored_optimizer.state
    assert all(int(s['step'].item()) == progress['step'] for s in restored_optimizer.state.values())
    restored.eval()
    torch.testing.assert_close(predict(restored, first).cpu(), expected_logits, rtol=0, atol=0)


def train_arm(dest, base, arm_cfg, cfg, stream, held, masks, native, basis, statistics, encoders,
              references, emit, u, engine, telemetry):
    from torch.utils.tensorboard import SummaryWriter

    dest.mkdir()
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    label, view = arm_cfg['label'], arm_cfg['view']
    arm, optimizer = build_arm(base, arm_cfg, statistics, cfg['seed'])
    predict = lambda model, x: logits_for(model, x, view, basis, statistics, encoders)
    forward = lambda x: predict(arm, x)
    params = trainables(arm)
    frozen = {name: p for name, p in arm.model.named_parameters() if not p.requires_grad}
    ref_params = dict(base.named_parameters())
    assert all(torch.equal(p, ref_params[name]) for name, p in arm.model.named_parameters())
    base_total = sum(p.numel() for p in base.parameters())
    added = sum(p.numel() for name, p in params.items() if not name.startswith('model.'))
    dictionary = 0
    if view in ('sae', 'random'):
        encoder = encoders[view]
        dictionary = sum(p.numel() for p in (encoder.encoder, encoder.b_dec, encoder.b_enc))
    nominal_active = base_total - 3 * 2 * 2 * 256 * 256 + added + dictionary
    budget = dict(base_total=base_total, trainable=sum(p.numel() for p in params.values()), added=added,
                  dictionary_encoder=dictionary, nominal_active=nominal_active)
    u.save(dest / 'budget.json', budget)
    emit('arm_init', arm=label, budget=budget)
    totals = dict.fromkeys(EXPOSURES, 0)
    trace, summaries, losses, steps = [], [], [], []
    optimizer_seconds = 0.
    marks = set(cfg['eval_steps'])
    device = held.device
    final_logits = None
    checkpoints = {}
    end_step = cfg['mix'] + cfg['review']
    with SummaryWriter(str(dest / 'tensorboard')) as writer:
        def assess(step):
            arm.eval()
            values, first_logits = evaluate(forward, held, cfg['batch'])
            if step == 0:
                torch.testing.assert_close(first_logits, native[1], rtol=0, atol=0)
                np.testing.assert_array_equal(values, native[0])
            losses.append(values)
            steps.append(step)
            elapsed = perf_counter() - started
            for stats in data.bucket_stats(values, masks):
                summaries.append(dict(arm=label, step=step, **stats,
                                      optimizer_seconds=optimizer_seconds, wall_seconds=elapsed,
                                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                      **{key + '_total': count for key, count in totals.items()}))
                if stats['bucket'] in TB_BUCKETS and stats['nll'] is not None:
                    writer.add_scalar('eval/' + stats['bucket'], stats['nll'], step)
            writer.flush()
            emit('eval', arm=label, step=step, optimizer_seconds=optimizer_seconds, **totals)
            arm.train()
            return first_logits

        assess(0)
        for step, x, y, keep, exposure in stream:
            assert step == len(trace) + 1
            begin, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            wall_start = perf_counter()
            begin.record()
            x_device, y_device = ids(x, device), ids(y, device)
            valid = torch.as_tensor(keep, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(x_device)
            labels = y_device.masked_fill(~valid, -100)
            ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
            ce.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., foreach=False, error_if_nonfinite=True)
            optimizer.step()
            finish.record()
            finish.synchronize()
            seconds = begin.elapsed_time(finish) / 1000
            wall_seconds = perf_counter() - wall_start
            ce_value, grad_value = float(ce.detach()), float(norm)
            assert math.isfinite(ce_value) and math.isfinite(seconds) and seconds >= 0
            del logits, ce, norm
            for key, value in exposure.items():
                totals[key] += value
            optimizer_seconds += seconds
            clip = min(1., 1. / (grad_value + 1e-6))
            trace.append(dict(step=step, phase='mix' if step <= cfg['mix'] else 'review', **exposure,
                              **{key + '_total': count for key, count in totals.items()}, ce=ce_value,
                              grad_norm=grad_value, clip=clip, step_seconds=seconds, step_wall_seconds=wall_seconds))
            writer.add_scalar('train/ce', ce_value, step)
            writer.add_scalar('tokens/train_ce', ce_value, totals['inputs'])
            if step in marks:
                first_logits = assess(step)
                if step == end_step:
                    final_logits = first_logits
            if step in (cfg['mix'], end_step):
                progress = dict(step=step, **totals, optimizer_seconds=optimizer_seconds)
                name = 'mix.pt' if step == cfg['mix'] else 'final.pt'
                save_checkpoint(dest / name, arm, optimizer, cfg, arm_cfg, progress, references, engine, telemetry)
                checkpoints[name] = u.sha(dest / name)
    assert steps == cfg['eval_steps'] and len(trace) == end_step
    assert totals['inputs'] == end_step * cfg['batch'] * data.SPAN
    assert all(torch.equal(p, ref_params[name]) for name, p in frozen.items())
    verify_final(dest / 'final.pt', base, cfg, arm_cfg, statistics, progress, references, final_logits,
                 held[:cfg['batch'], :-1], predict)
    write_csv(dest / 'trace.csv', trace)
    np.savez_compressed(dest / 'losses.npz', step=np.asarray(steps), loss=np.stack(losses))
    u.save(dest / 'finish.json', dict(checkpoints=checkpoints, progress=progress, wall_seconds=perf_counter() - started,
           peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
           peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, reload_matches=True))
    return summaries, [totals[key] for key in EXPOSURES]


def load_encoders(sae_dir, model_spec, cfg, device, u):
    from topk_sae import TopKSAE
    from sae_collect import WIDTH

    path = sae_dir / 'final.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config'] == u.read(sae_dir / 'config.json')
    assert u.read(sae_dir / 'metrics.json')['checkpoint'] == u.sha(path)
    provenance = saved['config']['provenance']
    assert provenance['source'] == model_spec and provenance['hook'] == cfg['hook'] == 'G'
    assert saved['config']['seed'] == cfg['seed']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        sae = TopKSAE(256, WIDTH, 16)
        sae.load_state_dict(saved['model'], strict=True)
        torch.random.default_generator.manual_seed(cfg['seed'])
        random_dict = TopKSAE(256, WIDTH, 16, sae.b_dec)
    return {key: model.to(device).eval().requires_grad_(False)
            for key, model in (('sae', sae), ('random', random_dict))}


def run(tag, cfg_path):
    import universal as u
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import subprocess

    assert tag.isidentifier()
    cfg = u.read(cfg_path)
    validate_config(cfg)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(cfg_path, out / 'config.json')
    assert u.read(out / 'config.json') == cfg
    flags = [arg for path in ASSETS for arg in ('--asset', u.registry_id(path))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    dclm, sae_dir, model_spec, inputs = sae_collect.assets(u, cfg, out)
    src = out / 'src'
    src.mkdir()
    names = ('nat_data', 'nat_gain', 'universal', 'util', 'sae_collect', 'sae_step', 'per_layer', 'pyramid',
             'phase_layout', 'joint_query', 'engine', 'probe_capture', 'topk_sae', 'telemetry')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in names)]
    sources = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[str(path)]
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    python_random.seed(cfg['draw'])
    np.random.seed(cfg['draw'])
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
           device=str(device), gpu=torch.cuda.get_device_name(device), dtype='float32', tf32=False,
           deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    base = probe_capture.load_model(model_spec)
    assert base.dim == base.hidden == 256 and base.span == data.SPAN
    original = engine.fingerprint(base)
    encoders = load_encoders(sae_dir, model_spec, cfg, device, u)
    train, index, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False)
                            for name in ('train.npy', 'train_index.npy', 'groups.npy'))
    assert train.shape[1] == data.SPAN + 1 and groups.shape == (base.vocab,)
    pools, spans, audit = data.select_documents(train, index, cfg)
    stream_rows, stream_index = pools['train']
    held_rows, held_index = pools['test']
    stream = list(data.updates(stream_rows, groups, cfg))
    expected_totals = [sum(update[-1][key] for update in stream) for key in EXPOSURES]
    masks = data.test_masks(held_rows, groups, batch=cfg['batch'])
    np.savez_compressed(out / 'test_masks.npz', **masks, line=np.arange(*spans['test']), index=held_index)
    stream_identity = dict(train=dict(span=spans['train'], sha256=u.digest(stream_rows, stream_index)),
                           test=dict(span=spans['test'], sha256=u.digest(held_rows, held_index)),
                           deduplication=audit, reserved_span=[0, data.RESERVED_END],
                           calibration_sha256=u.digest(train[:data.CALIBRATION_ROWS], index[:data.CALIBRATION_ROWS]))
    u.save(out / 'stream.json', stream_identity)
    used = sorted({arm['view'] for arm in cfg['arms']} - {'none'})
    basis, statistics = calibrate_features(base, train[:data.CALIBRATION_ROWS, :-1], cfg['batch'], used, encoders, out, device)
    held = ids(held_rows, device)
    native = evaluate(lambda x: base(x)['logits'], held, cfg['batch'])
    np.savez_compressed(out / 'native_step0.npz', step=np.asarray([0]), loss=native[0][None])
    references = dict(model=model_spec, base_fingerprint=original, inputs=inputs,
                      features_sha256=u.sha(out / 'features.npz'), stream_sha256=u.sha(out / 'stream.json'),
                      test_masks_sha256=u.sha(out / 'test_masks.npz'))
    u.save(out / 'references.json', references)
    summaries = []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **row):
            progress.write(json.dumps(dict(event=event, **row), allow_nan=False) + '\n')
        for arm in cfg['arms']:
            table, totals = train_arm(out / arm['label'], base, arm, cfg, stream, held, masks, native,
                                      basis, statistics, encoders, references, emit, u, engine, telemetry)
            assert totals == expected_totals and engine.fingerprint(base) == original
            summaries.extend(table)
        write_csv(out / 'summary.csv', summaries)
        for location, identity in inputs.items():
            directory = Path(location)
            assert u.sha(directory / 'manifest.json') == identity['manifest_sha256']
            u.check_files(directory, identity['files'])
        for path in paths:
            assert u.sha(path) == u.sha(src / path.name) == sources[str(path)]
        emit('seal', arms=len(cfg['arms']))
    settings = dict(inputs='All input positions count in both phases.', answers='All positions in mix, common targets in review.',
                    tails='Effective tail answers. tail_targets_present also counts masked review targets.',
                    elapsed='optimizer_seconds sums CUDA update events including encode and feature extraction. Wall clock is separate.',
                    calibration='First 32 original pretraining documents. PCA16 on G in FP64. Per-view channel means and one centered RMS.',
                    nominal_active='Base parameters minus nominal unselected FFN matrices plus QK adapter extras and used dictionary encoder.',
                    losses='step [K], loss float32 [K,test_rows,256], unmasked held-out CE in original row order.',
                    checkpoint='Only trainable weights, optimizer, config, progress, frozen references, and RNG at mix/final.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_natural_qk_continuation', config=cfg, references=references, sources=sources, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    args = cli.parse_args()
    run(args.tag, args.config)
