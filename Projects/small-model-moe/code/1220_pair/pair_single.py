"""Train one d384 V7 LoopA arm on a single H100."""

import argparse
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

import compat
import h100_progress
import runner
import single
import train_v7


ARMS = ('base', 'unet2')
EVAL_BATCH = 16


def model_config(source, arch, arm):
    cfg = train_v7.model_config(source, arch)
    cfg['stride'] = arch.config(arm)['stride']
    return cfg


def build_model(arch, cfg):
    class RunnerLoopA(arch.LoopA):
        def forward(self, ids, targets=None, eval_window=None):
            # The runner's evaluation path requests only the native window.
            result, auxiliary = super().forward(ids, targets)
            if targets is None:
                return result, auxiliary
            return result, {'ntp': float(result.detach())}

    return RunnerLoopA(cfg)


def train(source, arch, name, data, out):
    from torch.utils.tensorboard import SummaryWriter

    started = time.perf_counter()

    def stage(label):
        print(f'{name} {label} elapsed={time.perf_counter() - started:.2f}s', flush=True)

    cfg = model_config(source, arch, name)
    steps, seq, mb = cfg['steps'], cfg['seq'], cfg['micro_batch']
    accum = cfg['global_batch'] // mb
    effective, raw = runner.token_counts(cfg['global_batch'], seq)
    paths = {file: data / file for file in ('train.bin', 'val.npy', 'tok_bucket.npy')}
    stage('hashing frozen sources and data')
    source_paths = (source.__file__, arch.__file__, inspect.getfile(source.build_opt_v5),
                    inspect.getfile(source.build_opt_v5.__globals__['FastMuonUpdater']),
                    inspect.getfile(source.FastGroupedSwiGLUMoE), runner.__file__, single.__file__,
                    train_v7.__file__, compat.__file__, h100_progress.__file__, __file__)
    config = dict(parent=single.PARENT, model=cfg, arms=[name], autocast='bfloat16', accum=accum,
                  eval_batch=EVAL_BATCH, effective_tokens_per_update=effective, raw_tokens_per_update=raw,
                  data_sha256={file: runner.digest(path) for file, path in paths.items()},
                  source_sha256={Path(path).name: runner.digest(Path(path)) for path in source_paths})
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Run configuration, source or data changed since startup')
    else:
        runner.write_json(config_path, config)

    stage('loading data')
    device = torch.device('cuda:0')
    train_mm = np.memmap(paths['train.bin'], dtype=np.uint16, mode='r')
    n_rows = len(train_mm) // seq
    train_rows = train_mm[:n_rows * seq].reshape(n_rows, seq)
    val = np.load(paths['val.npy'])
    buckets = torch.from_numpy(np.load(paths['tok_bucket.npy'])).to(device, dtype=torch.long)
    sampler = runner.Sampler(n_rows, mb, cfg['seed'])
    stage('initializing and hashing CPU parameters')
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    model = build_model(arch, cfg)
    initial_sha = single.parameter_digest(model)
    stage('moving model to GPU and building optimizers')
    model.to(device)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    arm = runner.Arm(model, adam, muon, runner.capture_rng())

    rolling, smoke_path = out / 'checkpoint.pt', out / 'smoke.json'
    completed = 0
    if rolling.exists():
        stage('loading checkpoint')
        saved = runner.load_checkpoint(rolling)
        if saved['config'] != config:
            raise ValueError('Checkpoint and run configuration differ')
        completed, smoke = saved['step'], saved['smoke']
        if smoke['initial_model_sha256'] != initial_sha:
            raise ValueError('Checkpoint and current CPU initialization differ')
        sampler.load_state_dict(saved['sampler'])
        np.random.set_state(saved['numpy_rng'])
        arm.load_state_dict(saved['arms'][name])
        del saved
        if not smoke_path.exists():
            runner.write_json(smoke_path, smoke)
    stage(f'ready at update {completed}')
    if completed == steps:
        return

    segment = f'from_{completed:06d}_{uuid.uuid4().hex}'
    directory = out / name
    directory.mkdir(exist_ok=True)
    startup = dict(event='start', arm=name, resume_step=completed, segment=segment,
                   device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                   train_rows=n_rows, val_rows=len(val), initial_model_sha256=initial_sha,
                   params_total=sum(p.numel() for p in model.parameters()),
                   startup_seconds=time.perf_counter() - started)
    print(runner.json_line(startup), end='', flush=True)
    with (directory / f'{segment}.jsonl').open('x', encoding='utf-8') as log, \
            SummaryWriter(str(directory / 'tensorboard' / segment)) as writer:
        log.write(runner.json_line(startup))
        for step in range(completed + 1, steps + 1):
            indices = sampler.next_update(accum)
            host = train_rows[indices].astype(np.int64)
            record = runner.update(arm, torch.from_numpy(host).to(device), cfg, step, smoke=step == 1)
            runner.emit_train(log, writer, name, record)

            if step == 1:
                if (record['effective_tokens'], record['raw_tokens']) != (130944, 131072):
                    raise ValueError('Smoke requires 130944 effective targets and 131072 input tokens')
                writer.flush()
                runner.verify_smoke_tensorboard(writer.log_dir, record)
                smoke = dict(step=step, arm=name, passed=True, initial_model_sha256=initial_sha,
                             input_sha256=hashlib.sha256(host.tobytes()).hexdigest(),
                             row_indices=indices.tolist(), arms={name: record}, checkpoint_roundtrip=True,
                             tensorboard_verified=True, tensorboard_segment=segment)

            if step == 250 or step % cfg['eval_every'] == 0 or step == steps:
                runner.restore_rng(arm.rng)
                result = runner.evaluate(model, val, buckets, EVAL_BATCH, device,
                                         None if step == steps else 1024)
                log.write(runner.json_line(dict(event='eval', step=step, tokens_seen=record['tokens_seen'],
                                                raw_tokens_seen=record['raw_tokens_seen'], **result)))
                log.flush()
                print(f'{name} {step} val={result["loss"]:.6f} targets={result["eval_targets"]}', flush=True)
                writer.add_scalar('tokens/val_lm_loss', result['loss'], record['tokens_seen'])
                writer.add_scalar('updates/val_lm_loss', result['loss'], step)
                arm.rng = runner.capture_rng()

            if step in single.MILESTONES:
                runner.save_checkpoint(out / f'weights_{step:06d}.pt',
                                       dict(step=step, config=config, arms={name: model.state_dict()}))
            if step == 1 or step % 100 == 0 or step in single.MILESTONES:
                writer.flush()
                os.fsync(log.fileno())
                algo, keys, ptr, has_gauss, cached = np.random.get_state()
                runner.save_checkpoint(rolling, dict(config=config, step=step, smoke=smoke,
                                                      sampler=sampler.state_dict(),
                                                      numpy_rng=(algo, keys.tolist(), ptr, has_gauss, cached),
                                                      arms={name: arm.state_dict()}), verify=step == 1)
                if step == 1:
                    runner.write_json(smoke_path, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    print(f'{args.arm} importing frozen source', flush=True)
    import train_d3_v6_ceiling as source

    compat.install(source)
    h100_progress.install()
    import v7_arch

    print(f'{args.arm} source loaded elapsed={time.perf_counter() - started:.2f}s', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(source, v7_arch, args.arm, args.data, args.out)


if __name__ == '__main__':
    main()
