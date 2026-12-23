"""Train the fixed d384 LoopA base arm on two local GPUs."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch
import torch.distributed as dist

import train_v7 as v7
from train_v7 import compat, h100_progress, runner, single


ARM = 'base'
EVAL_BATCH = 8


def model_config(source, arch):
    cfg = v7.model_config(source, arch)
    cfg['stride'] = arch.config(ARM)['stride']
    return cfg


def split_microbatches(batch, micro_batch):
    return [shard.reshape(-1, micro_batch, batch.shape[-1])
            for shard in v7.split_microbatches(batch)]


def memory_record(rank, device, step, phase):
    free, total = torch.cuda.mem_get_info(device)
    return dict(rank=rank, step=step, phase=phase, device_total_bytes=total, free_bytes=free,
                max_memory_allocated=torch.cuda.max_memory_allocated(device),
                max_memory_reserved=torch.cuda.max_memory_reserved(device))


def train(source, arch, args, rank, device):
    cfg = model_config(source, arch)
    seq, sample_mb, steps = cfg['seq'], cfg['micro_batch'], cfg['steps']
    accum = cfg['global_batch'] // sample_mb
    micro_batch = args.micro_batch
    through = steps if args.smoke_through is None else args.smoke_through
    effective, raw = runner.token_counts(cfg['global_batch'], seq)
    paths = {name: args.data / name for name in ('train.bin', 'val.npy', 'tok_bucket.npy')}
    rolling, smoke_path = args.out / 'checkpoint.pt', args.out / 'smoke.json'

    class NativeWindowLoop(arch.LoopA):
        def forward(self, ids, targets=None, eval_window=None):
            return super().forward(ids, targets)

    if rank == 0:
        print('base hashing frozen sources and data', flush=True)
        sources = (source.__file__, arch.__file__, inspect.getfile(source.build_opt_v5),
                   inspect.getfile(source.build_opt_v5.__globals__['FastMuonUpdater']),
                   inspect.getfile(source.FastGroupedSwiGLUMoE), runner.__file__, single.__file__,
                   compat.__file__, h100_progress.__file__, v7.__file__, __file__)
        config = dict(parent=single.PARENT, arms=[ARM], model=cfg, world_size=v7.WORLD,
                      autocast='bfloat16', sampler_micro_batch=sample_mb, sampler_accum=accum,
                      micro_batch=micro_batch, eval_batch=EVAL_BATCH, smoke_mode=args.smoke_through is not None,
                      effective_tokens_per_update=effective, raw_tokens_per_update=raw,
                      routing_buffers='average_after_update',
                      source_sha256={Path(p).name: runner.digest(Path(p)) for p in sources},
                      data_sha256={name: runner.digest(path) for name, path in paths.items()})
        config_path = args.out / 'config.json'
        if config_path.exists():
            if json.loads(config_path.read_text(encoding='utf-8')) != config:
                raise ValueError('Run configuration, source or data changed since startup')
        else:
            runner.write_json(config_path, config)
        train_mm = np.memmap(paths['train.bin'], dtype=np.uint16, mode='r')
        n_rows = len(train_mm) // seq
        rows = train_mm[:n_rows * seq].reshape(n_rows, seq)
        val = np.load(paths['val.npy'])
        buckets = torch.from_numpy(np.load(paths['tok_bucket.npy'])).to(device, dtype=torch.long)
        sampler = runner.Sampler(n_rows, sample_mb, cfg['seed'])

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    model = NativeWindowLoop(cfg)
    initial_sha = single.parameter_digest(model)
    hashes = [None] * v7.WORLD
    dist.all_gather_object(hashes, initial_sha)
    if hashes != [initial_sha] * v7.WORLD:
        raise ValueError('CPU parameter initialization differs across ranks')
    model.to(device)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    arm = runner.Arm(model, adam, muon, runner.capture_rng())

    completed = 0
    if rolling.exists():
        saved = runner.load_checkpoint(rolling)
        completed, smoke = saved['step'], saved['smoke']
        if smoke['initial_model_sha256'] != initial_sha:
            raise ValueError('Checkpoint and current CPU initialization differ')
        if rank == 0 and saved['config'] != config:
            raise ValueError('Checkpoint and run configuration differ')
        arm.load_state_dict(saved['arms'][ARM])
        v7.restore_rank_rng(saved['rank_rng'][rank])
        if rank == 0:
            sampler.load_state_dict(saved['sampler'])
            if not smoke_path.exists():
                runner.write_json(smoke_path, smoke)
        del saved
    if completed >= through:
        return

    local_accum = cfg['global_batch'] // (v7.WORLD * micro_batch)
    local = torch.empty((local_accum, micro_batch, seq), dtype=torch.long, device=device)
    segments = [f'from_{completed:06d}_{uuid.uuid4().hex}' if rank == 0 else None]
    dist.broadcast_object_list(segments, src=0)
    segment, = segments
    with ExitStack() as stack:
        memory = stack.enter_context((args.out / f'memory_rank{rank}_{segment}.jsonl').open('x', encoding='utf-8'))
        log = writer = None
        if rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            directory = args.out / ARM
            directory.mkdir(exist_ok=True)
            log = stack.enter_context((directory / f'{segment}.jsonl').open('x', encoding='utf-8'))
            writer = stack.enter_context(SummaryWriter(str(directory / 'tensorboard' / segment)))
            startup = dict(event='start', arm=ARM, resume_step=completed, segment=segment,
                           through=through, world_size=v7.WORLD, train_rows=n_rows, val_rows=len(val),
                           initial_model_sha256=initial_sha, micro_batch=micro_batch, local_accum=local_accum,
                           params_total=sum(p.numel() for p in model.parameters()))
            log.write(runner.json_line(startup))
            print(runner.json_line(startup), end='', flush=True)

        for step in range(completed + 1, through + 1):
            scatter = None
            if rank == 0:
                indices = sampler.next_update(accum)
                host = rows[indices].astype(np.int64)
                scatter = [torch.from_numpy(part).to(device) for part in split_microbatches(host, micro_batch)]
            dist.scatter(local, scatter_list=scatter, src=0)
            record = v7.update(arm, local, cfg, step)
            memory.write(runner.json_line(memory_record(rank, device, step, 'train')))
            memory.flush()
            runner.emit_train(log, writer, ARM if rank == 0 else 'base/rank1', record)

            if rank == 0 and step == 1:
                if (record['effective_tokens'], record['raw_tokens']) != (130944, 131072):
                    raise ValueError('Unexpected first-update token counts')
                writer.flush()
                runner.verify_smoke_tensorboard(writer.log_dir, record)
                smoke = dict(step=step, arm=ARM, passed=True, arms={ARM: record},
                             initial_model_sha256=initial_sha, row_indices=indices.tolist(),
                             input_sha256=hashlib.sha256(host.tobytes()).hexdigest(),
                             checkpoint_roundtrip=True, tensorboard_verified=True, tensorboard_segment=segment)

            smoke_end = args.smoke_through is not None and step == through
            normal_eval = step == 250 or step % cfg['eval_every'] == 0 or step == steps
            if smoke_end or normal_eval:
                torch.cuda.reset_peak_memory_stats(device)
                dist.barrier()
                if rank == 0:
                    if smoke_end:
                        rng = v7.capture_rank_rng()
                    limit = 32 if smoke_end else (None if step == steps else 1024)
                    result = runner.evaluate(model, val, buckets, EVAL_BATCH, device, limit)
                    if smoke_end:
                        v7.restore_rank_rng(rng)
                        if result['eval_targets'] != 32 * (seq - 1):
                            raise ValueError('Smoke validation must score all targets in the first 32 rows')
                    event = 'smoke_eval' if smoke_end else 'eval'
                    log.write(runner.json_line(dict(event=event, step=step, tokens_seen=record['tokens_seen'],
                                                    raw_tokens_seen=record['raw_tokens_seen'], **result)))
                    log.flush()
                    print(f'base {step} {event} loss={result["loss"]:.6f} targets={result["eval_targets"]}', flush=True)
                    tag = 'smoke_val_lm_loss' if smoke_end else 'val_lm_loss'
                    writer.add_scalar(f'tokens/{tag}', result['loss'], record['tokens_seen'])
                    writer.add_scalar(f'updates/{tag}', result['loss'], step)
                dist.barrier()
                phase = 'smoke_eval' if smoke_end else 'eval'
                snapshot = memory_record(rank, device, step, phase)
                snapshot['role'] = 'evaluating' if rank == 0 else 'waiting'
                memory.write(runner.json_line(snapshot))
                memory.flush()

            if step == 1 or step % 100 == 0 or step in single.MILESTONES or smoke_end:
                os.fsync(memory.fileno())
                local_rng = v7.capture_rank_rng()
                rank_rng = [None] * v7.WORLD
                dist.all_gather_object(rank_rng, local_rng)
                if rank == 0:
                    writer.flush()
                    os.fsync(log.fileno())
                    if step in single.MILESTONES:
                        runner.save_checkpoint(args.out / f'weights_{step:06d}.pt',
                                               dict(step=step, config=config, arms={ARM: model.state_dict()}))
                    arm.rng = local_rng['torch']
                    runner.save_checkpoint(rolling, dict(step=step, config=config, smoke=smoke,
                                                          sampler=sampler.state_dict(), rank_rng=rank_rng,
                                                          arms={ARM: arm.state_dict()}), verify=step == 1)
                    if step == 1:
                        runner.write_json(smoke_path, smoke)
                dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--micro-batch', type=int, choices=(8, 4), default=8)
    parser.add_argument('--smoke-through', type=int, choices=(2, 3))
    args = parser.parse_args()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    try:
        if dist.get_world_size() != v7.WORLD:
            raise ValueError('Expected two local training ranks')
        rank = dist.get_rank()
        import train_d3_v6_ceiling as source

        compat.install(source)
        if rank != 0:
            def no_metric_write(log, writer, name, record):
                pass

            runner.emit_train = no_metric_write
        h100_progress.install()
        import v7_arch

        with ExitStack() as stack:
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                lock = stack.enter_context((args.out / 'runner.lock').open('a'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dist.barrier()
            train(source, v7_arch, args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
