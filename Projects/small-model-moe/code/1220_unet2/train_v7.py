"""Train the fixed d384 LoopA unet2 arm on two local H100s."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch
import torch.distributed as dist

import compat
import h100_progress
import runner
import single


ARM = 'unet2'
WORLD = 2


def model_config(source, arch):
    cfg = single.model_config(source)
    unet = arch.config(ARM)
    for key in ('stride', 'kv_rank', 'ngram', 'aux_ntp', 'hash_rows', 'hash_dim', 'kv_refresh_loops'):
        cfg[key] = unet[key]
    cfg['residual'] = cfg['d_model']
    return cfg


def split_microbatches(batch):
    return np.split(batch, WORLD, axis=0)


def average_gradients(model):
    parameters = list(model.parameters())
    # Keep globally unused parameters at grad=None for AdamW and Muon.
    used = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32,
                        device=parameters[0].device)
    dist.all_reduce(used)
    for param, contributors in zip(parameters, used.tolist(), strict=True):
        if contributors:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad)
            param.grad.div_(WORLD)


def capture_rank_rng():
    algo, keys, cursor, has_gauss, cached = np.random.get_state()
    return dict(torch=runner.capture_rng(), numpy=(algo, keys.tolist(), cursor, has_gauss, cached))


def restore_rank_rng(state):
    runner.restore_rng(state['torch'])
    np.random.set_state(state['numpy'])


def update(arm, batches, cfg, step):
    model = arm.model
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    lr = runner.learning_rate(cfg, step)
    for group in arm.adam.param_groups:
        group['lr'] = lr
    model.zero_grad(set_to_none=True)
    if step == 1:
        token = int(batches[0, 0, 1])
        probes = (model.emb.weight[token].detach(), model.attn0_wq.weight[0].detach())
        before = tuple(p.clone() for p in probes)

    losses = []
    effective = raw = 0
    for ids in batches:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = model(ids, ids)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f'Non-finite NTP loss at update {step}')
        targets = ids[:, 1:].numel()
        losses.append(value * targets)
        effective += targets
        raw += ids.numel()
        (loss / len(batches)).backward()

    average_gradients(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    arm.adam.step()
    arm.muon.step(lr)
    if step == 1:
        for old, new in zip(before, probes, strict=True):
            if torch.equal(old, new) or not torch.isfinite(new).all():
                raise RuntimeError('First update must change the Adam and Muon probes with finite values')
    # The source updates these buffers per local microbatch. Share the resulting
    # state after each optimizer update so both ranks start the next update alike.
    for buffer in (model.ffn.usage_ema, model.ffn.expert_bias):
        dist.all_reduce(buffer)
        buffer.div_(WORLD)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    totals = torch.tensor([math.fsum(losses), effective, raw], device=batches.device, dtype=torch.float64)
    peaks = torch.tensor([seconds, torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()],
                         device=batches.device, dtype=torch.float64)
    dist.all_reduce(totals)
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    loss_sum, effective, raw = totals.tolist()
    effective, raw = int(effective), int(raw)
    if (effective, raw) != runner.token_counts(cfg['global_batch'], cfg['seq']):
        raise ValueError('Observed global token counts differ from the configured update')
    seconds, allocated, reserved = peaks.tolist()
    return dict(event='train', step=step, loss=loss_sum / effective, lr=lr, grad_norm=float(norm),
                effective_tokens=effective, raw_tokens=raw, tokens_seen=step * effective,
                raw_tokens_seen=step * raw, seconds=seconds, effective_tokens_per_second=effective / seconds,
                raw_tokens_per_second=raw / seconds, cuda_peak_allocated_bytes=int(allocated),
                cuda_reserved_bytes=int(reserved))


def train(source, arch, data, out, rank, device):
    cfg = model_config(source, arch)
    seq, mb, steps = cfg['seq'], cfg['micro_batch'], cfg['steps']
    accum = cfg['global_batch'] // mb
    effective, raw = runner.token_counts(cfg['global_batch'], seq)
    paths = {name: data / name for name in ('train.bin', 'val.npy', 'tok_bucket.npy')}
    rolling, smoke_path = out / 'checkpoint.pt', out / 'smoke.json'

    class NativeWindowLoop(arch.LoopA):
        def forward(self, ids, targets=None, eval_window=None):
            # runner.evaluate supplies eval_window=None for the native window.
            return super().forward(ids, targets)

    if rank == 0:
        print('unet2 hashing frozen sources and data', flush=True)
        sources = (source.__file__, arch.__file__, inspect.getfile(source.build_opt_v5),
                   inspect.getfile(source.build_opt_v5.__globals__['FastMuonUpdater']),
                   inspect.getfile(source.FastGroupedSwiGLUMoE), runner.__file__, single.__file__,
                   compat.__file__, h100_progress.__file__, __file__)
        config = dict(parent=single.PARENT, arms=[ARM], model=cfg, world_size=WORLD,
                      autocast='bfloat16', accum=accum, effective_tokens_per_update=effective,
                      raw_tokens_per_update=raw, routing_buffers='average_after_update',
                      source_sha256={Path(p).name: runner.digest(Path(p)) for p in sources},
                      data_sha256={name: runner.digest(path) for name, path in paths.items()})
        config_path = out / 'config.json'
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
        sampler = runner.Sampler(n_rows, mb, cfg['seed'])

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    model = NativeWindowLoop(cfg)
    initial_sha = single.parameter_digest(model)
    hashes = [None] * WORLD
    dist.all_gather_object(hashes, initial_sha)
    if hashes != [initial_sha] * WORLD:
        raise ValueError('CPU parameter initialization differs across ranks')
    model.to(device)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    arm = runner.Arm(model, adam, muon, runner.capture_rng())

    completed = 0
    if rolling.exists():
        # Local workers mmap the same inode and share the host page cache.
        saved = runner.load_checkpoint(rolling)
        completed, smoke = saved['step'], saved['smoke']
        if smoke['initial_model_sha256'] != initial_sha:
            raise ValueError('Checkpoint and current CPU initialization differ')
        arm.load_state_dict(saved['arms'][ARM])
        restore_rank_rng(saved['rank_rng'][rank])
        if rank == 0:
            if saved['config'] != config:
                raise ValueError('Checkpoint and run configuration differ')
            sampler.load_state_dict(saved['sampler'])
            if not smoke_path.exists():
                runner.write_json(smoke_path, smoke)
        del saved
    if completed == steps:
        return

    local = torch.empty((accum // WORLD, mb, seq), dtype=torch.long, device=device)
    with ExitStack() as stack:
        log = writer = None
        if rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            segment = f'from_{completed:06d}_{uuid.uuid4().hex}'
            directory = out / ARM
            directory.mkdir(exist_ok=True)
            log = stack.enter_context((directory / f'{segment}.jsonl').open('x', encoding='utf-8'))
            writer = stack.enter_context(SummaryWriter(str(directory / 'tensorboard' / segment)))
            startup = dict(event='start', arm=ARM, resume_step=completed, segment=segment,
                           world_size=WORLD, train_rows=n_rows, val_rows=len(val),
                           initial_model_sha256=initial_sha,
                           params_total=sum(p.numel() for p in model.parameters()))
            log.write(runner.json_line(startup))
            print(runner.json_line(startup), end='', flush=True)
        for step in range(completed + 1, steps + 1):
            scatter = None
            if rank == 0:
                indices = sampler.next_update(accum)
                host = rows[indices].astype(np.int64)
                scatter = [torch.from_numpy(part).to(device) for part in split_microbatches(host)]
            dist.scatter(local, scatter_list=scatter, src=0)
            record = update(arm, local, cfg, step)
            # The progress adapter wraps this on both ranks. Only rank 0 writes metrics.
            runner.emit_train(log, writer, ARM if rank == 0 else 'unet2/rank1', record)

            save = step == 1 or step % 100 == 0 or step in single.MILESTONES
            if rank == 0:
                if step == 1:
                    if (record['effective_tokens'], record['raw_tokens']) != (130944, 131072):
                        raise ValueError('Unexpected first-update token counts')
                    writer.flush()
                    runner.verify_smoke_tensorboard(writer.log_dir, record)
                    smoke = dict(step=step, arm=ARM, passed=True, arms={ARM: record},
                                 initial_model_sha256=initial_sha, row_indices=indices.tolist(),
                                 input_sha256=hashlib.sha256(host.tobytes()).hexdigest(),
                                 checkpoint_roundtrip=True, tensorboard_verified=True,
                                 tensorboard_segment=segment)
                if step == 250 or step % cfg['eval_every'] == 0 or step == steps:
                    result = runner.evaluate(model, val, buckets, min(mb * 2, 16), device,
                                             None if step == steps else 1024)
                    log.write(runner.json_line(dict(event='eval', step=step, tokens_seen=record['tokens_seen'],
                                                    raw_tokens_seen=record['raw_tokens_seen'], **result)))
                    log.flush()
                    print(f'unet2 {step} val={result["loss"]:.6f} targets={result["eval_targets"]}', flush=True)
                    writer.add_scalar('tokens/val_lm_loss', result['loss'], record['tokens_seen'])
                    writer.add_scalar('updates/val_lm_loss', result['loss'], step)
            if save:
                local_rng = capture_rank_rng()
                rank_rng = [None] * WORLD
                dist.all_gather_object(rank_rng, local_rng)
                if rank == 0:
                    writer.flush()
                    os.fsync(log.fileno())
                    if step in single.MILESTONES:
                        runner.save_checkpoint(out / f'weights_{step:06d}.pt',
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
    args = parser.parse_args()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    try:
        if dist.get_world_size() != WORLD:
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
            train(source, v7_arch, args.data, args.out, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
