"""Continue paired V7 Base arms from a complete optimizer checkpoint on one H100."""

import argparse
import fcntl
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import torch

import bank_ops
import need_write
import panels
import revisit
import route
import runner
import slot_credit
import source_gate
import split_write


MODES = (('native', 'common', 'current', 'previous', 'tilt', 'shift') + route.DELTA_MODES
         + route.BIAS_MODES + route.BANK_MODES + route.DEFER_BANK_MODES + route.SLOT_MODES + route.SOURCE_MODES
         + route.SPLIT_MODES + route.REVISIT_MODES + route.NEED_MODES)
PARENT_STEP = 26200
SEQ, MICRO, ACCUM = 1024, 8, 16
EFFECTIVE, RAW = 130944, 131072
ROUTER_SEED = 1729
DATA_FILES = ('train.bin', 'val.npy', 'tok_bucket.npy')


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'root'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES[:3]))
    for name, default in (('through', 300), ('block', 100), ('rows', 1024),
                          ('eval-batch', 16), ('width', 32), ('check-every', 100)):
        parser.add_argument(f'--{name}', type=positive, default=default)
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args(argv)
    if args.start < 0 or args.start + args.rows > 4096:
        parser.error('validation scope must lie within the 4096 rows')
    if args.width % 4:
        parser.error('--width must be a multiple of four')
    if len(set(args.modes)) != len(args.modes):
        parser.error('--modes must be distinct')
    return args


def stages(modes, block, through):
    for i, start in enumerate(range(0, through, block)):
        turn = i % len(modes)
        yield min(start + block, through), (*modes[turn:], *modes[:turn])


def expected_cursor(parent_cursor, n_rows, offset):
    if not offset:
        return parent_cursor
    micro_batches = n_rows // MICRO
    return ((parent_cursor // MICRO + ACCUM * offset - 1) % micro_batches + 1) * MICRO


def bind_config(path, expected):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != expected:
            raise ValueError(f'Run configuration, source or data changed at {path}')
    else:
        runner.write_json(path, expected)


def data_binding(path):
    path = path.resolve(strict=True)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def validate_parent(parent, n_rows, through):
    config = parent['config']
    cfg = config['model']
    assert parent['step'] == PARENT_STEP and list(parent['arms']) == config['arms'] == ['base']
    assert (cfg['d_model'], cfg['stride'], cfg['aux_ntp']) == (384, 1, 0)
    assert (cfg['seq'], cfg['micro_batch'], cfg['global_batch']) == (SEQ, MICRO, ACCUM * MICRO)
    assert (config['autocast'], config['accum']) == ('bfloat16', ACCUM)
    assert (config['effective_tokens_per_update'], config['raw_tokens_per_update']) == (EFFECTIVE, RAW)
    assert runner.token_counts(cfg['global_batch'], cfg['seq']) == (EFFECTIVE, RAW)
    if PARENT_STEP + through > cfg['steps']:
        raise ValueError('--through exceeds the original learning-rate schedule')
    sampler = parent['sampler']
    assert sampler['permutation'].shape == (n_rows,)
    assert 0 <= sampler['cursor'] <= (n_rows // MICRO) * MICRO and sampler['cursor'] % MICRO == 0
    return cfg


def numpy_state():
    algo, keys, ptr, has_gauss, cached = np.random.get_state()
    return algo, keys.tolist(), ptr, has_gauss, cached


def own_cpu_tensors(value):
    # Adam can keep scalar step tensors on CPU even when its parameters are on CUDA.
    if isinstance(value, torch.Tensor):
        return value.clone() if value.device.type == 'cpu' else value
    if isinstance(value, dict):
        return {key: own_cpu_tensors(item) for key, item in value.items()}
    if isinstance(value, list):
        return [own_cpu_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(own_cpu_tensors(item) for item in value)
    return value


def add_router(arm, mode, cfg, width):
    if mode in route.SPLIT_MODES:
        base = arm.model.ffn.sh_w2_list[2].weight
        index, = (i for i, parameter in enumerate(arm.muon.params) if parameter is base)
        split = route.attach(arm.model, mode, width)
        momentum = arm.muon.bufs[index].clone()
        arm.muon.params.append(split.weight)
        arm.muon.bufs.append(momentum)
        return
    torch.manual_seed(ROUTER_SEED)
    extra = route.attach(arm.model, mode, width)
    if extra is not None:
        arm.adam.add_param_group({'params': list(extra.parameters()), 'weight_decay': cfg['wd']})


def restore_arm(source, arch, build_model, cfg, mode, width, snapshot, resumed, device):
    torch.manual_seed(cfg['seed'])
    model = build_model(arch, cfg).to(device)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    arm = runner.Arm(model, adam, muon, runner.capture_rng())
    if resumed:
        add_router(arm, mode, cfg, width)
    arm.load_state_dict(snapshot['arms'][mode if resumed else 'base'])
    for parameter, state in adam.state.items():
        adam.state[parameter] = own_cpu_tensors(state)
    for group in adam.param_groups:
        for key in group.keys() - {'params'}:
            group[key] = own_cpu_tensors(group[key])
    arm.rng = own_cpu_tensors(arm.rng)
    if not resumed:
        add_router(arm, mode, cfg, width)
    np.random.set_state(snapshot['numpy_rng'])
    runner.restore_rng(arm.rng)
    model.train()
    return arm


def check_rolling(saved, config, mode, n_rows, parent_cursor):
    if saved['config'] != config or list(saved['arms']) != [mode]:
        raise ValueError(f'{mode}: checkpoint configuration or arm differs')
    offset = saved['offset']
    assert 0 < offset <= config['schedule_steps'] - PARENT_STEP and saved['step'] == PARENT_STEP + offset
    assert saved['sampler']['permutation'].shape == (n_rows,)
    assert saved['sampler']['cursor'] == expected_cursor(parent_cursor, n_rows, offset)
    assert saved['smoke']['passed'] and saved['smoke']['offset'] == 1
    return offset


def smoke_probes(arm, mode):
    ffn = arm.model.ffn
    probes = {'gate8': ffn.gates[8].weight.detach(), 'expert0_w1': ffn.w1[0].detach()}
    if mode in ('common', 'current', 'previous'):
        probes['last_write'] = ffn.extra_gates.write[-1].weight.detach()
    if mode in route.DELTA_MODES:
        probes['delta_A8'] = ffn.delta_view.A[0].detach()
        probes['delta_A9'] = ffn.delta_view.A[1].detach()
    if mode in route.SLOT_MODES or mode in route.NEED_MODES:
        probes['gate9'] = ffn.gates[9].weight.detach()
        probes['expert0_w2'] = ffn.w2[0].detach()
    if mode in route.SOURCE_MODES:
        source = ffn.source_gate
        probes['source_A8'], probes['source_A9'] = source.A.detach().unbind(0)
        if source.B is not None:
            probes['source_B8'], probes['source_B9'] = source.B.detach().unbind(0)
    if mode in route.SPLIT_MODES:
        probes['split_A'] = ffn.sh_w2_list[2].weight.detach()
        probes['split_B'] = ffn.split_write.weight.detach()
        probes['gate9'] = ffn.gates[9].weight.detach()
    if mode in route.REVISIT_MODES:
        probes['revisit8'], probes['revisit9'] = ffn.revisit.W.detach().unbind(0)
    return probes


def probe_changes(probes, before):
    changes = {name: float(torch.linalg.vector_norm((value - before[name]).float()))
               for name, value in probes.items()}
    if not all(math.isfinite(change) and change > 0. for change in changes.values()):
        raise RuntimeError(f'First update failed a required parameter change: {changes}')
    return changes


def sync_log(log, writer):
    writer.flush()
    log.flush()
    os.fsync(log.fileno())


def emit(log, record):
    text = runner.json_line(record)
    log.write(text)
    log.flush()
    print(text, end='', flush=True)


def eval_scalars(writer, record):
    writer.add_scalar('tokens/val_lm_loss', record['loss'], record['tokens_seen'])
    writer.add_scalar('updates/val_lm_loss', record['loss'], record['step'])


def evaluate(arm, val, groups, directory, mode, segment, offset, args, log):
    started = perf_counter()
    runner.restore_rng(arm.rng)
    torch.cuda.reset_peak_memory_stats()
    sums, counts, summary = panels.evaluate(arm.model, val, groups, args.eval_batch, torch.device('cuda:0'))
    name = f'eval_{offset:06d}_{segment}.npz'
    runner.atomic_write(directory / name, lambda stream: np.savez_compressed(
        stream, groups=np.asarray(panels.NAMES), nll_sum=sums, count=counts,
        row_indices=np.arange(args.start, args.start + len(val))))
    step = PARENT_STEP + offset
    record = dict(event='eval', arm=mode, segment=segment, step=step, offset=offset,
                  tokens_seen=step * EFFECTIVE, raw_tokens_seen=step * RAW,
                  eval_targets=summary['all']['count'], loss=summary['all']['mean'],
                  groups=summary, file=name, eval_seconds=perf_counter() - started,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    runner.write_json(directory / name.replace('.npz', '.json'), record)
    emit(log, record)
    return record


def run_segment(source, arch, build_model, mode, cfg, config, args, parent, train_rows, val, groups, stop):
    from torch.utils.tensorboard import SummaryWriter

    started = perf_counter()
    directory = args.root / mode
    rolling = directory / 'checkpoint.pt'
    resumed = rolling.exists()
    saved = runner.load_checkpoint(rolling) if resumed else parent
    n_rows = len(train_rows)
    parent_cursor = parent['sampler']['cursor']
    completed = check_rolling(saved, config, mode, n_rows, parent_cursor) if resumed else 0
    if completed >= stop:
        return
    sampler = runner.Sampler(n_rows, MICRO, cfg['seed'])
    sampler.load_state_dict(saved['sampler'])
    arm = restore_arm(source, arch, build_model, cfg, mode, args.width, saved, resumed, torch.device('cuda:0'))
    smoke = saved['smoke'] if resumed else None
    last_eval = saved['last_eval'] if resumed else None
    del saved
    segment = f'from_{completed:06d}_{uuid.uuid4().hex}'
    with (directory / f'{segment}.jsonl').open('x', encoding='utf-8') as log, \
            SummaryWriter(str(directory / 'tensorboard' / segment)) as writer:
        emit(log, dict(event='start', arm=mode, segment=segment, step=PARENT_STEP + completed,
                       offset=completed, stop_offset=stop, parent_sha256=config['parent_sha256'],
                       train_rows=n_rows, val_rows=len(val), device=torch.cuda.get_device_name(0),
                       torch_version=str(torch.__version__), params_total=sum(p.numel() for p in arm.model.parameters()),
                       startup_seconds=perf_counter() - started))
        if completed == 0:
            last_eval = evaluate(arm, val, groups, directory, mode, segment, 0, args, log)
        for offset in range(completed + 1, stop + 1):
            step = PARENT_STEP + offset
            first = offset == 1
            if first:
                probes = smoke_probes(arm, mode)
                before = {name: value.clone() for name, value in probes.items()}
            indices = sampler.next_update(ACCUM)
            host = train_rows[indices].astype(np.int64)
            index_sha = hashlib.sha256(indices.astype('<i8', copy=False).tobytes()).hexdigest()
            input_sha = hashlib.sha256(host.astype('<i8', copy=False).tobytes()).hexdigest()
            record = runner.update(arm, torch.from_numpy(host).to('cuda:0'), cfg, step, smoke=first)
            record.update(arm=mode, segment=segment, offset=offset, row_indices_sha256=index_sha,
                          input_sha256=input_sha, sampler_cursor=sampler.cursor)
            if first:
                assert (record['effective_tokens'], record['raw_tokens']) == (EFFECTIVE, RAW)
                record['parameter_change_norms'] = probe_changes(probes, before)
                del probes, before
            runner.emit_train(log, writer, mode, record)
            if first:
                writer.flush()
                runner.verify_smoke_tensorboard(writer.log_dir, record)
                smoke = dict(arm=mode, step=step, offset=offset, passed=True, tensorboard_verified=True,
                             checkpoint_roundtrip=True, segment=segment, row_indices=indices.tolist(), train=record)
                # The smoke verifier requires a writer containing only that first train update.
                eval_scalars(writer, last_eval)
            if offset % args.check_every == 0 or offset == stop:
                last_eval = evaluate(arm, val, groups, directory, mode, segment, offset, args, log)
                eval_scalars(writer, last_eval)
            if first or offset == stop:
                assert sampler.cursor == expected_cursor(parent_cursor, n_rows, offset)
                sync_log(log, writer)
                save_started = perf_counter()
                payload = dict(config=config, step=step, offset=offset, segment=segment, smoke=smoke,
                               sampler=sampler.state_dict(), numpy_rng=numpy_state(), last_eval=last_eval,
                               arms={mode: arm.state_dict()})
                runner.save_checkpoint(rolling, payload, verify=first)
                del payload
                emit(log, dict(event='commit', arm=mode, segment=segment, step=step, offset=offset,
                               checkpoint=rolling.name, tokens_seen=step * EFFECTIVE,
                               sampler_cursor=sampler.cursor, save_seconds=perf_counter() - save_started,
                               segment_seconds=perf_counter() - started, verified_roundtrip=first))
                sync_log(log, writer)
    del arm
    gc.collect()
    torch.cuda.empty_cache()


def recover_completion(directory, config, mode, args, n_rows, parent_cursor):
    saved = runner.load_checkpoint(directory / 'checkpoint.pt')
    assert check_rolling(saved, config, mode, n_rows, parent_cursor) == args.through
    assert saved['last_eval']['offset'] == args.through
    receipt = dict(arm=mode, parent_sha256=config['parent_sha256'], step=saved['step'], offset=args.through,
                   tokens_seen=saved['step'] * EFFECTIVE, checkpoint='checkpoint.pt', segment=saved['segment'],
                   final_eval=saved['last_eval'], smoke=saved['smoke'])
    bind_config(directory / f'done_{args.through:06d}.json', receipt)


def train(args, source, arch, pair_single, source_paths):
    started = perf_counter()
    paths = {name: args.data / name for name in DATA_FILES}
    parent_sha = runner.digest(args.parent)
    parent = runner.load_checkpoint(args.parent)
    train_mm = np.memmap(paths['train.bin'], dtype=np.uint16, mode='r')
    n_rows = len(train_mm) // SEQ
    assert n_rows >= MICRO
    train_rows = train_mm[:n_rows * SEQ].reshape(n_rows, SEQ)
    cfg = validate_parent(parent, n_rows, args.through)
    val_mmap = np.load(paths['val.npy'], mmap_mode='r', allow_pickle=False)
    assert val_mmap.shape == (4096, SEQ) and val_mmap.dtype.kind in 'iu'
    val = val_mmap[args.start:args.start + args.rows]
    buckets = np.load(paths['tok_bucket.npy'], allow_pickle=False)
    assert buckets.shape == (50304,)
    groups = panels.masks(val, buckets)
    base = dict(parent_sha256=parent_sha, parent_step=PARENT_STEP, model=cfg, schedule_steps=cfg['steps'],
                width=args.width, modes=args.modes, block=args.block, check_every=args.check_every,
                validation=dict(start=args.start, rows=args.rows, batch=args.eval_batch, groups=list(panels.NAMES),
                                eot=panels.EOT), autocast='bfloat16', accum=ACCUM,
                effective_tokens_per_update=EFFECTIVE, raw_tokens_per_update=RAW, router_seed=ROUTER_SEED,
                train_rows=n_rows, data={name: data_binding(path) for name, path in paths.items()},
                data_sha256={name: parent['config']['data_sha256'][name] for name in DATA_FILES},
                source_sha256={Path(path).name: runner.digest(Path(path)) for path in source_paths})
    base = json.loads(runner.json_line(base))
    root_config = args.root / 'config.json'
    if not root_config.exists() and set(p.name for p in args.root.iterdir()) - {'runner.lock'}:
        raise ValueError('Nonempty experiment root has no configuration')
    bind_config(root_config, base)
    configs = {mode: dict(base, mode=mode) for mode in args.modes}
    parent_cursor = parent['sampler']['cursor']
    for mode, config in configs.items():
        directory = args.root / mode
        directory.mkdir(exist_ok=True)
        bind_config(directory / 'config.json', config)
        rolling = directory / 'checkpoint.pt'
        if rolling.exists():
            saved = runner.load_checkpoint(rolling)
            if check_rolling(saved, config, mode, n_rows, parent_cursor) > args.through:
                raise ValueError(f'{mode}: --through is behind the committed checkpoint')
            del saved
    print(runner.json_line(dict(event='ready', parent_sha256=parent_sha, step=PARENT_STEP,
                                through=args.through, startup_seconds=perf_counter() - started)), end='', flush=True)
    for stop, order in stages(args.modes, args.block, args.through):
        for mode in order:
            run_segment(source, arch, pair_single.build_model, mode, cfg, configs[mode], args,
                        parent, train_rows, val, groups, stop)
    for mode, config in configs.items():
        recover_completion(args.root / mode, config, mode, args, n_rows, parent_cursor)


def main(argv=None):
    args = parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import compat
        import h100_progress
        import pair_single
        import single
        import train_v7
        import train_d3_v6_ceiling as source

        compat.install(source)
        h100_progress.install()
        import v7_arch

        paths = (source.__file__, v7_arch.__file__, inspect.getfile(source.build_opt_v5),
                 inspect.getfile(source.build_opt_v5.__globals__['FastMuonUpdater']),
                 inspect.getfile(source.FastGroupedSwiGLUMoE), runner.__file__, single.__file__,
                 train_v7.__file__, compat.__file__, h100_progress.__file__, pair_single.__file__,
                 route.__file__, panels.__file__, bank_ops.__file__, slot_credit.__file__, source_gate.__file__,
                 split_write.__file__, revisit.__file__, need_write.__file__, __file__)
        train(args, source, v7_arch, pair_single, tuple(dict.fromkeys(paths)))


if __name__ == '__main__':
    main()
