"""Run one E62 segment on a single CUDA device and publish its audit records."""
import argparse
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
from time import monotonic

import numpy as np
import torch


EVAL_ROWS = 1024
EVAL_BATCH, EVAL_CHUNK = 2, 128
MILESTONE_SHA = 'a3090dc8d0ee64b3802e0ca9fda043a0040624a019ab56fd8993d05f498b4f20'
ASSETS = ('um1217_inputs_a0', 'checkpoint_moe_baseline_exact_500m_20261031', 'dclm_pair_v1',
          'tokenizer_qwen3_0p6b_base', 'checkpoint_moe_baseline_dense_aligned_initial_20261030',
          'dataset_teacher_routing_dev_eval_20261109')
TRAIN_FIELDS = ('learning_rate', 'gradient_norm', 'valid_tokens_per_second',
                'peak_allocated_gib', 'peak_reserved_gib')


def segment_schedule(start, stop, evaluate, *, maximum, verify_first):
    assert 0 <= start < stop <= maximum
    assert not verify_first or stop - start >= 2
    assert evaluate == sorted(set(evaluate)) and all(0 <= point <= stop for point in evaluate)
    future = tuple(point for point in evaluate if point >= start)
    assert future and (future[0], future[-1]) == (start, stop)
    return future


def evaluation_ids(rows):
    assert rows > 0 and EVAL_ROWS % rows == 0
    return np.arange(0, EVAL_ROWS, EVAL_ROWS // rows, dtype=np.int64)


def panel_metrics(loss, masks):
    assert np.isfinite(loss).all() and (loss >= 0).all()
    assert masks['all'].shape == loss.shape and masks['all'].all()
    result = {}
    for name, mask in masks.items():
        selected = loss[mask]
        n = len(selected)
        result[name] = dict(n=n, nll=float(selected.mean(dtype=np.float64)) if n else None)
    return result


def check_update(row, previous_step, previous_tokens, history, global_batch, last_step):
    step, tokens = row['optimizer_step'], row['tokens_seen']
    assert step == previous_step + 1
    _, n, cumulative, _, _, _ = history[step - 1]
    assert tokens == cumulative == previous_tokens + n
    assert row['effective_tokens_per_update'] == row['global_eligible_tokens'] == n
    assert n == global_batch if step < last_step else 0 < n <= global_batch


def sidecar(path):
    return path.with_name(path.name + '.sha256')


def publish_state(path, state, digest):
    """Publish in an owned directory. Each file is replaced atomically."""
    temp = path.with_name(path.name + '.tmp')
    temp_hash = sidecar(temp)
    with temp.open('xb') as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    value = digest(temp)
    with temp_hash.open('x') as handle:
        handle.write(value + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    temp_hash.replace(sidecar(path))
    return value


def read_state(path, digest, *, contract_sha256, rule):
    assert path.name in ('rolling.pt', 'final.pt')
    expected = sidecar(path).read_text().strip()
    assert digest(path) == expected, path
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert saved['binding']['branch_contract_sha256'] == contract_sha256 and saved['rule'] == rule
    return saved, expected


def exact_tree(actual, expected, name='state'):
    """Compare a live core state with a CPU mmap state using bounded transfers."""
    if torch.is_tensor(expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
        a = actual.detach().view(-1)
        b = expected.view(-1)
        for left, right in zip(a.split(1 << 20), b.split(1 << 20), strict=True):
            assert torch.equal(left.cpu(), right), name
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and np.array_equal(actual, expected), name
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), name
        for key, value in expected.items():
            exact_tree(actual[key], value, f'{name}.{key}')
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected), name
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            exact_tree(left, right, f'{name}[{i}]')
    else:
        assert actual == expected, name


def verify_restored(core, saved, capture_rng):
    gates = core.gate_optimizer
    live = dict(binding=core.binding, rule=core.model.rule, optimizer_step=core.step, tokens_seen=core.tokens,
                elapsed_seconds=core.elapsed, lane_states=core.replay.states(), model=core.model.state_dict(),
                optimizer=core.optimizer.state_dict(), scheduler=core.scheduler.state_dict(),
                gate_optimizer=None if gates is None else gates.state_dict(),
                rng=capture_rng(core.model.embed.weight.device))
    exact_tree(live, saved)


def train_scalars(row):
    step, tokens = row['optimizer_step'], row['tokens_seen']
    for axis, coordinate in (('updates', step), ('tokens', tokens)):
        for name in ('lm_loss', 'total_loss'):
            yield f'{axis}/train_{name}', coordinate, row[name]
    for name in TRAIN_FIELDS:
        yield f'updates/{name}', step, row[name]
    yield 'progress/tokens_seen', step, tokens
    yield 'progress/optimizer_step', tokens, step
    yield 'progress/effective_tokens_per_update', step, row['effective_tokens_per_update']
    if row['gate_learning_rate'] is not None:
        yield 'updates/gate_learning_rate', step, row['gate_learning_rate']
        yield 'updates/gate_gradient_norm', step, row['gate_gradient_norm']
        for i, norm in enumerate(row['gate_gradient_norms']):
            yield f'updates/layer_{i}/gate_gradient_norm', step, norm


def check_events(events, scalars):
    expected = {}
    for tag, coordinate, value in scalars:
        expected.setdefault(tag, []).append((coordinate, value))
    for tag, points in expected.items():
        previous = -1
        for event, (coordinate, value) in zip(events.Scalars(tag), points, strict=True):
            assert event.step == coordinate > previous, tag
            assert math.isfinite(event.value) and event.value == float(np.float32(value)), tag
            previous = coordinate


def eval_scalars(record):
    for name, bucket in record['metrics'].items():
        if bucket['n']:
            yield f'updates/eval_{name}', record['step'], bucket['nll']
            yield f'tokens/eval_{name}', record['tokens'], bucket['nll']


def save_evaluation(out, writer, core, evaluate, raw, ids, masks, source_sha, digest, save):
    start = monotonic()
    loss = evaluate(core.model, raw, ids, batch_size=EVAL_BATCH, chunk_tokens=EVAL_CHUNK)
    metrics = panel_metrics(loss, masks)
    path = out / f'heldout_{core.step:09d}.npz'
    np.savez_compressed(path, step=core.step, tokens=core.tokens, seq_ids=ids, loss=loss)
    record = dict(step=core.step, tokens=core.tokens, metrics=metrics, seconds=monotonic() - start,
                  sha=digest(path), source=source_sha, bias_unchanged=True)
    save(path.with_suffix('.json'), record)
    for tag, coordinate, value in eval_scalars(record):
        writer.add_scalar(tag, value, coordinate)
    writer.flush()
    return record


def verify_inputs(u, base, assets, milestone, start_step, start_tokens):
    receipt_sha = u.sha(assets)
    checks = {row['id']: row['strict_passed'] for row in u.read(assets)['assets']}
    assert all(checks[asset] is True for asset in ASSETS)
    assert u.sha(assets) == receipt_sha
    manifests = (base / 'manifest.json', milestone / 'manifest.json')
    a0_sha, milestone_sha = map(u.sha, manifests)
    a0, initial = map(u.read, manifests)
    assert a0['id'] == ASSETS[0]
    assert initial['complete'] is True
    assert (initial['optimizer_step'], initial['tokens_seen']) == (start_step, start_tokens)
    entries = {row['path']: row['sha256'] for row in initial['files']}
    assert entries['state.pt'] == MILESTONE_SHA
    u.check_files(milestone, {'state.pt': MILESTONE_SHA})
    u.check_files(base, a0['files'])
    assert [u.sha(path) for path in manifests] == [a0_sha, milestone_sha]
    return dict(a0_manifest_sha256=a0_sha, milestone_manifest_sha256=milestone_sha,
                milestone_state_sha256=MILESTONE_SHA, files=a0['files'], asset_ids=ASSETS), receipt_sha


def snapshot_sources(out, u):
    import dense_sae
    import moe_baseline
    import per_layer
    import pyramid
    import util

    entry = Path(__file__).resolve()
    project = entry.parents[1]
    roots = {project, *(Path(m.__file__).resolve().parent for m in (per_layer, pyramid, util))}
    paths = {entry, entry.with_name('test_e62_run.py'), entry.with_name('test_e62_core.py'),
             entry.with_name('test_e62_model.py')}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == '.py' and any(path.is_relative_to(root) for root in roots):
                paths.add(path)
    sources = {f'project/{path.relative_to(root)}': path for path in paths
               for root in (max((root for root in roots if path.is_relative_to(root)), key=lambda p: len(p.parts)),)}
    assert len(sources) == len(paths), 'Source archive path collision'
    for package in (dense_sae, moe_baseline):
        for folder in package.__path__:
            root = Path(folder).resolve()
            for path in sorted(root.rglob('*.py')):
                name = f'vendor/{package.__name__}/{path.relative_to(root)}'
                assert name not in sources, name
                sources[name] = path
    records = {name: u.sha(path) for name, path in sorted(sources.items())}
    for name, path in sources.items():
        target = out / 'src' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open('rb') as source, target.open('xb') as dest:
            shutil.copyfileobj(source, dest)
    u.check_files(out / 'src', records)
    return sources, records


def configure_cuda():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def run(args):
    import universal as u
    import a0_eval
    from a0_trial import log_events
    from moe_baseline.train import append
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter
    import e62_core as kernel

    assert args.tag.isidentifier() and args.rule in kernel.RULES
    assert args.chunk > 0 and (args.save_every is None or args.save_every > 0)
    ids = evaluation_ids(args.rows)
    out = ((args.work if args.scratch else u.ROOT / 'analysis') / args.tag).resolve()
    recovery = (args.work / (args.tag + '.recovery')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.verify_first or args.save_every is not None:
        recovery.mkdir(parents=True, exist_ok=False)
    u.save(out / 'launch.json', dict(command=[sys.executable, *sys.argv], cwd=str(Path.cwd()),
                                     host=socket.gethostname(), python=sys.version, torch=str(torch.__version__),
                                     numpy=np.__version__, cuda=torch.version.cuda))
    sources, code = snapshot_sources(out, u)
    base = u.ROOT / 'inputs' / 'a0'
    assert a0_eval.BASE == base
    inputs, receipt_sha = verify_inputs(u, base, args.assets, args.milestone, kernel.START_STEP, kernel.START_TOKENS)
    receipt = out / 'access.json'
    shutil.copyfile(args.assets, receipt)
    assert u.sha(receipt) == receipt_sha
    reference, history = (u.read(base / name) for name in ('reference.json', 'batches.json'))
    raw = np.load(base / 'eval.npy', mmap_mode='r', allow_pickle=False)
    masks = {name: mask[ids] for name, mask in a0_eval.panels().items()}
    cfg = reference['config']
    optimizer = {key: cfg[key] for key in ('learning_rate', 'warmup_steps', 'weight_decay', 'betas',
                                          'epsilon', 'fused_optimizer')}
    optimizer.update(base='native AdamW with LambdaLR', base_clip=1., gate_clip=1., gate_weight_decay=0.,
                     gate_learning_rate=kernel.GATE_LR if args.rule != 'standard' else None)
    contract = dict(rule=args.rule, inputs=inputs, code=code, original_contract=reference['contract_sha256'],
                    start_step=kernel.START_STEP, start_tokens=kernel.START_TOKENS,
                    precision=dict(autocast='cuda:bfloat16', float32_matmul='highest', tf32=False,
                                   deterministic=True, cublas_workspace=':4096:8'),
                    optimizer=optimizer, auxiliary_loss='NOT_APPLICABLE',
                    batch=dict(micro=args.micro, rows=kernel.WORLD * kernel.LANE_ROWS, span=kernel.SPAN,
                               full_valid_targets=kernel.GLOBAL_BATCH, final_mask='exact A0 history',
                               ce_chunk_tokens=args.chunk, gradient_checkpointing=True),
                    evaluation=dict(seq_ids=ids.tolist(), full_targets=len(ids) * kernel.SPAN,
                                    denominators={name: int(mask.sum()) for name, mask in masks.items()},
                                    batch=EVAL_BATCH, chunk_tokens=EVAL_CHUNK))
    contract_sha = sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    u.save(out / 'contract.json', dict(sha256=contract_sha, contract=contract))
    device = configure_cuda()
    props = torch.cuda.get_device_properties(device)
    u.save(out / 'device.json', dict(device=str(device), gpu=props.name, total_memory=props.total_memory,
                                    cudnn=torch.backends.cudnn.version(), visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    milestone_state = args.milestone / 'state.pt'

    def open_core(saved):
        return kernel.open_core(reference, milestone_state, history, rule=args.rule, contract_sha256=contract_sha,
                                device=device, micro=args.micro, ce_chunk_tokens=args.chunk, resume=saved)

    previous = None
    saved = None
    start_step, start_tokens = kernel.START_STEP, kernel.START_TOKENS
    if args.resume is not None:
        resume_path = args.resume.resolve()
        saved, digest = read_state(resume_path, u.sha, contract_sha256=contract_sha, rule=args.rule)
        start_step, start_tokens = saved['optimizer_step'], saved['tokens_seen']
        kernel.check_cursor(start_step, start_tokens, saved['lane_states'], history)
        previous = dict(path=str(resume_path), sha256=digest, step=start_step, tokens=start_tokens)
    assert start_tokens == history[start_step - 1][2]
    start_offset = start_step - kernel.START_STEP
    schedule = segment_schedule(start_offset, args.steps, args.evaluate,
                                maximum=kernel.LAST_STEP - kernel.START_STEP, verify_first=args.verify_first)
    stop = kernel.START_STEP + args.steps
    eval_steps = tuple(kernel.START_STEP + point for point in schedule)
    u.save(out / 'config.json', dict(tag=args.tag, contract_sha256=contract_sha, resume=previous,
                                    start_step=start_step, start_tokens=start_tokens, stop_step=stop,
                                    evaluate_steps=eval_steps, milestone=str(args.milestone.resolve()),
                                    assets_sha256=receipt_sha, scratch=args.scratch, verify_first=args.verify_first,
                                    save_every=args.save_every,
                                    recovery=str(recovery) if args.verify_first or args.save_every else None))
    core = open_core(saved)
    del saved
    assert (core.step, core.tokens) == (start_step, start_tokens)
    rolling = recovery / 'rolling.pt'
    evaluated = []
    with SummaryWriter(str(out / 'tensorboard')) as writer:
        def evaluate_here():
            evaluated.append(save_evaluation(out, writer, core, kernel.evaluate, raw, ids, masks,
                                             inputs['files']['eval.npy'], u.sha, u.save))

        evaluate_here()
        while core.step < stop:
            before_step, before_tokens = core.step, core.tokens
            row = core.update()
            check_update(row, before_step, before_tokens, history, kernel.GLOBAL_BATCH, kernel.LAST_STEP)
            assert (row['optimizer_step'], row['tokens_seen']) == (core.step, core.tokens)
            row.update(gate_learning_rate=optimizer['gate_learning_rate'], auxiliary_loss='NOT_APPLICABLE')
            append(out / 'metrics.jsonl', row)
            log_events(writer, row)
            for tag, tick, value in train_scalars(row):
                if '/gate_' in tag:
                    writer.add_scalar(tag, value, tick)
            writer.flush()
            print('update', core.step, core.tokens, row['lm_loss'], row['valid_tokens_per_second'],
                  row['peak_allocated_gib'], row['peak_reserved_gib'], flush=True)
            verify = args.verify_first and core.step == start_step + 1
            due = args.save_every is not None and (core.step - start_step) % args.save_every == 0
            if verify or due:
                digest = publish_state(rolling, core.state_dict(), u.sha)
                append(out / 'checkpoints.jsonl', dict(path=str(rolling), sha256=digest, step=core.step,
                                                      tokens=core.tokens, verify_first=verify))
            if verify:
                del core
                gc.collect()
                torch.cuda.empty_cache()
                restored, restored_sha = read_state(rolling, u.sha, contract_sha256=contract_sha, rule=args.rule)
                assert restored_sha == digest
                core = open_core(restored)
                verify_restored(core, restored, kernel.capture_rng)
                assert (core.step, core.tokens) == (row['optimizer_step'], row['tokens_seen'])
                del restored
                u.save(out / 'restore_verified.json', dict(step=core.step, tokens=core.tokens, sha256=digest,
                                                            exact_state=True))
            if core.step in eval_steps:
                evaluate_here()

    with (out / 'metrics.jsonl').open() as handle:
        metrics = [json.loads(line) for line in handle]
    assert [row['optimizer_step'] for row in metrics] == list(range(start_step + 1, stop + 1))
    assert [row['step'] for row in evaluated] == list(eval_steps)
    events = EventAccumulator(str(out / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    check_events(events, (point for row in metrics for point in train_scalars(row)))
    check_events(events, (point for row in evaluated for point in eval_scalars(row)))
    final = out / 'final.pt'
    final_sha = publish_state(final, core.state_dict(), u.sha)
    assert sidecar(final).read_text().strip() == final_sha
    u.check_files(out / 'src', code)
    assert all(u.sha(path) == code[name] for name, path in sources.items())
    assert u.sha(base / 'manifest.json') == inputs['a0_manifest_sha256']
    assert u.sha(args.milestone / 'manifest.json') == inputs['milestone_manifest_sha256']
    complete = dict(kind='v5_e62_run', contract_sha256=contract_sha, final_sha256=final_sha,
                    start_step=start_step, start_tokens=start_tokens, step=core.step, tokens=core.tokens,
                    evaluated_steps=eval_steps, resume=previous, tensorboard_verified=True)
    u.save(out / 'complete.json', complete)
    u.seal(out, complete)
    files = u.read(out / 'manifest.json')['files']
    assert files['final.pt'] == final_sha
    u.check_files(out, files)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--rule', required=True, choices=('standard', 'soft_detach', 'rec_match_half',
                                                         'sep_add', 'soft_forward'))
    for key in ('milestone', 'assets', 'work'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--evaluate', type=int, nargs='+', required=True)
    parser.add_argument('--rows', type=int, default=128)
    parser.add_argument('--micro', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--scratch', action='store_true')
    parser.add_argument('--verify-first', action='store_true')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--save-every', type=int)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
