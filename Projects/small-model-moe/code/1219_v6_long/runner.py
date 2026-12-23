"""Paired D3 V6/Latest training with a shared input stream and resumable updates."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import textwrap
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F


ARMS = ('full', 'latest')
STEPS = 76294
MILESTONES = {15259, 30518, 45777, 61036, STEPS}
FUSION = 'v_fused = sum(sw[..., s:s + 1] * v_slots[s] for s in range(M))'


def latest_class(base):
    original = base.forward
    lines, first = inspect.getsourcelines(original)
    source = textwrap.dedent(''.join(lines))
    matches = [line for line in source.splitlines() if line.strip() == FUSION]
    if len(matches) != 1:
        raise ValueError('Expected exactly one original V fusion assignment in forward')
    source = source.replace(matches[0], matches[0].replace(FUSION, 'v_fused = vt'), 1)
    namespace = {}
    exec(compile('\n' * (first - 1) + source, original.__code__.co_filename, 'exec'),
         original.__globals__, namespace)
    return type('LatestLoopLM', (base,), {'forward': namespace['forward']})


def learning_rate(cfg, step):
    s = step - 1
    warm = cfg['warmup']
    multiplier = ((s + 1) / warm if s < warm else
                  0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (cfg['steps'] - warm))))
    return cfg['lr'] * multiplier


def token_counts(rows, seq):
    return rows * (seq - 1), rows * seq


class Sampler:
    def __init__(self, n_rows, micro_batch, seed):
        self.n_rows = n_rows
        self.micro_batch = micro_batch
        self.rng = np.random.default_rng(seed)
        self.permutation = self.rng.permutation(n_rows)
        self.cursor = 0

    def next_update(self, accum):
        batches = []
        for _ in range(accum):
            if self.cursor + self.micro_batch > self.n_rows:
                self.permutation = self.rng.permutation(self.n_rows)
                self.cursor = 0
            end = self.cursor + self.micro_batch
            batches.append(self.permutation[self.cursor:end])
            self.cursor = end
        return np.stack(batches)

    def state_dict(self):
        return dict(permutation=torch.from_numpy(self.permutation), cursor=self.cursor,
                    rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        self.permutation = state['permutation'].numpy().copy()
        self.cursor = state['cursor']
        self.rng.bit_generator.state = state['rng']


def capture_rng():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])


@dataclass
class Arm:
    model: torch.nn.Module
    adam: torch.optim.Optimizer
    muon: object
    rng: dict

    def state_dict(self):
        return dict(model=self.model.state_dict(), adam=self.adam.state_dict(),
                    muon=self.muon.bufs, rng=self.rng)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'], strict=True)
        self.adam.load_state_dict(state['adam'])
        for dest, saved in zip(self.muon.bufs, state['muon'], strict=True):
            dest.copy_(saved)
        self.rng = state['rng']


def equal_tree(actual, expected):
    if isinstance(expected, torch.Tensor):
        if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
            raise ValueError('Checkpoint tensor layout differs')
        for a, b in zip(actual.reshape(-1).split(1 << 20), expected.reshape(-1).split(1 << 20), strict=True):
            if not torch.equal(a.cpu(), b.cpu()):
                raise ValueError('Checkpoint tensor values differ')
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError('Checkpoint keys differ')
        for key in expected:
            equal_tree(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        for a, b in zip(actual, expected, strict=True):
            equal_tree(a, b)
    elif actual != expected:
        raise ValueError('Checkpoint metadata differ')


def atomic_write(path, write, verify=None):
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if verify is not None:
            verify(temporary)
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def save_checkpoint(path, payload, verify=False):
    def verify_file(temporary):
        equal_tree(load_checkpoint(temporary), payload)

    atomic_write(path, lambda stream: torch.save(payload, stream), verify_file if verify else None)


def json_line(record):
    return json.dumps(record, allow_nan=False) + '\n'


def write_json(path, record):
    atomic_write(path, lambda stream: stream.write(json_line(record).encode('utf-8')))


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def update(arm, batches, cfg, step, smoke):
    restore_rng(arm.rng)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    lr = learning_rate(cfg, step)
    for group in arm.adam.param_groups:
        group['lr'] = lr
    arm.adam.zero_grad(set_to_none=True)
    for param in arm.muon.params:
        param.grad = None

    if smoke:
        token = int(batches[0, 0, 1])
        adam_probe = arm.model.emb.weight[token].detach()
        muon_probe = arm.model.attn0_wq.weight[0].detach()
        before = [param.clone() for param in (adam_probe, muon_probe)]

    losses = []
    effective = raw = 0
    for ids in batches:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, stats = arm.model(ids, ids)
        ntp = stats['ntp']
        if not math.isfinite(ntp):
            raise FloatingPointError(f'Non-finite NTP loss at update {step}')
        losses.append(ntp)
        effective += ids[:, 1:].numel()
        raw += ids.numel()
        (loss / len(batches)).backward()
    if (effective, raw) != token_counts(cfg['global_batch'], cfg['seq']):
        raise ValueError('Observed training target counts differ from the configured update')

    norm = torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 1.0, error_if_nonfinite=True)
    arm.adam.step()
    arm.muon.step(lr)
    if smoke:
        for previous, current in zip(before, (adam_probe, muon_probe), strict=True):
            if torch.equal(previous, current) or not torch.isfinite(current).all():
                raise RuntimeError('First update did not produce a finite parameter change in both optimizers')
    arm.model.zero_grad(set_to_none=True)
    arm.rng = capture_rng()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(event='train', step=step, loss=math.fsum(losses) / len(losses), lr=lr,
                grad_norm=float(norm), effective_tokens=effective, raw_tokens=raw,
                tokens_seen=step * effective, raw_tokens_seen=step * raw, seconds=seconds,
                effective_tokens_per_second=effective / seconds,
                raw_tokens_per_second=raw / seconds,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                cuda_reserved_bytes=torch.cuda.memory_reserved())


@torch.no_grad()
def evaluate(model, val, buckets, batch, device, limit, window=None):
    model.eval()
    rows = val[:limit]
    n_buckets = int(buckets.max()) + 1
    sums = torch.zeros(n_buckets, device=device, dtype=torch.float64)
    counts = torch.zeros_like(sums)
    total = sums.new_zeros(())
    targets = 0
    for i in range(0, len(rows), batch):
        ids = torch.from_numpy(rows[i:i + batch].astype(np.int64)).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(ids, targets=None, eval_window=window)
        tgt = ids[:, 1:].reshape(-1)
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), tgt, reduction='none')
        values = ce.double()
        total += values.sum()
        targets += ce.numel()
        index = buckets[tgt]
        sums.index_add_(0, index, values)
        counts.index_add_(0, index, torch.ones_like(values))
        del logits
    model.train()
    return dict(loss=float(total / targets), buckets=(sums / counts.clamp(min=1)).tolist(),
                bucket_targets=counts.to(torch.int64).tolist(), eval_targets=targets)


def train_scalars(record):
    step, tokens, loss = record['step'], record['tokens_seen'], record['loss']
    return {
        'tokens/train_lm_loss': (tokens, loss),
        'tokens/train_total_loss': (tokens, loss),
        'progress/optimizer_step': (tokens, step),
        'updates/train_lm_loss': (step, loss),
        'updates/learning_rate': (step, record['lr']),
        'progress/tokens_seen': (step, tokens),
        'progress/effective_tokens_per_update': (step, record['effective_tokens']),
    }


def verify_smoke_tensorboard(log_dir, record):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(log_dir), size_guidance={'scalars': 0}).Reload()
    expected = train_scalars(record)
    actual_tags = set(events.Tags()['scalars'])
    if actual_tags != set(expected):
        raise RuntimeError(f'{log_dir}: unexpected first-update TensorBoard scalar tags {sorted(actual_tags)}')
    for tag, (step, value) in expected.items():
        observations = events.Scalars(tag)
        if len(observations) != 1:
            raise RuntimeError(f'{log_dir}: expected one event for {tag}, found {len(observations)}')
        event = observations[0]
        if event.step != step:
            raise RuntimeError(f'{log_dir}: {tag} coordinate {event.step}, expected {step}')
        # SummaryWriter stores these scalar values as float32.
        if not math.isfinite(event.value) or event.value != float(np.float32(value)):
            raise RuntimeError(f'{log_dir}: {tag} value {event.value}, expected finite {value}')


def emit_train(log, writer, name, record):
    log.write(json_line(record))
    log.flush()
    step, loss = record['step'], record['loss']
    for tag, (coordinate, value) in train_scalars(record).items():
        writer.add_scalar(tag, value, coordinate)
    print(f'{name} {step} loss={loss:.6f} sec={record["seconds"]:.3f} '
          f'targets/s={record["effective_tokens_per_second"]:.0f} '
          f'peak={record["cuda_peak_allocated_bytes"] / 2**30:.2f} GiB '
          f'reserved={record["cuda_reserved_bytes"] / 2**30:.2f} GiB lr={record["lr"]:.8g}', flush=True)


def train(source, data, out):
    from torch.utils.tensorboard import SummaryWriter

    cfg = source.get_d3_v6_configs()['D3_v6_d640_iso440m']
    cfg['steps'] = STEPS
    seq, mb = cfg['seq'], cfg['micro_batch']
    accum = cfg['global_batch'] // mb
    paths = {name: data / name for name in ('train.bin', 'val.npy', 'tok_bucket.npy')}
    config = dict(model=cfg, arms=list(ARMS), autocast='bfloat16', accum=accum,
                  effective_tokens_per_update=130944, raw_tokens_per_update=131072,
                  data_sha256={name: digest(path) for name, path in paths.items()},
                  source_sha256={Path(path).name: digest(Path(path)) for path in (
                      source.__file__, inspect.getfile(source.build_opt_v5),
                      inspect.getfile(source.build_opt_v5.__globals__['FastMuonUpdater']),
                      inspect.getfile(source.FastGroupedSwiGLUMoE), __file__)})
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Run configuration, source or data changed since startup')
    else:
        write_json(config_path, config)

    device = torch.device('cuda:0')
    train_mm = np.memmap(paths['train.bin'], dtype=np.uint16, mode='r')
    n_rows = len(train_mm) // seq
    train_rows = train_mm[:n_rows * seq].reshape(n_rows, seq)
    val = np.load(paths['val.npy'])
    buckets = torch.from_numpy(np.load(paths['tok_bucket.npy'])).to(device, dtype=torch.long)
    sampler = Sampler(n_rows, mb, cfg['seed'])
    np.random.seed(cfg['seed'])

    models = {}
    for name, cls in zip(ARMS, (source.V6LeanLoopLM, latest_class(source.V6LeanLoopLM)), strict=True):
        torch.manual_seed(cfg['seed'])
        net = cls(cfg).to(device)
        adam, muon = source.build_opt_v5(net, cfg, cfg['lr'])
        models[name] = Arm(net, adam, muon, capture_rng())
    equal_tree(models['latest'].model.state_dict(), models['full'].model.state_dict())
    model_stats = source.compute_v6_stats(cfg, models['full'].model)

    rolling = out / 'checkpoint.pt'
    smoke_path = out / 'smoke.json'
    completed = 0
    if rolling.exists():
        saved = load_checkpoint(rolling)
        if saved['config'] != config:
            raise ValueError('Checkpoint and run configuration differ')
        completed, smoke = saved['step'], saved['smoke']
        sampler.load_state_dict(saved['sampler'])
        np.random.set_state(saved['numpy_rng'])
        for name, arm in models.items():
            arm.load_state_dict(saved['arms'][name])
        del saved
        # The verified checkpoint can be published just before the smoke report.
        if not smoke_path.exists():
            write_json(smoke_path, smoke)
    if completed == STEPS:
        return

    segment = f'from_{completed:06d}_{uuid.uuid4().hex}'
    startup = dict(event='start', resume_step=completed, segment=segment, device=torch.cuda.get_device_name(device),
                   torch_version=str(torch.__version__), train_rows=n_rows, val_rows=len(val), stats=model_stats)
    print(json_line(startup), end='', flush=True)
    with ExitStack() as stack:
        logs, writers = {}, {}
        for name in ARMS:
            directory = out / name
            directory.mkdir(exist_ok=True)
            logs[name] = stack.enter_context((directory / f'{segment}.jsonl').open('x', encoding='utf-8'))
            logs[name].write(json_line(startup))
            writers[name] = SummaryWriter(str(directory / 'tensorboard' / segment))
            stack.callback(writers[name].close)

        for step in range(completed + 1, STEPS + 1):
            indices = sampler.next_update(accum)
            host = train_rows[indices].astype(np.int64)
            # Both arms receive the very same tensor in the very same microbatch order.
            paired = torch.from_numpy(host).to(device)
            records = {}
            for name, arm in models.items():
                records[name] = update(arm, paired, cfg, step, smoke=step == 1)
                emit_train(logs[name], writers[name], name, records[name])

            if step == 1:
                for record in records.values():
                    if (record['effective_tokens'], record['raw_tokens']) != (130944, 131072):
                        raise ValueError('Smoke requires 130944 effective targets and 131072 input tokens per arm')
                for name in ARMS:
                    writers[name].flush()
                for name in ARMS:
                    verify_smoke_tensorboard(writers[name].log_dir, records[name])
                smoke = dict(step=step, passed=True, shared_batch=True, same_initial_state=True,
                             input_sha256=hashlib.sha256(host.tobytes()).hexdigest(),
                             row_indices=indices.tolist(), arms=records, checkpoint_roundtrip=True,
                             tensorboard_verified=True, tensorboard_segment=segment)

            if step == 250 or step % cfg['eval_every'] == 0 or step == STEPS:
                for name, arm in models.items():
                    restore_rng(arm.rng)
                    result = evaluate(arm.model, val, buckets, min(mb * 2, 16), device,
                                      None if step == STEPS else 1024)
                    record = dict(event='eval', step=step, tokens_seen=records[name]['tokens_seen'],
                                  raw_tokens_seen=records[name]['raw_tokens_seen'], **result)
                    logs[name].write(json_line(record))
                    print(f'{name} {step} val={result["loss"]:.6f} targets={result["eval_targets"]}', flush=True)
                    writers[name].add_scalar('tokens/val_lm_loss', result['loss'], record['tokens_seen'])
                    writers[name].add_scalar('updates/val_lm_loss', result['loss'], step)
                    if step == STEPS:
                        for window in (32, 128, 512, 1024):
                            context = evaluate(arm.model, val, buckets, min(mb * 2, 16), device, 1024,
                                               window if window < seq else None)
                            logs[name].write(json_line(dict(event='eval_context', step=step, window=window, **context)))
                    arm.rng = capture_rng()
                    logs[name].flush()

            if step in MILESTONES:
                save_checkpoint(out / f'weights_{step:06d}.pt',
                                dict(step=step, config=config,
                                     arms={name: arm.model.state_dict() for name, arm in models.items()}))
            if step == 1 or step % 100 == 0 or step in MILESTONES:
                for name in ARMS:
                    writers[name].flush()
                    os.fsync(logs[name].fileno())
                algo, keys, ptr, has_gauss, cached = np.random.get_state()
                save_checkpoint(rolling, dict(config=config, step=step, smoke=smoke,
                                               sampler=sampler.state_dict(),
                                               numpy_rng=(algo, keys.tolist(), ptr, has_gauss, cached),
                                               arms={name: arm.state_dict() for name, arm in models.items()}),
                                verify=step == 1)
                if step == 1:
                    write_json(smoke_path, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import train_d3_v6_ceiling as source

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(source, args.data, args.out)


if __name__ == '__main__':
    main()
