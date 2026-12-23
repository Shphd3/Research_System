"""Verify and time paired V6 cache inference on fixed token sequences."""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from v6score import disable_tf32, load_net
from v6cache import create, materialized, step
from value_quant import make_plan, move_plan
from test_v6cache import full_history_step


ARMS = ('native', 'direct', 'matrix', 'scalar')
RTOL, ATOL = 1e-5, 2e-5
CACHE_DTYPE = torch.float16


def rotated_arms(arms, round_index):
    offset = round_index % len(arms)
    return (*arms[offset:], *arms[:offset])


def differences(reference, actual, *, check=False, kl=False):
    error = (reference - actual).abs()
    if not torch.isfinite(error).all():
        raise FloatingPointError('Non-finite cache logit comparison')
    if check:
        torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)
    result = {
        'max_abs': error.max().item(),
        'sum_abs': error.sum(dtype=torch.float64).item(),
        'logit_count': error.numel(),
        'argmax_different': (reference.argmax(-1) != actual.argmax(-1)).sum().item(),
        'position_count': reference.shape[0] * reference.shape[1],
    }
    if kl:
        ref_logp = reference.double().log_softmax(dim=-1)
        actual_logp = actual.double().log_softmax(dim=-1)
        divergence = (ref_logp.exp() * (ref_logp - actual_logp)).sum(dim=-1)
        if not torch.isfinite(divergence).all():
            raise FloatingPointError('Non-finite cache KL')
        result['kl_mean'] = divergence.mean().item()
    return result


def combine_differences(chunks):
    logit_count = sum(chunk['logit_count'] for chunk in chunks)
    position_count = sum(chunk['position_count'] for chunk in chunks)
    flips = sum(chunk['argmax_different'] for chunk in chunks)
    return {'max_abs': max(chunk['max_abs'] for chunk in chunks),
            'mean_abs': sum(chunk['sum_abs'] for chunk in chunks) / logit_count,
            'logit_count': logit_count, 'position_count': position_count,
            'argmax_different': flips, 'argmax_flip_rate': flips / position_count}


def cache_report(cache, expected_t):
    if cache.t != expected_t:
        raise AssertionError(f'Expected cache length {expected_t}, got {cache.t}')
    storages = [tensor.untyped_storage() for tensor in cache.buffers.values()]
    if len({storage._cdata for storage in storages}) != len(storages):
        raise AssertionError('Cache buffers share storage')
    buffers = {}
    for name, tensor in cache.buffers.items():
        storage_bytes = tensor.untyped_storage().nbytes()
        if (not tensor.is_contiguous() or tensor.storage_offset() != 0
                or storage_bytes != tensor.numel() * tensor.element_size()):
            raise AssertionError(f'Unexpected storage layout for {name}')
        live = tensor[..., :cache.t, :].numel() * tensor.element_size()
        buffers[name] = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype),
                         'bytes': storage_bytes, 'logical_bytes': live}
    return {'t': cache.t, 'capacity': cache.capacity, 'nbytes': cache.nbytes(),
            'logical_bytes': cache.logical_bytes(), 'plan_bytes': cache.plan_bytes(), 'buffers': buffers}


@torch.inference_mode()
def verify(net, ids, plan, decode_count, *, create_cache=create, append=step):
    batch, length = ids.shape
    boundary = length - decode_count
    reference = materialized(net, ids, plan, dtype=CACHE_DTYPE)
    cache = create_cache(net, batch, length, ids.device, plan=plan, dtype=CACHE_DTYPE)
    entire = append(net, ids, cache)
    prefill_check = combine_differences([differences(reference, entire, check=True)])
    cache_report(cache, length)
    materialized_tail = reference[:, boundary:].clone()
    del entire, reference, cache

    cache = create_cache(net, batch, length, ids.device, plan=plan, dtype=CACHE_DTYPE)
    history, tail, chunk_diffs = {}, [], []
    chunks = (ids[:, :boundary], *ids[:, boundary:].split(1, dim=1))
    start = 0
    for index, chunk in enumerate(chunks):
        expected = full_history_step(net, chunk, start, history, plan)
        actual = append(net, chunk, cache)
        chunk_diffs.append(differences(expected, actual, check=True))
        if index == 0:
            prefill_logical = cache.logical_bytes()
        else:
            tail.append(actual)
        start += chunk.shape[1]
        del expected, actual
    cross = differences(materialized_tail, torch.cat(tail, dim=1), kl=True)
    return {'full_prefill': prefill_check, 'chunked_same_shape': combine_differences(chunk_diffs),
            'chunked_by_position_block': [combine_differences([diff]) for diff in chunk_diffs],
            'decode_vs_full': {**combine_differences([cross]), 'kl_mean': cross['kl_mean']},
            'prefill_logical_bytes': prefill_logical, 'cache': cache_report(cache, length)}


@torch.inference_mode()
def timed_run(net, ids, plan, decode_count, *, create_cache=create, append=step):
    """Measure a whole-network prefill and single-token appends on the active stream."""
    device = ids.device
    batch, length = ids.shape
    boundary = length - decode_count
    prefix = ids[:, :boundary]
    suffix = ids[:, boundary:].split(1, dim=1)
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        idle_bytes = torch.cuda.memory_allocated(device)
        cache = create_cache(net, batch, length, device, plan=plan, dtype=CACHE_DTYPE)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(decode_count + 1)]
        for begin, end in events:
            begin.record()
            end.record()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        begin, end = events[0]
        begin.record()
        prefill_logits = append(net, prefix, cache)
        end.record()
        torch.cuda.synchronize(device)
        prefill_peak = torch.cuda.max_memory_allocated(device)
        del prefill_logits
        torch.cuda.reset_peak_memory_stats(device)

        started = perf_counter()
        for chunk, (begin, end) in zip(suffix, events[1:], strict=True):
            begin.record()
            logits = append(net, chunk, cache)
            end.record()
            del logits
        torch.cuda.synchronize(device)
        wall_ms = (perf_counter() - started) * 1000
        decode_peak = torch.cuda.max_memory_allocated(device)

        prefill_ms = events[0][0].elapsed_time(events[0][1])
        decode_ms = [begin.elapsed_time(end) for begin, end in events[1:]]
        if cache.t != length:
            raise AssertionError(f'Expected cache length {length}, got {cache.t}')
        return {'prefill_event_ms': prefill_ms, 'decode_event_ms': decode_ms,
                'decode_event_total_ms': sum(decode_ms), 'decode_event_mean_ms': sum(decode_ms) / decode_count,
                'decode_wall_group_ms': wall_ms, 'decode_wall_mean_ms': wall_ms / decode_count,
                'decode_wall_ms_per_token': wall_ms / (batch * decode_count),
                'model_bytes': idle_bytes, 'prefill_peak_allocated_bytes': prefill_peak,
                'decode_peak_allocated_bytes': decode_peak, 'cache_bytes': cache.nbytes(),
                'cache_logical_bytes': cache.logical_bytes(), 'plan_bytes': cache.plan_bytes()}


def percentiles(values):
    median, p95 = np.percentile(values, (50, 95))
    return {'median': float(median), 'p95': float(p95)}


def summarize(runs):
    metrics = ('prefill_event_ms', 'decode_event_total_ms', 'decode_event_mean_ms',
               'decode_wall_group_ms', 'decode_wall_mean_ms', 'decode_wall_ms_per_token',
               'model_bytes', 'prefill_peak_allocated_bytes', 'decode_peak_allocated_bytes')
    result = {key: percentiles([run[key] for run in runs]) for key in metrics}
    by_run = [run['decode_event_ms'] for run in runs]
    result['decode_event_ms_pooled'] = percentiles([value for group in by_run for value in group])
    result['decode_event_ms_by_step'] = [percentiles(values) for values in zip(*by_run, strict=True)]
    return result


def benchmark_length(net, ids, cpu_plans, decode_count, warmup, repeat, verify_only):
    arms = tuple(cpu_plans)
    results = {arm: {'runs': [], 'warmup_runs': []} for arm in arms}

    for arm in arms:
        plan = cpu_plans[arm]
        plan = None if plan is None else move_plan(plan, ids.device)
        results[arm]['model_bytes'] = torch.cuda.memory_allocated(ids.device)
        result = verify(net, ids, plan, decode_count)
        results[arm]['verification'] = result
        print(f'T={ids.shape[1]} arm={arm} cache={result["cache"]["nbytes"]} B '
              f'chunked_max_abs={result["chunked_same_shape"]["max_abs"]:.3g}', flush=True)
        del plan

    if not verify_only:
        for label, rounds in (('warmup_runs', warmup), ('runs', repeat)):
            for round_index in range(rounds):
                for order, arm in enumerate(rotated_arms(arms, round_index)):
                    plan = cpu_plans[arm]
                    plan = None if plan is None else move_plan(plan, ids.device)
                    run = timed_run(net, ids, plan, decode_count)
                    results[arm][label].append({'round': round_index, 'order': order, **run})
                    del plan
        for arm, data in results.items():
            data['summary'] = summarize(data['runs'])
            prefill = data['summary']['prefill_event_ms']['median']
            decode = data['summary']['decode_event_mean_ms']['median']
            print(f'T={ids.shape[1]} arm={arm} prefill={prefill:.3f} ms decode={decode:.3f} ms/step',
                  flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=(128, 512))
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--decode', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeat', type=int, default=15)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS[:3])
    parser.add_argument('--bits', type=int, choices=(2, 3, 4, 8), default=3)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda', torch.cuda.current_device())
    disable_tf32(device)
    net = load_net(args.ckpt, device=device)
    torch.cuda.synchronize(device)
    model_only = torch.cuda.memory_allocated(device)
    rows = np.load(args.rows, mmap_mode='r')
    if not 0 < args.decode < min(args.lengths) or not 0 < args.batch <= len(rows):
        raise ValueError('Each length needs a nonempty prefill and all requested input rows')
    if max(args.lengths) > min(rows.shape[1], net.cos.shape[-2]):
        raise ValueError('Requested length exceeds the input rows or the checkpoint context')
    if not args.verify_only and (args.warmup < 0 or args.repeat <= 0):
        raise ValueError('Timing requires nonnegative warmup and at least one measured repeat')
    stats = torch.load(args.stats, map_location='cpu', weights_only=True)
    plans = {arm: None if arm == 'native' else make_plan(stats, arm, args.bits) for arm in args.arms}
    properties = torch.cuda.get_device_properties(device)
    report = {
        'command': sys.argv, 'gpu': properties.name, 'gpu_index': device.index,
        'gpu_total_memory_bytes': properties.total_memory,
        'compute_capability': [properties.major, properties.minor], 'python': platform.python_version(),
        'platform': platform.platform(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'numpy': np.__version__,
        'checkpoint_step': net.checkpoint_step, 'params': sum(p.numel() for p in net.parameters()),
        'model_only_allocated_bytes': model_only, 'batch': args.batch, 'decode_steps': args.decode,
        'arms': list(plans), 'bits': args.bits, 'cache_dtype': str(CACHE_DTYPE), 'compute_dtype': 'torch.float32',
        'deterministic': True, 'tf32': False, 'verify_only': args.verify_only,
        'rtol': RTOL, 'atol': ATOL, 'warmup_rounds': args.warmup, 'repeat_rounds': args.repeat,
        'measurement': {
            'model_bytes': 'idle allocated CUDA bytes with one arm plan and input, before cache creation',
            'peak_bytes': 'peak allocated CUDA bytes including model, one plan and cache',
            'timing': 'whole model including logits, excluding setup and verification',
            'decode_wall': 'wall time for the full decode group through final CUDA synchronization',
            'decode_event': 'one CUDA event pair per decode step',
            'comparison': 'absolute logit error over vocabulary entries, flips over token positions',
            'kl': 'mean KL from materialized to streaming at the last decode positions',
        }, 'lengths': {},
    }
    for length in args.lengths:
        ids = torch.tensor(rows[:args.batch, :length], dtype=torch.long, device=device)
        report['lengths'][length] = benchmark_length(net, ids, plans, args.decode, args.warmup,
                                                     args.repeat, args.verify_only)
        del ids
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
