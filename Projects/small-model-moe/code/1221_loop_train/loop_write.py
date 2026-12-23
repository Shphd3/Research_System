"""Replay one counterfactual Muon write to repeated V7 linear maps."""

import argparse
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

import bias_causality as bc
from evaluate_history import save_json
from home_replay import save_npz
import panels
import role_transfer as rt
import route


ARMS = ('parent', 'zero', 'plain', 'late', 'early', 'reverse', 'always', 'late_ffn', 'late_attn')
STAGES = ((1, 2, 3), (4, 5, 6), (7, 8, 9))
PAIR_FIELDS = ('nonzero_pairs', 'negative_pairs', 'negative_abs_sum',
               'rotated_negative_abs_sum', 'positive_abs_sum')


class Matrix(NamedTuple):
    name: str
    stage: int
    group: str
    loops: tuple
    layer: nn.Linear


def matrix_specs(model):
    bc.require(tuple(model.body_layer_map) == (0, 0, 0, 1, 1, 1, 2, 2, 2)
               and tuple(model.shared_stage_map) == (0, 0, 0, 0, 1, 1, 1, 2, 2, 2),
               'Unexpected V7 attention or shared FFN stage map')
    specs = []
    for s, loops in enumerate(STAGES):
        for name in ('body_wq', 'body_wo'):
            specs.append(Matrix(f'{name}.{s}', s, 'attn', loops, getattr(model, name)[s]))
        for name in ('sh_w1_list', 'sh_w3_list', 'sh_w2_list'):
            specs.append(Matrix(f'ffn.{name}.{s}', s, 'ffn', (0, *loops) if s == 0 else loops,
                                getattr(model.ffn, name)[s]))
    bc.require(all(isinstance(m.layer, nn.Linear) and m.layer.bias is None and m.layer.weight.dtype == torch.float32
                   for m in specs) and len({id(m.layer.weight) for m in specs}) == len(specs),
               'Expected distinct FP32 biasless linear weights')
    return specs


def key_rotation(h, g, u, v):
    """Compute the key perturbation and pair statistics for aligned FP32 rows."""
    a = (h * u).sum(dim=1)
    b = (g * v).sum(dim=1)
    h2, u2 = h.square().sum(dim=1), u.square().sum(dim=1)
    product = h2 * u2
    cosine2 = a.square() / torch.where(product != 0, product, 1.)
    projection = a / torch.where(u2 != 0, u2, 1.)
    dh = cosine2[:, None] * h - projection[:, None] * u
    overlap = a * b
    conflict = overlap < 0
    negative = torch.where(conflict, -overlap, 0.)
    stats = torch.stack(((overlap != 0).sum(dtype=torch.float64), conflict.sum(dtype=torch.float64),
                         negative.sum(dtype=torch.float64), (negative * cosine2).sum(dtype=torch.float64),
                         overlap.clamp_min(0).sum(dtype=torch.float64)))
    return dh, conflict, stats


def oriented_calls(calls, orientation):
    if orientation == 'late':
        return calls[:-1], calls[-1]
    if orientation == 'early':
        return calls[1:], calls[0]
    raise ValueError(f'Unknown orientation: {orientation}')


@torch.no_grad()
def accumulate(calls, reconstructed, corrections, pair_stats):
    calls = [(h.float(), g.float()) for h, g in calls]
    for h, g in calls:
        reconstructed.addmm_(g.T, h)
    for orientation in ('late', 'early'):
        modified, (u, v) = oriented_calls(calls, orientation)
        for h, g in modified:
            dh, conflict, stats = key_rotation(h, g, u, v)
            corrections[orientation].addmm_(g.T, dh * conflict[:, None])
            pair_stats[orientation].add_(stats)
            if orientation == 'late':
                corrections['always'].addmm_(g.T, dh)


def capture_call(records):
    def forward_hook(_module, args, output):
        # The module sees its input before Linear autocast rounds it.
        h = args[0].detach().to(torch.bfloat16).flatten(0, -2).contiguous()
        bc.require(output.dtype == torch.bfloat16, 'Expected BF16 linear output under autocast')
        record = [h, None]
        records.append(record)

        def backward_hook(grad):
            bc.require(record[1] is None and grad.dtype == torch.bfloat16, 'Unexpected linear output gradient')
            record[1] = grad.detach().flatten(0, -2).contiguous()

        output.register_hook(backward_hook)

    return forward_hook


def source_gradients(model, rows, specs):
    micros = rt.ROWS // rt.MICRO
    records = {m.name: [] for m in specs}
    reconstructed = {m.name: torch.zeros_like(m.layer.weight) for m in specs}
    corrections = {m.name: {arm: torch.zeros_like(m.layer.weight) for arm in ('late', 'early', 'always')} for m in specs}
    pair_stats = {m.name: {arm: m.layer.weight.new_zeros(len(PAIR_FIELDS), dtype=torch.float64)
                           for arm in ('late', 'early')} for m in specs}
    losses = []
    with rt.source_training(model), ExitStack() as hooks:
        for m in specs:
            hooks.enter_context(m.layer.register_forward_hook(capture_call(records[m.name])))
        for ids in rows.split(rt.MICRO):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(ids, targets=ids)[0]
            (loss / micros).backward()
            losses.append(loss.detach().float())
            del loss
            for m in specs:
                calls = records[m.name]
                n = ids.numel()
                bc.require(len(calls) == len(m.loops) and all(
                    h.shape == (n, m.layer.in_features) and g is not None and g.shape == (n, m.layer.out_features)
                    for h, g in calls), f'{m.name}: unexpected linear call or gradient layout')
                accumulate(calls, reconstructed[m.name], corrections[m.name], pair_stats[m.name])
                calls.clear()
        bc.require(len(losses) == micros, 'Unexpected source microbatch count')
        selected = {id(m.layer.weight) for m in specs}
        other_sq = torch.stack([p.grad.detach().norm().double().square() for p in model.parameters()
                                if p.grad is not None and id(p) not in selected]).sum().item()
        native = {m.name: m.layer.weight.grad.detach() for m in specs}
        full_norm = math.sqrt(other_sq + sum(float(g.norm()) ** 2 for g in native.values()))
        source_loss = float(torch.stack(losses).mean())
        bc.require(math.isfinite(full_norm) and full_norm < 1 and math.isfinite(source_loss), 'Invalid or clipped source gradient')

    stats = {}
    for m in specs:
        name = m.name
        exact = native[name]
        error = float((reconstructed[name] - exact).norm() / exact.norm())
        bc.require(math.isfinite(error) and error < .06, f'{name}: FP32 reconstruction error {error}')
        stats[name] = dict(reconstruction_relative_error=error, native_grad_norm=float(exact.norm()),
                           pairs={direction: dict(zip(PAIR_FIELDS, values.tolist(), strict=True))
                                  for direction, values in pair_stats[name].items()})
    return native, corrections, other_sq, stats, dict(loss=source_loss, full_grad_norm=full_norm, microbatches=micros)


def corrected_gradient(arm, group, native, correction):
    if arm == 'zero':
        return torch.zeros_like(native)
    if arm == 'reverse':
        return native - correction['late']
    if arm in ('late', 'early', 'always'):
        return native + correction[arm]
    if arm == f'late_{group}':
        return native + correction['late']
    return native


@torch.no_grad()
def muon_weights(grads, parents, momentum, updater, hyper, lr):
    # The caller supplies matrices in their original Muon parameter order.
    params = [nn.Parameter(weight.clone()) for weight in parents]
    muon = updater(params, **hyper)
    for param, buf, old, grad in zip(params, muon.bufs, momentum, grads, strict=True):
        buf.copy_(old)
        param.grad = grad.clone()
    muon.step(lr)
    result = tuple(p.detach() for p in params)
    bc.require(all(torch.isfinite(p).all() for p in result), 'Non-finite post-Muon weight')
    return result


def grad_stats(native, gradient):
    change = gradient - native
    n, c = float(native.norm()), float(change.norm())
    cosine = float(torch.dot(native.flatten(), change.flatten())) / (n * c) if n and c else None
    return dict(native_grad_norm=n, correction_norm=c, correction_native_cosine=cosine)


@torch.no_grad()
def replay(model, receiver, buckets, specs, parents, momentum, updater, hyper, lr, native, corrections, other_sq, device):
    model.eval()
    masks = panels.masks(receiver, buckets)
    plain_grads = tuple(native[m.name] for m in specs)
    plain = muon_weights(plain_grads, parents, momentum, updater, hyper, lr)
    update_norms = [float((new - old).norm()) for new, old in zip(plain, parents, strict=True)]
    arrays, stats = {}, {}
    count = None
    try:
        for arm in ARMS:
            if arm == 'parent':
                weights = parents
                grad_norm = None
                by_matrix = {m.name: {} for m in specs}
            else:
                grads = tuple(corrected_gradient(arm, m.group, native[m.name], corrections[m.name]) for m in specs)
                grad_norm = math.sqrt(other_sq + sum(float(g.norm()) ** 2 for g in grads))
                bc.require(math.isfinite(grad_norm) and grad_norm < 1., f'{arm}: gradient would be clipped')
                weights = plain if arm == 'plain' else muon_weights(grads, parents, momentum, updater, hyper, lr)
                by_matrix = {m.name: grad_stats(native[m.name], grad) for m, grad in zip(specs, grads, strict=True)}
                del grads
            distances = []
            for m, actual, reference, update in zip(specs, weights, plain, update_norms, strict=True):
                distance = float((actual - reference).norm())
                distances.append(distance)
                by_matrix[m.name].update(plain_update_norm=update, distance_from_plain=distance,
                                         distance_relative_to_plain_update=distance / update if update else None)
                m.layer.weight.copy_(actual)
            del weights, actual
            sums, counts, _ = panels.evaluate(model, receiver, masks, rt.MICRO, device)
            bc.require(sums.shape == counts.shape == (rt.ROWS, len(panels.NAMES)), 'Unexpected receiver panel layout')
            if count is None:
                count = counts
            else:
                bc.require(np.array_equal(counts, count), f'{arm}: receiver denominators changed')
            arrays[arm] = sums
            total_update, total_distance = math.hypot(*update_norms), math.hypot(*distances)
            stats[arm] = dict(full_grad_norm=grad_norm, matrices=by_matrix, distance_from_plain=total_distance,
                              distance_relative_to_plain_update=total_distance / total_update if total_update else None)
    finally:
        for m, parent in zip(specs, parents, strict=True):
            m.layer.weight.copy_(parent)
    return dict(arrays, count=count), stats


def sample_receipt(indices, rows):
    return dict(rows=indices.tolist(), row_indices_sha256=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),
                input_sha256=hashlib.sha256(rows.astype('<u2', copy=False).tobytes()).hexdigest(),
                microbatch_sha256=rt.batch_hashes(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'data', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--start-pair', type=int, choices=range(rt.PAIRS), default=0)
    parser.add_argument('--pairs', type=int, choices=range(1, rt.PAIRS + 1), default=1)
    args = parser.parse_args(argv)
    stop = args.start_pair + args.pairs
    if stop > rt.PAIRS:
        parser.error('Requested pairs exceed the fixed sample')
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 128
    model, cfg, _ = bc.load_model(args.parent)
    import runner
    import train_d3_v6_ceiling as source

    route.attach(model, 'defer_compact')
    specs = matrix_specs(model)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    indices = {m.name: next(i for i, p in enumerate(muon.params) if p is m.layer.weight) for m in specs}
    specs.sort(key=lambda m: indices[m.name])
    updater, hyper = type(muon), dict(lr_mult=muon.lr_mult, momentum=muon.momentum, wd=muon.wd)
    del adam, muon
    device = specs[0].layer.weight.device
    parents = tuple(m.layer.weight.detach().clone() for m in specs)
    saved = runner.load_checkpoint(args.parent)
    sampler = saved['sampler']
    data_path, bucket_path = (args.data / key for key in ('train.bin', 'tok_bucket.npy'))
    data = rt.load_train_rows(data_path, sampler['permutation'])
    count = rt.PAIRS * 2 * rt.ROWS
    bc.require(sampler['cursor'] == rt.CURSOR, 'Unexpected parent sampler cursor')
    rows = sampler['permutation'][rt.CURSOR:rt.CURSOR + count].cpu().numpy().copy()
    bc.require(rows.size == np.unique(rows).size == count and ((0 <= rows) & (rows < len(data))).all(),
               'Invalid fixed sample row indices')
    rows = rows.reshape(rt.PAIRS, 2, rt.ROWS)
    buffers = saved['arms']['base']['muon']
    momentum = tuple(buffers[indices[m.name]].to(device) for m in specs)
    bc.require(all(buf.shape == p.shape for buf, p in zip(momentum, parents, strict=True)), 'Invalid saved Muon shapes')
    expected_sha = saved['config']['data_sha256']
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == expected_sha['tok_bucket.npy'], 'Frequency buckets differ from parent')
    train_sha = expected_sha['train.bin']
    del buffers, sampler, saved
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid vocabulary bucket layout')
    lr = runner.learning_rate(cfg, bc.PARENT_STEP + 1)

    receipts = []
    for i in range(args.start_pair, stop):
        pair_started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        a_rows, b_rows = rows[i]
        a, b = data[a_rows], data[b_rows]
        a_ids = torch.from_numpy(a.astype(np.int64)).to(device)
        with torch.random.fork_rng(devices=[device.index]):
            native, corrections, other_sq, geometry, stats = source_gradients(model, a_ids, specs)
        arrays, arms = replay(model, b, buckets, specs, parents, momentum, updater, hyper, lr,
                             native, corrections, other_sq, device)
        del native, corrections, a_ids
        path = args.output / f'pair_{i:02d}.npz'
        save_npz(path, source_rows=a_rows, receiver_rows=b_rows, **arrays)
        receipts.append(dict(pair=i, file=path.name, sha256=bc.digest(path), complete=True,
                             source=sample_receipt(a_rows, a), receiver=sample_receipt(b_rows, b),
                             gradient_geometry=geometry, arms=arms, seconds=perf_counter() - pair_started,
                             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), **stats))
        print(f'Completed {path.name}', flush=True)
    save_json(args.output / 'done.json', dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha,
              data=str(args.data.resolve()), data_sha256={'train.bin': train_sha, 'tok_bucket.npy': bucket_sha},
              train_sha256_source='parent config; corpus bytes verified externally', parent_step=bc.PARENT_STEP,
              update_step=bc.PARENT_STEP + 1, learning_rate=lr, muon=hyper, sampler_cursor=rt.CURSOR,
              matrices={m.name: dict(stage=m.stage, group=m.group, loops=m.loops, muon_index=indices[m.name],
                                    shape=list(m.layer.weight.shape)) for m in specs},
              groups=panels.NAMES, arms=ARMS, pairs=receipts, seconds=perf_counter() - started))


if __name__ == '__main__':
    main()
