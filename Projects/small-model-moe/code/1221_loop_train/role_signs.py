"""Separate key and adjoint signs in repeated V7 linear writes."""

import argparse
from contextlib import ExitStack
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import bias_causality as bc
from evaluate_history import save_json
import loop_write as lw
import role_transfer as rt
import route


PAIRS = 4
QUADRANTS = ('++', '+-', '-+', '--')
FIELDS = (*[f'count_{q}' for q in QUADRANTS], *[f'abs_mass_{q}' for q in QUADRANTS],
          'zero_count', 'position_count', 'abs_mass', 'positive_abs_mass', 'negative_abs_mass',
          'active_count', 'sum_c', 'sum_c2', 'sum_h2', 'sum_cu2', 'sum_c2_g2', 'sum_v2')


def shift_documents(u, v, length):
    """Move both factors of the earlier call by one packed row."""
    return tuple(x.reshape(-1, length, x.shape[-1]).roll(1, dims=0).reshape_as(x) for x in (u, v))


def position_stats(u, v, h, g):
    """Summarize aligned rows, reducing every sum in FP64."""
    a = (u * h).sum(dim=1, dtype=torch.float64)
    b = (v * g).sum(dim=1, dtype=torch.float64)
    mass = (a * b).abs()
    quadrants = torch.stack(((a > 0) & (b > 0), (a > 0) & (b < 0),
                             (a < 0) & (b > 0), (a < 0) & (b < 0)))
    counts = quadrants.sum(dim=1, dtype=torch.float64)
    masses = (quadrants * mass).sum(dim=1)
    u2 = u.square().sum(dim=1, dtype=torch.float64)
    c = (-a / torch.where(u2 != 0, u2, 1.)).relu()
    c2 = c.square()
    g2 = g.square().sum(dim=1, dtype=torch.float64)
    totals = torch.stack((((a == 0) | (b == 0)).sum(dtype=torch.float64), a.new_tensor(a.numel()),
                          mass.sum(), masses[0] + masses[3], masses[1] + masses[2],
                          (c > 0).sum(dtype=torch.float64), c.sum(), c2.sum(),
                          h.square().sum(dtype=torch.float64), (c2 * u2).sum(), (c2 * g2).sum(),
                          v.square().sum(dtype=torch.float64)))
    return torch.cat((counts, masses, totals))


def matrix_overlap(lhs, rhs):
    lhs, rhs = lhs.flatten().double(), rhs.flatten().double()
    dot, left, right = torch.stack((lhs.dot(rhs), lhs.norm(), rhs.norm())).tolist()
    bc.require(np.isfinite([dot, left, right]).all(), 'Non-finite matrix overlap')
    return dict(inner_product=dot, lhs_norm=left, rhs_norm=right,
                cosine=dot / (left * right) if left and right else None)


@torch.no_grad()
def accumulate(calls, call_grads, comparisons, length):
    calls = [(h.float(), g.float()) for h, g in calls]
    for (h, g), total in zip(calls, call_grads, strict=True):
        total.addmm_(g.T, h)
    shifted = [shift_documents(u, v, length) for u, v in calls[:-1]]
    for (i, j), totals in zip(combinations(range(len(calls)), 2), comparisons, strict=True):
        u, v = calls[i]
        h, g = calls[j]
        totals[0].add_(position_stats(u, v, h, g))
        totals[1].add_(position_stats(*shifted[i], h, g))


def source_gradients(model, rows, specs):
    micros = rt.ROWS // rt.MICRO
    records = {m.name: [] for m in specs}
    gradients = {m.name: m.layer.weight.new_zeros((len(m.loops), *m.layer.weight.shape)) for m in specs}
    comparisons = {m.name: m.layer.weight.new_zeros((len(m.loops) * (len(m.loops) - 1) // 2, 2, len(FIELDS)),
                                                    dtype=torch.float64) for m in specs}
    losses = []
    with rt.source_training(model), ExitStack() as hooks:
        for m in specs:
            hooks.enter_context(m.layer.register_forward_hook(lw.capture_call(records[m.name])))
        for ids in rows.split(rt.MICRO):
            bc.require(ids.shape == (rt.MICRO, bc.SEQ), 'Unexpected source microbatch shape')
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
                    for h, g in calls), f'{m.name}: unexpected call count or shape')
                accumulate(calls, gradients[m.name], comparisons[m.name], bc.SEQ)
                calls.clear()
        bc.require(len(losses) == micros, 'Unexpected source microbatch count')
        norm = float(torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm())
        loss = float(torch.stack(losses).mean())
        bc.require(np.isfinite([norm, loss]).all() and norm < 1., 'Non-finite source gradient or loss, or gradient would be clipped')
        native = {m.name: m.layer.weight.grad.detach() for m in specs}
    return native, gradients, comparisons, dict(full_grad_norm=norm, loss=loss, microbatches=micros)


def summarize_matrix(m, native, gradients, comparisons, momentum, updater, hyper, lr):
    parent = m.layer.weight.detach()
    error = float((gradients.sum(dim=0) - native).norm() / native.norm())
    bc.require(np.isfinite(error) and error < .06, f'{m.name}: FP32 reconstruction error {error}')
    bc.require(bool(torch.isfinite(comparisons).all()), f'{m.name}: non-finite position statistics')

    def updated(gradient):
        weight, = lw.muon_weights((gradient,), (parent,), (momentum,), updater, hyper, lr)
        return weight

    full = updated(native)
    update_norm = float((full - parent).norm())
    deltas = [full - updated(native - grad) for grad in gradients]
    calls = []
    for t, grad, delta in zip(m.loops, gradients, deltas, strict=True):
        grad_norm, delta_norm = torch.stack((grad.norm(), delta.norm())).tolist()
        ratio = delta_norm / update_norm if update_norm else None
        bc.require(np.isfinite([update_norm, grad_norm, delta_norm]).all()
                   and (ratio is None or np.isfinite(ratio)), f'{m.name}: non-finite Muon statistics')
        calls.append(dict(loop=t, grad_norm=grad_norm, leave_one_out_delta_norm=delta_norm,
                          delta_relative_to_full_update=ratio))

    pairs = []
    for (i, j), (same, wrong) in zip(combinations(range(len(m.loops)), 2), comparisons.tolist(), strict=True):
        earlier, later = m.loops[i], m.loops[j]
        pairs.append(dict(earlier=earlier, later=later, same_position=dict(zip(FIELDS, same, strict=True)),
                          wrong_position=dict(zip(FIELDS, wrong, strict=True)),
                          aggregated_gradient_overlap=matrix_overlap(gradients[i], gradients[j]),
                          earlier_kept_on_later=matrix_overlap(deltas[i], gradients[j]),
                          later_kept_on_earlier=matrix_overlap(deltas[j], gradients[i])))
    return dict(reconstruction_relative_error=error, native_grad_norm=float(native.norm()),
                full_update_norm=update_norm, calls=calls, pairs=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--pairs', type=int, choices=range(1, PAIRS + 1), default=PAIRS)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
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
    specs = lw.matrix_specs(model)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    indices = {}
    for m in specs:
        index, = (i for i, p in enumerate(muon.params) if p is m.layer.weight)
        indices[m.name] = index
    specs.sort(key=lambda m: indices[m.name])
    updater, hyper = type(muon), dict(lr_mult=muon.lr_mult, momentum=muon.momentum, wd=muon.wd)
    del adam, muon
    device = specs[0].layer.weight.device
    saved = runner.load_checkpoint(args.parent)
    sampler = saved['sampler']
    bc.require(sampler['cursor'] == rt.CURSOR, 'Unexpected parent sampler cursor')
    data_path, bucket_path = (args.data / key for key in ('train.bin', 'tok_bucket.npy'))
    data = rt.load_train_rows(data_path, sampler['permutation'])
    skipped = rt.PAIRS * 2 * rt.ROWS
    start = rt.CURSOR + skipped
    stop = start + PAIRS * rt.ROWS
    window = sampler['permutation'][rt.CURSOR:stop].cpu().numpy()
    bc.require(window.size == np.unique(window).size == stop - rt.CURSOR
               and ((0 <= window) & (window < len(data))).all(), 'Invalid or overlapping sampler rows')
    rows = window[skipped:].copy().reshape(PAIRS, rt.ROWS)
    buffers = saved['arms']['base']['muon']
    momentum = {m.name: buffers[indices[m.name]].to(device) for m in specs}
    bc.require(all(momentum[m.name].shape == m.layer.weight.shape for m in specs), 'Invalid saved Muon shapes')
    expected_sha = saved['config']['data_sha256']
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == expected_sha['tok_bucket.npy'], 'Frequency buckets differ from parent')
    train_sha = expected_sha['train.bin']
    del buffers, sampler, saved, window
    lr = runner.learning_rate(cfg, bc.PARENT_STEP + 1)
    receipts = []
    for i, source_rows in enumerate(rows[:args.pairs]):
        batch_started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        batch = data[source_rows]
        ids = torch.from_numpy(batch.astype(np.int64)).to(device)
        with torch.random.fork_rng(devices=[device.index]):
            native, gradients, comparisons, stats = source_gradients(model, ids, specs)
        matrices = {m.name: summarize_matrix(m, native[m.name], gradients[m.name], comparisons[m.name],
                                             momentum[m.name], updater, hyper, lr) for m in specs}
        del native, gradients, comparisons, ids
        receipts.append(dict(batch=i, sampler_offset=start + i * rt.ROWS, source=lw.sample_receipt(source_rows, batch),
                             matrices=matrices, seconds=perf_counter() - batch_started,
                             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), **stats))
    save_json(args.output, dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha,
              data=str(args.data.resolve()), data_sha256={'train.bin': train_sha, 'tok_bucket.npy': bucket_sha},
              train_sha256_source='parent config; corpus bytes verified externally', parent_step=bc.PARENT_STEP,
              update_step=bc.PARENT_STEP + 1, learning_rate=lr, muon=hyper, sampler_cursor=rt.CURSOR,
              source_start=start, rows_per_batch=rt.ROWS, rows_per_microbatch=rt.MICRO, sequence_length=bc.SEQ,
              quadrant_order='key dot sign, then output adjoint dot sign',
              wrong_position='Roll the earlier key and adjoint together by one packed row within each microbatch.',
              muon_direction='Full updated weight minus weight with call i omitted, dotted with raw call j gradient. Negative predicts lower local loss for j to first order.',
              matrices={m.name: dict(stage=m.stage, group=m.group, loops=m.loops, muon_index=indices[m.name],
                                    shape=list(m.layer.weight.shape)) for m in specs},
              batches=receipts, seconds=perf_counter() - started))


if __name__ == '__main__':
    main()
