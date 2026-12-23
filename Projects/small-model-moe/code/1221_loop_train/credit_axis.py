"""Measure X196 shared-axis credit for frequency-group and within-group losses."""

import argparse
import gc
import math
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import bank_ops
import bias_causality as bc
import credit_null as credit
import frequency_parts as frequency
import need_check
import panels
import role_transfer as rt
import route
import train_qwen3_vs_loop as moe


GROUP = 33
ROW_SHIFT = 4
VJP_DIVISOR = 130944
COMPONENTS = ('g', 'b', 'h')
PROBES = (*COMPONENTS, 'Pg', 'Pb', 'Ph', 'Pshift_g')


@torch.no_grad()
def local_gradients(logits, z, gold, head, norm_weight, eps, group_ids):
    """Compute FP32 pre-norm cotangents and the CE sum on valid targets."""
    batch, length, width = z.shape
    positions = batch * (length - 1)
    valid = torch.arange(batch * length, device=z.device).reshape(batch, length)[:, :-1].reshape(-1)
    logits = logits.reshape(batch * length, -1)
    residual = z[:, :-1].reshape(positions, width).float()
    gold = gold.reshape(-1)
    parts = {name: torch.empty_like(residual) for name in COMPONENTS}
    ce = residual.new_zeros((), dtype=torch.float64)
    for start in range(0, positions, credit.POSITION_CHUNK):
        block = slice(start, start + credit.POSITION_CHUNK)
        scores = logits.index_select(0, valid[block]).float()
        target = gold[block]
        same_group = group_ids == group_ids[target, None]
        log_p = scores.log_softmax(dim=-1)
        p_head = log_p.exp() @ head
        c_head = scores.masked_fill(~same_group, -torch.inf).softmax(dim=-1) @ head
        target_head = head[target]
        for name, cotangent in zip(COMPONENTS, (p_head - target_head, p_head - c_head,
                                                c_head - target_head), strict=True):
            parts[name][block] = credit.rms_vjp(residual[block], norm_weight, cotangent, eps)
        ce -= log_p.gather(-1, target[:, None]).double().sum()
    return {name: value.reshape(batch, length - 1, width) for name, value in parts.items()}, float(ce)


def norm(value):
    return math.sqrt(credit.dot(value, value))


def relative(numerator, denominator):
    return numerator / denominator if denominator else None


def axis_probes(parts, reference):
    s = reference[:, :-1].float()
    length = s.norm(dim=-1, keepdim=True)
    unit = s / torch.where(length == 0, 1., length)
    shifted = unit.roll(ROW_SHIFT, dims=0)
    directions = {name: {key: (axis * value).sum(dim=-1) for key, value in parts.items()}
                  for name, axis in (('aligned', unit), ('shifted', shifted))}
    projected = {f'P{name}': unit * value[..., None] for name, value in directions['aligned'].items()}
    probes = dict(parts, **projected, Pshift_g=shifted * directions['shifted']['g'][..., None])
    return probes, directions


def direction_summary(directions, masks):
    result = {}
    for axis, values in directions.items():
        cpu = {name: value.cpu().numpy() for name, value in values.items()}
        result[axis] = {}
        for group in panels.NAMES:
            mask = masks[group]
            count = int(mask.sum())
            sums = {name: float(value[mask].sum(dtype=np.float64)) for name, value in cpu.items()}
            result[axis][group] = dict(count=count, sums=sums,
                                       means={name: relative(value, count) for name, value in sums.items()})
    return result


def total_directions(batches):
    result = {}
    for axis in ('aligned', 'shifted'):
        result[axis] = {}
        for group in panels.NAMES:
            entries = [batch['directions'][axis][group] for batch in batches]
            count = sum(entry['count'] for entry in entries)
            sums = {name: math.fsum(entry['sums'][name] for entry in entries) for name in COMPONENTS}
            result[axis][group] = dict(count=count, sums=sums,
                                       means={name: relative(value, count) for name, value in sums.items()})
    return result


def isolated_vjps(z, targets, probes):
    results = {'gate9': {}, 'sparse_w2_L9': {}}
    for i, name in enumerate(PROBES):
        cotangent = F.pad(probes[name] / VJP_DIVISOR, (0, 0, 0, 1)).to(z.dtype)
        grads = torch.autograd.grad(z, targets, grad_outputs=cotangent, retain_graph=i + 1 < len(PROBES))
        for by_probe, grad in zip(results.values(), grads, strict=True):
            bc.require(bool(torch.isfinite(grad).all()), f'Non-finite isolated VJP for {name}')
            by_probe[name] = grad.detach()
    return results


def vjp_stats(vectors):
    norms = {key: norm(value) for key, value in vectors.items()}
    residual = norm(vectors['g'].float() - (vectors['b'].float() + vectors['h'].float()))
    projected_residual = norm(vectors['Pg'].float() - (vectors['Pb'].float() + vectors['Ph'].float()))
    return dict(norms=norms, pg_over_g=relative(norms['Pg'], norms['g']),
                pshift_g_over_g=relative(norms['Pshift_g'], norms['g']),
                g_reconstruction_norm=residual, g_reconstruction_relative=relative(residual, norms['g']),
                pg_reconstruction_norm=projected_residual,
                pg_reconstruction_relative=relative(projected_residual, norms['Pg']),
                pg_cosines={key: relative(credit.dot(vectors['Pg'], vectors[key]), norms['Pg'] * norms[key])
                            for key in COMPONENTS})


def probe_batch(model, ids, masks, group_ids, rng, restore_rng):
    ffn = model.ffn
    captures = {}
    bank_call = bank_ops.ExpertBank.for_loop

    def watch_bank(bank, step, counts):
        offsets, weights = bank_call(bank, step, counts)
        return offsets, credit.isolate_last_w2(step, weights, captures)

    def spy(_out, logits, expert_input, gate_input, reference, batch, length, mode):
        bc.require('s' not in captures and mode == 'need_prev' and (batch, length) == tuple(ids.shape),
                   'Unexpected L9 credit spy call')
        bc.require(logits.shape == (batch * length, ffn.E)
                   and expert_input.shape == gate_input.shape == reference.shape == (batch * length, ffn.d),
                   'Unexpected L9 router shape')
        captures['s'] = reference.detach()

    def record_pre_norm(_module, args):
        bc.require('z' not in captures, 'Expected one final normalization input')
        captures['z'] = args[0]

    with rt.source_training(model), torch.enable_grad():
        restore_rng(rng)
        ffn.need_write_policy = 'need_prev'
        try:
            with (patch.object(moe, 'hook_need_write', new=spy),
                  patch.object(bank_ops.ExpertBank, 'for_loop', new=watch_bank),
                  model.nf.register_forward_pre_hook(record_pre_norm),
                  torch.autocast('cuda', dtype=torch.bfloat16)):
                logits, _ = model(ids)
                logits = logits.detach()
        finally:
            del ffn.need_write_policy

        z = captures['z']
        bc.require(z.shape == (*ids.shape, ffn.d) and logits.dtype == torch.bfloat16
                   and logits.shape == (*ids.shape, model.head.out_features), 'Unexpected V7 residual or logits shape')
        with torch.no_grad():
            head = model.head.weight.detach().bfloat16().float()
            parts, ce_sum = local_gradients(logits, z.detach(), ids[:, 1:], head, model.nf.w.detach().float(),
                                            model.nf.eps, group_ids)
            del logits, head
            g, b, h = (parts[name] for name in COMPONENTS)
            error = norm(g - (b + h)) / norm(g)
            bc.require(math.isfinite(ce_sum) and error < 1e-5, 'Non-finite CE or local g != b + h')
            probes, directions = axis_probes(parts, captures['s'].reshape_as(z))
            directional = direction_summary(directions, masks)
        targets = (ffn.gates[9].weight, captures['w2'])
        gradients = isolated_vjps(z, targets, probes)
        return dict(count=g.shape[0] * g.shape[1], ce_sum=ce_sum, local_reconstruction_relative=error,
                    compact_l9_experts=targets[1].shape[0], directions=directional,
                    gradients={key: vjp_stats(value) for key, value in gradients.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    import runner

    saved = runner.load_checkpoint(args.parent)
    config, sampler = saved['config'], saved['sampler']
    cfg, data_sha = config['model'], config['data_sha256']
    bc.require((cfg['global_batch'], cfg['micro_batch'], cfg['seq'], config['accum'], config['autocast'])
               == (rt.ROWS, rt.MICRO, bc.SEQ, 16, 'bfloat16') and rt.ROWS * (bc.SEQ - 1) == VJP_DIVISOR,
               'Unexpected V7 batch geometry')
    order = sampler['permutation']
    bc.require(sampler['cursor'] == rt.CURSOR and order.dtype == torch.int64, 'Unexpected saved sampler')
    train_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    train = rt.load_train_rows(train_path, order)
    start = rt.CURSOR + GROUP * rt.ROWS
    stop = start + rt.ROWS
    rows = order[start:stop].numpy()
    bc.require(len(rows) == np.unique(rows).size == rt.ROWS and ((0 <= rows) & (rows < len(train))).all(),
               'Invalid consecutive source rows')
    batch = train[rows]
    bc.require((batch < cfg['vocab']).all(), 'Invalid source token IDs')
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket file differs from parent')
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
    inputs = dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha, parent_step=bc.PARENT_STEP,
                  sampler_cursor=rt.CURSOR, sampler_slice=[start, stop], shape=list(batch.shape),
                  order_sha256_int64_le=need_check.array_sha(order.numpy(), '<i8'),
                  row_indices_sha256_int64_le=need_check.array_sha(rows, '<i8'),
                  input_sha256_uint16_le=need_check.array_sha(batch, '<u2'),
                  train=str(train_path.resolve()), train_sha256_from_checkpoint=data_sha['train.bin'],
                  train_size_bytes=train_path.stat().st_size, train_complete_rows=len(train),
                  buckets=str(bucket_path.resolve()), bucket_sha256=bucket_sha)
    row_hashes = [need_check.array_sha(part, '<i8') for part in rows.reshape(-1, rt.MICRO)]
    token_hashes = rt.batch_hashes(batch)
    rng = saved['arms']['base']['rng']
    del rows, order, train, sampler, saved

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 128
    model, _, _ = bc.load_model(args.parent)
    bc.require(model.ffn.n_shared > 0 and model.ffn.shared_gate and model.ffn.route_norm,
               'Expected a gated shared FFN and normalized Top3')
    route.attach(model, 'defer_compact')
    model.requires_grad_(False)
    model.ffn.gates[9].weight.requires_grad_(True)
    device = model.ffn.w2.device
    group_ids, _ = frequency.prepare_groups(buckets, device)
    results = []
    with torch.random.fork_rng(devices=[device.index]):
        for i, tokens in enumerate(batch.reshape(-1, rt.MICRO, bc.SEQ)):
            gc.collect()
            batch_started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            ids = torch.from_numpy(tokens.astype(np.int64)).to(device)
            result = probe_batch(model, ids, panels.masks(tokens, buckets), group_ids, rng, runner.restore_rng)
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            elapsed = perf_counter() - batch_started
            ce = result['ce_sum'] / result['count']
            results.append(dict(index=i, row_indices_sha256_int64_le=row_hashes[i],
                                input_sha256_uint16_le=token_hashes[i], ce_mean=ce,
                                peak_cuda_allocated_bytes=peak, seconds=elapsed, **result))
            print(f'microbatch {i + 1}/{len(row_hashes)} ce={ce:.5f} {elapsed:.2f}s peak={peak}', flush=True)
    ce_sum = math.fsum(batch['ce_sum'] for batch in results)
    count = sum(batch['count'] for batch in results)
    bc.save_json(args.output, dict(inputs=inputs, baseline='defer_compact', autocast='bfloat16',
                                   frequency_rule=frequency.rule_metadata(bucket_sha), row_shift=ROW_SHIFT,
                                   vjp_divisor=VJP_DIVISOR, ce_target_positions=[1, bc.SEQ], count=count,
                                   ce_sum=ce_sum, ce_mean=ce_sum / count, directions=total_directions(results),
                                   microbatches=results, seconds=perf_counter() - started,
                                   peak_cuda_allocated_bytes=max(batch['peak_cuda_allocated_bytes'] for batch in results),
                                   torch=str(torch.__version__), cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(device)))


if __name__ == '__main__':
    main()
