"""Measure calibrated-label write drift and cross-document credit for E193."""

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
import need_check
import need_write
import panels
import role_transfer as rt
import route
import train_qwen3_vs_loop as moe


POSITION_CHUNK = 128
DRAW_CHUNK = 32
PROBES = ('g', 'V', 'null1', 'null2', 'crossfit')


def rms_vjp(z, weight, cotangent, eps):
    """Apply the Jacobian transpose of weighted RMSNorm on the last axis."""
    r2 = (z.square().mean(dim=-1, keepdim=True) + eps).reciprocal()
    a = weight * cotangent
    return r2.sqrt() * (a - z * r2 * (z * a).mean(dim=-1, keepdim=True))


def signed_credit(g, s):
    width = g.shape[-1]
    cosine_denom = (g.norm(dim=-1) * s.norm(dim=-1)).clamp_min(1e-20)
    return (math.sqrt(width) * (g * s).sum(dim=-1) / cosine_denom).tanh()


def null_factor(positions):
    return .25 * (1. - 1. / positions)


@torch.no_grad()
def label_probes(logits, z, s, gold, head, norm_weight, eps, draws, generator):
    """Form local gradients and two independent estimates of E[q g]."""
    batch, length, width = z.shape
    valid_positions = batch * (length - 1)
    # Keep logits in their original dtype until each vocabulary chunk is used.
    logits = logits.reshape(batch * length, -1)
    indices = torch.arange(batch * length, device=z.device).reshape(batch, length)[:, :-1].reshape(-1)
    z, s = (x[:, :-1].reshape(valid_positions, width).float() for x in (z, s))
    gold = gold.reshape(-1)
    actual, null1, null2 = (torch.empty_like(z) for _ in range(3))
    losses = []
    half = draws // 2
    for start in range(0, valid_positions, POSITION_CHUNK):
        block = slice(start, start + POSITION_CHUNK)
        scores = logits.index_select(0, indices[block]).float()
        p = scores.softmax(dim=-1)
        expected_head = p @ head
        losses.append(F.cross_entropy(scores, gold[block], reduction='none'))
        actual[block] = rms_vjp(z[block], norm_weight, expected_head - head[gold[block]], eps)
        labels = torch.multinomial(p, draws, replacement=True, generator=generator)
        for side, result in enumerate((null1, null2)):
            total = torch.zeros_like(z[block])
            for offset in range(0, half, DRAW_CHUNK):
                sample = labels[:, side * half + offset:side * half + min(half, offset + DRAW_CHUNK)]
                g = rms_vjp(z[block, None, :], norm_weight, expected_head[:, None, :] - head[sample], eps)
                q = signed_credit(g, s[block, None, :])
                total.add_((q[..., None] * g).sum(dim=1))
            result[block] = total * (null_factor(valid_positions) / half)
    shape = (batch, length - 1, width)
    return actual.reshape(shape), null1.reshape(shape), null2.reshape(shape), torch.cat(losses).double().mean()


@torch.no_grad()
def crossfit(q, selected, weights, experts, *, shift=False):
    """Fit weighted expert means on the opposite half of each receiving half."""
    half = len(q) // 2
    prediction = torch.empty_like(q)
    for receive, send in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
        target = q[send]
        if shift:
            target = target.roll(2, dims=0)
        ids = selected[send].reshape(-1)
        p = weights[send]
        mass = q.new_zeros(experts).index_add_(0, ids, p.reshape(-1))
        sums = q.new_zeros(experts).index_add_(0, ids, (p * target[..., None]).reshape(-1))
        present = mass > 0
        means = torch.where(present, sums / torch.where(present, mass, 1.), target.mean())
        held = (weights[receive] * means[selected[receive]]).sum(dim=-1)
        prediction[receive] = held - held.mean()
    return prediction


def prediction_stats(q, predictions, masks):
    truth = q.double()
    halves = truth.reshape(2, -1)
    centered = (halves - halves.mean(dim=1, keepdim=True)).reshape_as(truth)
    groups = {name: torch.as_tensor(masks[name], device=q.device) for name in panels.NAMES}
    result = {}
    for name, values in predictions.items():
        values = values.double()
        norm = float(centered.norm() * values.norm())
        result[name] = dict(held_correlation=float((centered * values).sum()) / norm if norm else None,
                            q_sd=float(centered.square().mean().sqrt()),
                            prediction_sd=float(values.square().mean().sqrt()),
                            residual_mse=float((centered - values).square().mean()),
                            constant_mse=float(centered.square().mean()),
                            groups={group: dict(count=int(mask.sum()),
                                               q_mean=float(truth[mask].mean()) if mask.any() else None,
                                               centered_q_mean=float(centered[mask].mean()) if mask.any() else None,
                                               prediction_mean=float(values[mask].mean()) if mask.any() else None)
                                    for group, mask in groups.items()})
    return result


def dot(left, right):
    """FP64 moments without a full double-precision copy of an expert bank."""
    pieces = zip(left.reshape(-1).split(1 << 20), right.reshape(-1).split(1 << 20), strict=True)
    return float(torch.stack([(a.double() * b.double()).sum() for a, b in pieces]).sum())


def projection_stats(vectors):
    vectors = dict(vectors, null_mean=.5 * (vectors['null1'].float() + vectors['null2'].float()))
    norms = {name: math.sqrt(dot(v, v)) for name, v in vectors.items()}
    result = dict(norms=norms)
    for name in ('null1', 'null2', 'null_mean', 'crossfit'):
        inner = dot(vectors[name], vectors['V'])
        denom = norms[name] * norms['V']
        result[name] = dict(dot_with_V=inner, projection_on_V=inner / norms['V'] ** 2 if norms['V'] else None,
                            cosine_with_V=inner / denom if denom else None,
                            norm_ratio_to_V=norms[name] / norms['V'] if norms['V'] else None)
    denom = norms['null1'] * norms['null2']
    result['null_split_half_cosine'] = dot(vectors['null1'], vectors['null2']) / denom if denom else None
    return result


def isolate_last_w2(step, weights, captures):
    if step != 9:
        return weights
    w1, w3, w2 = weights
    bc.require('w2' not in captures and w2.numel() > 0, 'Expected one nonempty L9 compact W2')
    # Differentiate the matrix consumed by this invocation, keeping its values and layout.
    leaf = w2.detach().requires_grad_(True)
    captures['w2'] = leaf
    return w1, w3, leaf


def probe_batch(model, ids, masks, draws, generator, rng, restore_rng):
    ffn = model.ffn
    captures = {}
    bank_call = bank_ops.ExpertBank.for_loop

    def watch_bank(bank, step, counts):
        offsets, weights = bank_call(bank, step, counts)
        return offsets, isolate_last_w2(step, weights, captures)

    def spy(_out, logits, expert_input, gate_input, reference, batch, length, mode):
        bc.require('router' not in captures and mode == 'need_prev' and (batch, length) == tuple(ids.shape),
                   'Unexpected L9 credit spy call')
        captures['router'] = tuple(t.detach() for t in (logits, expert_input, gate_input, reference))

    def record_pre_norm(_module, args):
        bc.require('z' not in captures, 'Expected one final normalization input')
        captures['z'] = args[0]

    with rt.source_training(model):
        restore_rng(rng)
        initial_bias = ffn.expert_bias.detach().clone()
        ffn.need_write_policy = 'need_prev'
        try:
            with (patch.object(moe, 'hook_need_write', new=spy),
                  patch.object(bank_ops.ExpertBank, 'for_loop', watch_bank),
                  model.nf.register_forward_pre_hook(record_pre_norm),
                  torch.autocast('cuda', dtype=torch.bfloat16)):
                logits, _ = model(ids)
        finally:
            del ffn.need_write_policy

        bc.require(set(captures) == {'router', 'w2', 'z'}, 'Missing L9 or final residual capture')
        z = captures['z']
        batch, length, width = z.shape
        gate_logits, expert_input, gate_input, s = captures.pop('router')
        bc.require(gate_logits.shape == (batch * length, ffn.E)
                   and expert_input.shape == gate_input.shape == s.shape == (batch * length, width)
                   and logits.dtype == torch.bfloat16 and logits.shape[:2] == ids.shape,
                   'Unexpected V7 capture geometry or logits dtype')
        s = s.reshape_as(z)
        with torch.no_grad():
            scores = gate_logits.float().sigmoid()
            selected = (scores + initial_bias).topk(3, dim=-1).indices
            p = scores.gather(-1, selected)
            p = p / (p.sum(dim=-1, keepdim=True) + 1e-9)
            selected, p = (x.reshape(batch, length, 3)[:, :-1] for x in (selected, p))
            head = model.head.weight.detach().bfloat16().float()
            g, n1, n2, ce = label_probes(logits.detach(), z.detach(), s, ids[:, 1:], head,
                                         model.nf.w.detach().float(), model.nf.eps, draws, generator)
            del logits, head
            valid_s = s[:, :-1].float()
            q = signed_credit(g, valid_s)
            full_g = F.pad(g, (0, 0, 0, 1))
            scale = need_write.need_multiplier(full_g, s, batch, length, 'need_prev').reshape(batch, length)[:, :-1]
            v = (scale - 1.)[..., None] * g
            prediction = crossfit(q, selected, p, ffn.E)
            shifted = crossfit(q, selected, p, ffn.E, shift=True)
            cross = .25 * prediction[..., None] * g
            local = dict(zip(PROBES, (g, v, n1, n2, cross), strict=True))
            bc.require(bool(torch.isfinite(ce)) and all(bool(torch.isfinite(x).all()) for x in (*local.values(), q, shifted)),
                       'Non-finite loss or cotangent')
            forecast = prediction_stats(q, {'opposite_half': prediction, 'sender_roll_two': shifted}, masks)
            unit_s = valid_s / valid_s.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            direction = {name: float((x.double() * unit_s.double()).sum(dim=-1).mean()) for name, x in local.items()}
            direction['null_mean'] = .5 * (direction['null1'] + direction['null2'])

        targets = (ffn.gates[9].weight, captures['w2'])
        results = {'gate9': {}, 'sparse_w2_L9': {}}
        denominator = batch * (length - 1) * (rt.ROWS // rt.MICRO)
        for i, (name, cotangent) in enumerate(local.items()):
            grads = torch.autograd.grad(z, targets, grad_outputs=F.pad(cotangent / denominator, (0, 0, 0, 1)).to(z.dtype),
                                        retain_graph=i + 1 < len(local))
            for by_probe, grad in zip(results.values(), grads, strict=True):
                bc.require(bool(torch.isfinite(grad).all()), f'Non-finite isolated gradient for {name}')
                by_probe[name] = grad.detach()
        return dict(ce=float(ce), valid_positions=batch * (length - 1), null_draws_per_half=draws // 2,
                    vjp_divisor=denominator, compact_l9_experts=targets[1].shape[0],
                    unit_shared_directional_mean=direction, crossfit=forecast,
                    gradients={name: projection_stats(values) for name, values in results.items()})


def even_draws(value):
    n = int(value)
    if not 2 <= n <= 256 or n % 2:
        raise argparse.ArgumentTypeError('Draws must be even and between 2 and 256')
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--microbatches', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--draws', type=even_draws, default=128)
    parser.add_argument('--seed', type=int, default=194)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    import runner

    saved = runner.load_checkpoint(args.parent)
    cfg, sampler = saved['config']['model'], saved['sampler']
    data_sha = saved['config']['data_sha256']
    bc.require((cfg['global_batch'], cfg['micro_batch'], cfg['seq'], saved['config']['accum'], saved['config']['autocast'])
               == (rt.ROWS, rt.MICRO, bc.SEQ, 16, 'bfloat16'), 'Unexpected microbatch geometry')
    order = sampler['permutation']
    bc.require(sampler['cursor'] == rt.CURSOR and order.dtype == torch.int64, 'Unexpected saved sampler')
    train_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    train = rt.load_train_rows(train_path, order)
    size = args.microbatches * rt.MICRO
    rows = order[rt.CURSOR:rt.CURSOR + size].numpy()
    bc.require(len(rows) == np.unique(rows).size == size and ((0 <= rows) & (rows < len(train))).all(),
               'Invalid consecutive source rows')
    batch = train[rows]
    bc.require((batch < cfg['vocab']).all(), 'Invalid source token IDs')
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket file differs from parent')
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
    inputs = dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha, parent_step=bc.PARENT_STEP,
                  sampler_cursor=rt.CURSOR, order_sha256_int64_le=need_check.array_sha(order.numpy(), '<i8'),
                  data=str(args.data.resolve()), train_sha256_from_checkpoint=data_sha['train.bin'],
                  train_size_bytes=train_path.stat().st_size, train_complete_rows=len(train), bucket_sha256=bucket_sha)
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
    generator = torch.Generator(device=device).manual_seed(args.seed)
    results = []
    with torch.random.fork_rng(devices=[device.index]):
        for i, tokens in enumerate(batch.reshape(-1, rt.MICRO, bc.SEQ)):
            gc.collect()
            batch_started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            free, _ = torch.cuda.mem_get_info(device)
            peak = torch.cuda.max_memory_allocated(device)
            print(f'X194 batch {i} begin free={free / 2**30:.2f} GiB peak={peak / 2**30:.2f} GiB', flush=True)
            ids = torch.from_numpy(tokens.astype(np.int64)).to(device)
            result = probe_batch(model, ids, panels.masks(tokens, buckets), args.draws, generator, rng, runner.restore_rng)
            torch.cuda.synchronize(device)
            free, _ = torch.cuda.mem_get_info(device)
            peak = torch.cuda.max_memory_allocated(device)
            print(f'X194 batch {i} end free={free / 2**30:.2f} GiB peak={peak / 2**30:.2f} GiB', flush=True)
            results.append(dict(index=i, row_indices_sha256_int64_le=row_hashes[i], input_sha256_uint16_le=token_hashes[i],
                                peak_cuda_allocated_bytes=peak, seconds=perf_counter() - batch_started, **result))
    bc.save_json(args.output, dict(inputs=inputs, seed=args.seed, draws=args.draws, microbatches=results,
                                   null_estimand='0.25 * (1 - 1/N) * E[q*g] with independent draws from fixed logits',
                                   reference='Detached post-gate L8 shared write', seconds=perf_counter() - started,
                                   torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device)))


if __name__ == '__main__':
    main()
