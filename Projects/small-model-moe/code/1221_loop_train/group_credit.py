"""Measure X195 cross-batch residual credit transfer on the fixed V7 parent."""

import argparse
import gc
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import bias_causality as bc
import credit_null as credit
import need_check
import panels
import role_transfer as rt
import route
import train_qwen3_vs_loop as moe


GROUP_START, GROUP_STOP = 17, 33
DRAWS = 64
SHRINKAGE = 256.
GAP_CHUNK_ROWS = 256
RESPONSES = ('raw', 'null', 'centered', 'linear')


@dataclass
class Features:
    numeric: np.ndarray
    buckets: np.ndarray
    selected: np.ndarray
    weights: np.ndarray


def eot_gap_failures(train, groups):
    """Count inter-group adjacencies with no EOT strictly outside both rows."""
    rows = groups.reshape(-1)
    owners = np.repeat(np.arange(len(groups)), groups.shape[1])
    order = np.argsort(rows)
    rows, owners = rows[order], owners[order]
    failures = 0
    for i in np.flatnonzero(owners[:-1] != owners[1:]):
        start, stop = int(rows[i]) + 1, int(rows[i + 1])
        found = any((train[offset:min(offset + GAP_CHUNK_ROWS, stop)] == panels.EOT).any()
                    for offset in range(start, stop, GAP_CHUNK_ROWS))
        failures += not found
    return failures


def document_separation(train, groups):
    global_failures = eot_gap_failures(train, groups)
    # A globally separated ordering also separates every two-group subsequence.
    pair_failures = ([eot_gap_failures(train, groups[i:i + 2]) for i in range(0, len(groups), 2)]
                     if global_failures else [0] * (len(groups) // 2))
    return dict(global_gap_failures=global_failures, pair_gap_failures=pair_failures)


@torch.no_grad()
def local_responses(logits, z, s, gold, head, norm_weight, eps, generator):
    batch, length, width = z.shape
    positions = batch * (length - 1)
    valid = torch.arange(batch * length, device=z.device).reshape(batch, length)[:, :-1].reshape(-1)
    logits = logits.reshape(batch * length, -1)
    z, s = (x[:, :-1].reshape(positions, width).float() for x in (z, s))
    gold = gold.reshape(-1)
    response_blocks, feature_blocks, ce_blocks = [], [], []
    for start in range(0, positions, credit.POSITION_CHUNK):
        block = slice(start, start + credit.POSITION_CHUNK)
        logp = logits.index_select(0, valid[block]).float().log_softmax(dim=-1)
        p = logp.exp()
        expected_head = p @ head
        ce_blocks.append(-logp.gather(-1, gold[block, None]).double().sum())
        g = credit.rms_vjp(z[block], norm_weight, expected_head - head[gold[block]], eps)
        raw = credit.signed_credit(g, s[block])
        labels = torch.multinomial(p, DRAWS, replacement=True, generator=generator)
        null_sum = torch.zeros_like(raw)
        for draws in labels.split(credit.DRAW_CHUNK, dim=1):
            pseudo = credit.rms_vjp(z[block, None, :], norm_weight,
                                    expected_head[:, None, :] - head[draws], eps)
            null_sum += credit.signed_credit(pseudo, s[block, None, :]).sum(dim=1)
        null = null_sum / DRAWS
        norm = s[block].norm(dim=-1)
        linear = (g * s[block]).sum(dim=-1) / torch.where(norm == 0, 1., norm)
        response_blocks.append(torch.stack((raw, null, raw - null, linear), dim=-1))
        feature_blocks.append(torch.stack((p.amax(dim=-1), -(p * logp).sum(dim=-1), norm), dim=-1))
    return torch.cat(response_blocks), torch.cat(feature_blocks), torch.stack(ce_blocks).sum()


def microbatch(model, ids, rng, restore_rng, generator):
    ffn = model.ffn
    captures = {}

    def spy(_out, logits, _expert_input, _gate_input, reference, batch, length, mode):
        bc.require('router' not in captures and mode == 'need_prev' and (batch, length) == tuple(ids.shape),
                   'Unexpected L9 credit spy call')
        captures['router'] = logits.detach(), reference.detach()

    def record_pre_norm(_module, args):
        bc.require('z' not in captures, 'Expected one final normalization input')
        captures['z'] = args[0].detach()

    with rt.source_training(model):
        restore_rng(rng)
        initial_bias = ffn.expert_bias.detach().clone()
        ffn.need_write_policy = 'need_prev'
        try:
            with (patch.object(moe, 'hook_need_write', new=spy),
                  model.nf.register_forward_pre_hook(record_pre_norm),
                  torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16)):
                logits, _ = model(ids)
                logits = logits.detach()
        finally:
            del ffn.need_write_policy

    batch, length = ids.shape
    z = captures['z']
    gate_logits, s = captures['router']
    bc.require(z.shape == (batch, length, ffn.d) and s.shape == (batch * length, ffn.d)
               and gate_logits.shape == (batch * length, ffn.E)
               and logits.shape == (batch, length, model.head.out_features) and logits.dtype == torch.bfloat16,
               'Unexpected V7 capture geometry or logits dtype')
    with torch.no_grad():
        scores = gate_logits.float().sigmoid()
        selected = (scores + initial_bias).topk(3, dim=-1).indices
        weights = scores.gather(-1, selected)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
        selected, weights = (x.reshape(batch, length, 3)[:, :-1].reshape(-1, 3)
                             for x in (selected, weights))
        head = model.head.weight.detach().bfloat16().float()
        y, numeric, ce = local_responses(logits, z, s.reshape_as(z), ids[:, 1:], head,
                                         model.nf.w.detach().float(), model.nf.eps, generator)
    return y.cpu().numpy(), numeric.cpu().numpy(), selected.cpu().numpy(), weights.cpu().numpy(), float(ce)


def collect_group(model, tokens, bucket_codes, bucket_dummies, rng, restore_rng, generator):
    device = model.ffn.w2.device
    parts = []
    for start in range(0, len(tokens), rt.MICRO):
        ids = torch.from_numpy(tokens[start:start + rt.MICRO].astype(np.int64)).to(device)
        parts.append(microbatch(model, ids, rng, restore_rng, generator))
    responses, diagnostics, selected, weights, ce = zip(*parts)
    y, diagnostics, selected, weights = (np.concatenate(blocks) for blocks in
                                         (responses, diagnostics, selected, weights))
    length = tokens.shape[1]
    pos = np.tile(np.arange(length - 1, dtype=np.float64) / (length - 1), len(tokens))
    one_hot = bucket_dummies[bucket_codes[tokens[:, :-1].reshape(-1)]]
    numeric = np.column_stack((pos, diagnostics))
    ce_sum = float(sum(ce))
    bc.require(np.isfinite(ce_sum) and all(np.isfinite(x).all() for x in (y, numeric, weights)),
               'Non-finite X195 group measurements')
    return y, Features(numeric, one_hot, selected, weights), ce_sum


def transfer(errors, donor, recipient, experts):
    ids, weights = donor.selected.ravel(), donor.weights.astype(np.float64).ravel()
    mass = np.bincount(ids, weights=weights, minlength=experts)
    sums = np.zeros((experts, errors.shape[1]), dtype=np.float64)
    np.add.at(sums, donor.selected, weights.reshape(donor.selected.shape)[..., None] * errors[:, None, :])
    expert_means = sums / (SHRINKAGE + mass[:, None])
    return (recipient.weights[..., None] * expert_means[recipient.selected]).sum(axis=1)


def roll_rows(errors, rows):
    return np.roll(errors.reshape(rows, -1, errors.shape[-1]), rows // 2, axis=0).reshape(errors.shape)


def fit_predictions(donor_y, donor, recipient, experts, rows):
    """Fit all five predictors with donor responses and recipient features."""
    y = donor_y.astype(np.float64)
    donor_numeric = donor.numeric.astype(np.float64)
    varying = np.ptp(donor_numeric, axis=0) != 0
    # A constant donor feature contributes a zero column after standardization.
    active = donor_numeric[:, varying]
    mean, sd = active.mean(axis=0), active.std(axis=0)

    def design(features):
        numeric = (features.numeric[:, varying] - mean) / sd
        return np.column_stack((np.ones(len(numeric)), numeric, features.buckets))

    x_donor, x_recipient = design(donor), design(recipient)
    coef = np.linalg.lstsq(x_donor, y, rcond=None)[0]
    constant = y.mean(axis=0)
    cheap = x_recipient @ coef
    residual = y - x_donor @ coef
    return dict(constant=np.broadcast_to(constant, cheap.shape),
                expert_only=constant + transfer(y - constant, donor, recipient, experts),
                cheap=cheap,
                combined=cheap + transfer(residual, donor, recipient, experts),
                shifted=cheap + transfer(roll_rows(residual, rows), donor, recipient, experts))


def response_values(values):
    return dict(zip(RESPONSES, values.tolist(), strict=True))


def summarize(y, predictions, masks):
    truth = y.astype(np.float64)
    mse = {key: np.mean((pred - truth) ** 2, axis=0) for key, pred in predictions.items()}
    gains = {name: float((cheap - combined) / cheap) if cheap else None
             for name, cheap, combined in zip(RESPONSES, mse['cheap'], mse['combined'], strict=True)}
    groups = {}
    for name in panels.NAMES:
        mask = masks[name].reshape(-1)
        count = int(mask.sum())
        empty = dict.fromkeys(RESPONSES)
        groups[name] = dict(count=count, teacher_mean=response_values(truth[mask].mean(axis=0)) if count else empty,
                            predicted_mean={key: response_values(pred[mask].mean(axis=0)) if count else empty
                                            for key, pred in predictions.items()})
    return dict(count=len(y), groups=groups, mse={key: response_values(value) for key, value in mse.items()},
                cheap_vs_combined_relative_gain=gains,
                prediction_sd={key: response_values(pred.std(axis=0)) for key, pred in predictions.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=195)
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
               == (rt.ROWS, rt.MICRO, bc.SEQ, 16, 'bfloat16'), 'Unexpected microbatch geometry')
    order = sampler['permutation']
    bc.require(sampler['cursor'] == rt.CURSOR and order.dtype == torch.int64, 'Unexpected saved sampler')
    train_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    train = rt.load_train_rows(train_path, order)
    start, stop = (rt.CURSOR + group * rt.ROWS for group in (GROUP_START, GROUP_STOP))
    rows = order[start:stop].numpy()
    bc.require(len(rows) == np.unique(rows).size == stop - start and ((0 <= rows) & (rows < len(train))).all(),
               'Expected disjoint consecutive sampler groups with valid physical row indices')
    groups = rows.reshape(-1, rt.ROWS)
    separation = document_separation(train, groups)
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket file differs from parent')
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
    bucket_values, bucket_codes = np.unique(buckets, return_inverse=True)
    bucket_dummies = np.eye(len(bucket_values), dtype=np.float64)
    inputs = dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha, parent_step=bc.PARENT_STEP,
                  train=str(train_path.resolve()), train_sha256_from_checkpoint=data_sha['train.bin'],
                  train_size_bytes=train_path.stat().st_size, train_complete_rows=len(train),
                  buckets=str(bucket_path.resolve()), bucket_sha256=bucket_sha, sampler_cursor=rt.CURSOR,
                  sampler_slice=[start, stop], order_sha256_int64_le=need_check.array_sha(order.numpy(), '<i8'),
                  row_indices_sha256_int64_le=need_check.array_sha(rows, '<i8'))
    rng = saved['arms']['base']['rng']
    del rows, order, sampler, saved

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
    pairs = []
    with torch.random.fork_rng(devices=[device.index]):
        for i, group_rows in enumerate(groups):
            gc.collect()
            group_started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            tokens = train[group_rows]
            bc.require((tokens < cfg['vocab']).all(), 'Invalid source token IDs')
            y, features, ce_sum = collect_group(model, tokens, bucket_codes, bucket_dummies,
                                                rng, runner.restore_rng, generator)
            torch.cuda.synchronize(device)
            free = torch.cuda.mem_get_info(device)[0]
            peak = torch.cuda.max_memory_allocated(device)
            elapsed = perf_counter() - group_started
            print(f'group {i + 1}/{len(groups)} {elapsed:.2f}s free={free} peak={peak}', flush=True)
            info = dict(group=i, rows=len(tokens), predictions=len(y), ce_sum=ce_sum, ce_mean=ce_sum / len(y),
                        row_indices_sha256_int64_le=need_check.array_sha(group_rows, '<i8'),
                        input_microbatch_sha256_uint16_le=rt.batch_hashes(tokens), seconds=elapsed,
                        free_cuda_bytes=free, peak_cuda_allocated_bytes=peak)
            if i % 2 == 0:
                donor_y, donor_features, donor_info = y, features, info
            else:
                fit_started = perf_counter()
                predictions = fit_predictions(donor_y, donor_features, features, model.ffn.E, rt.ROWS)
                stats = summarize(y, predictions, panels.masks(tokens, buckets))
                pair = i // 2
                pairs.append(dict(pair=pair, donor=donor_info, recipient=info,
                                  eot_gap_failures=separation['pair_gap_failures'][pair],
                                  fit_and_summary_seconds=perf_counter() - fit_started, **stats))
                del donor_y, donor_features, donor_info, predictions
            del y, features, tokens
    bc.save_json(args.output, dict(inputs=inputs, seed=args.seed, draws=DRAWS, shrinkage=SHRINKAGE,
                                   baseline='defer_compact', autocast='bfloat16', eot=panels.EOT,
                                   document_separation=separation, pairs=pairs, seconds=perf_counter() - started,
                                   torch=str(torch.__version__), cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(device)))


if __name__ == '__main__':
    main()
