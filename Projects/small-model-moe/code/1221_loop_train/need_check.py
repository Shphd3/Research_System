"""Check E193 gradient isolation on the first V7 Base microbatch."""

import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import bias_causality as bc
from evaluate_history import save_json
import need_write
import panels
import role_transfer as rt
import route


BASELINE = 'defer_compact'
SPARSE = ('ffn.w1', 'ffn.w2', 'ffn.w3')
GATE = 'ffn.gates.9.weight'
GROUPS = ('sparse', 'gate9', 'other')
SCALE_ATOL = 2e-7


def parameter_group(name):
    if name in SPARSE:
        return 'sparse'
    if name == GATE:
        return 'gate9'
    return 'other'


def intended_groups(mode):
    if mode == BASELINE:
        return ()
    if mode == 'need_gate':
        return ('gate9',)
    if mode == 'need_expert':
        return ('sparse',)
    return ('sparse', 'gate9')


@torch.no_grad()
def gradient_summary(current, baseline, mode):
    bc.require(current.keys() == baseline.keys(), 'Gradient parameter names differ from baseline')
    totals = {group: [0., 0., 0.] for group in GROUPS}
    counts = dict.fromkeys(GROUPS, 0)
    intended = intended_groups(mode)
    for name, grad in current.items():
        ref = baseline[name]
        bc.require((grad is None) == (ref is None), f'{mode}: gradient presence changed for {name}')
        if grad is None:
            continue
        group = parameter_group(name)
        counts[group] += 1
        squares = grad.new_zeros(3, dtype=torch.float64)
        for before, after in zip(ref.reshape(-1).split(1 << 20), grad.reshape(-1).split(1 << 20), strict=True):
            before, after = before.double(), after.double()
            squares += torch.stack((before.square().sum(), after.square().sum(), (after - before).square().sum()))
        values = squares.tolist()
        bc.require(all(math.isfinite(value) for value in values), f'{mode}: non-finite gradient for {name}')
        if group in intended:
            bc.require(values[1] > 0., f'{mode}: zero intended gradient for {name}')
        for i, value in enumerate(values):
            totals[group][i] += value
    for name in (*SPARSE, GATE):
        bc.require(current[name] is not None, f'{mode}: missing gradient for {name}')
    result = {}
    for group, squares in totals.items():
        before, after, delta = map(math.sqrt, squares)
        if group in intended:
            bc.require(delta > 0., f'{mode}: no change in intended group {group}')
        result[group] = dict(intended=group in intended, tensors_with_grad=counts[group], baseline_norm=before,
                             gradient_norm=after, absolute_change_norm=delta,
                             relative_change_norm=delta / before if before else None)
    return result


def summarize_scale(scale, masks):
    valid = scale[:, :-1]
    bc.require(np.isfinite(scale).all() and np.all((.5 <= scale) & (scale <= 1.5)), 'Invalid scale bounds')
    bc.require(np.all(scale[:, -1] == 1.), 'Final positions must have scale exactly one')
    bc.require(abs(valid.mean(dtype=np.float64) - 1.) <= SCALE_ATOL, 'Valid positions must have mean scale one')
    result = {}
    for name in panels.NAMES:
        values = valid[masks[name]].astype(np.float64)
        result[name] = dict(count=len(values), mean=float(values.mean()) if len(values) else None,
                            sd=float(values.std()) if len(values) else None,
                            fraction_gt_one=float((values > 1.).mean()) if len(values) else None)
    return dict(min=float(scale.min()), max=float(scale.max()), final_positions=scale.shape[0], groups=result)


def verify_controls(scales):
    prev = scales['need_prev']
    wanted = dict(need_flip=2. - prev, need_shift=np.roll(prev, prev.shape[0] // 2, axis=0),
                  need_gate=prev, need_expert=prev)
    errors = {}
    for mode, expected in wanted.items():
        np.testing.assert_allclose(scales[mode], expected, atol=SCALE_ATOL, rtol=0., err_msg=mode)
        errors[mode] = float(np.max(np.abs(scales[mode] - expected)))
    return errors


def audit(model, ids, masks, rng, restore_rng):
    ffn = model.ffn
    keys = tuple(model.state_dict())
    multiplier = need_write.need_multiplier
    runs, scales = {}, {}
    for mode in (BASELINE, *need_write.NEED_MODES):
        started = perf_counter()
        captured = []

        def capture(gradient, reference, batch, length, policy):
            bc.require(policy == mode and (batch, length) == tuple(ids.shape), 'Multiplier call does not match this arm')
            scale = multiplier(gradient, reference, batch, length, policy)
            captured.append(scale.detach().reshape(batch, length))
            return scale

        with rt.source_training(model), patch.object(need_write, 'need_multiplier', side_effect=capture):
            if mode != BASELINE:
                ffn.need_write_policy = mode
            try:
                restore_rng(rng)
                torch.cuda.reset_peak_memory_stats(ids.device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(ids, targets=ids)[0]
                buffers = ffn.expert_bias.clone(), ffn.usage_ema.clone()
                value = float(loss.detach())
                bc.require(math.isfinite(value), f'{mode}: non-finite loss')
                if mode == BASELINE:
                    baseline_loss, baseline_buffers = value, buffers
                else:
                    bc.require(value == baseline_loss and all(torch.equal(a, b) for a, b in
                               zip(buffers, baseline_buffers, strict=True)), f'{mode}: forward differs from baseline')
                (loss / (rt.ROWS // rt.MICRO)).backward()
                bc.require(tuple(model.state_dict()) == keys, f'{mode}: state layout changed')
                bc.require(len(captured) == int(mode != BASELINE), f'{mode}: unexpected number of multiplier calls')
                current = {name: param.grad for name, param in model.named_parameters()}
                if mode == BASELINE:
                    baseline = current
                gradients = gradient_summary(current, baseline, mode)
                scale_stats = None
                if captured:
                    scales[mode] = captured[0].cpu().numpy()
                    scale_stats = summarize_scale(scales[mode], masks)
                torch.cuda.synchronize(ids.device)
                runs[mode] = dict(loss=value, gradients=gradients, scale=scale_stats, multiplier_calls=len(captured),
                                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(ids.device),
                                  seconds=perf_counter() - started)
                del current, loss
            finally:
                if mode != BASELINE:
                    del ffn.need_write_policy
    return dict(runs=runs, control_max_abs_error=verify_controls(scales), state_keys_unchanged=True,
                forward_loss_and_routing_buffers_exact=True)


def array_sha(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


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

    snapshot = runner.load_checkpoint(args.parent)
    config, sampler = snapshot['config'], snapshot['sampler']
    cfg, data_sha = config['model'], config['data_sha256']
    bc.require((cfg['global_batch'], cfg['micro_batch'], cfg['seq'], config['accum'], config['autocast'])
               == (rt.ROWS, rt.MICRO, bc.SEQ, 16, 'bfloat16'), 'Unexpected microbatch geometry')
    bc.require(sampler['cursor'] == rt.CURSOR, 'Unexpected parent sampler cursor')
    order = sampler['permutation']
    bc.require(order.dtype == torch.int64, 'Expected int64 sampler permutation')
    train_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    train = rt.load_train_rows(train_path, order)
    rows = order[rt.CURSOR:rt.CURSOR + rt.MICRO].numpy()
    bc.require(len(rows) == np.unique(rows).size == rt.MICRO and ((0 <= rows) & (rows < len(train))).all(),
               'Invalid first microbatch row indices')
    batch = train[rows]
    bc.require((batch < cfg['vocab']).all(), 'Invalid microbatch token IDs')
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket file differs from parent')
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
    masks = panels.masks(batch, buckets)
    inputs = dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha, parent_step=bc.PARENT_STEP,
                  train=str(train_path.resolve()), train_size_bytes=train_path.stat().st_size,
                  train_sha256_from_checkpoint=data_sha['train.bin'], train_complete_rows=len(train),
                  buckets=str(bucket_path.resolve()), bucket_sha256=bucket_sha,
                  sampler_cursor=rt.CURSOR, order_sha256_int64_le=array_sha(order.numpy(), '<i8'),
                  row_indices_sha256_int64_le=array_sha(rows, '<i8'), input_sha256_uint16_le=rt.batch_hashes(batch)[0],
                  shape=list(batch.shape))
    rng = snapshot['arms']['base']['rng']
    del rows, order, train, sampler, snapshot

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    model, _, _ = bc.load_model(args.parent)
    bc.require(model.ffn.n_shared > 0 and model.ffn.shared_gate and model.ffn.route_norm,
               'Expected a gated shared FFN and normalized Top3')
    route.attach(model, BASELINE)
    ids = torch.from_numpy(batch.astype(np.int64)).to(model.ffn.w2.device)
    with torch.random.fork_rng(devices=[ids.device.index]):
        result = audit(model, ids, masks, rng, runner.restore_rng)
    save_json(args.output, dict(inputs=inputs, baseline=BASELINE, autocast='bfloat16', backward_divisor=16,
                                runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                             gpu=torch.cuda.get_device_name(ids.device), seconds=perf_counter() - started),
                                **result))


if __name__ == '__main__':
    main()
