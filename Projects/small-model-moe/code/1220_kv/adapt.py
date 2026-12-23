"""Continue d160 V6 on an ordered corpus with native or quantized fused values."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from v6score import disable_tf32, load_net
from cond_value import READERS, WRITE_FOR
from value_quant import decode, encode, make_plan, move_plan, predict_value, restore
import train


TREATMENTS = ('native', 'direct', 'matrix', 'scalar')
SOURCE_STEP = 1024
PEAK_LR = 1.5e-4


def learning_rate(step, steps):
    return train.learning_rate(step, steps, math.ceil(0.05 * steps)) * (PEAK_LR / train.BASE_LR)


def straight_through_residual(v0, fused, item):
    residual = fused
    if item['B'] is not None:
        residual = residual - predict_value(v0, item['B'])
    if item['H'] is not None:
        residual = residual @ item['H']
    with torch.no_grad():
        packed, scale = encode(v0, fused, item)
        quantized = decode(packed, scale, item)
    return quantized + (residual - residual.detach())


def forward_train(net, ids, plan):
    """Use exact decoded values in the forward and an identity STE on the residual."""
    if plan is None:
        return net(ids)
    decoded = None

    def attention(loop, q, k, values, mask, window, native):
        nonlocal decoded
        write = WRITE_FOR.get(loop)
        if write not in plan:
            return native(q, k, values, mask)
        item = plan[write]
        v0, fused = values.split(net.dh, dim=-1)
        if loop == write:
            decoded = straight_through_residual(v0, fused, item)
        x, az = native(q, k, torch.cat((v0, decoded), dim=-1), mask).split(net.dh, dim=-1)
        return torch.cat((x, restore(x, az, item)), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attention
        return net(ids)
    finally:
        net.attention_transform = previous


def cross_entropy(net, inputs, targets, plan, reduction='mean'):
    logits = forward_train(net, inputs, plan)
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction=reduction)


@torch.inference_mode()
def evaluate(net, rows, batch, device, plan):
    previous = net.training
    net.eval()
    total, count = 0.0, 0
    try:
        for start in range(0, len(rows), batch):
            inputs, targets = train.split_batch(rows[start:start + batch], device)
            total += cross_entropy(net, inputs, targets, plan, reduction='sum').item()
            count += targets.numel()
    finally:
        net.train(previous)
    loss = total / count
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite validation CE')
    return loss, count


def restore_resume(net, optimizer, state, config, initial, stop, device):
    if state['config'] != config or state['initial'] != initial:
        raise ValueError('Resume configuration or source initialization does not match')
    step, tokens = state['step'], state['tokens_seen']
    if not 0 <= step < stop or tokens != step * config['batch'] * config['targets_per_row']:
        raise ValueError('Resume checkpoint has invalid local step or token coordinates')
    net.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    if torch.device(device).type == 'cuda':
        torch.cuda.set_rng_state(state['cuda_rng'], device=device)
    return step, tokens


def optimizer_digest(state):
    return train.tensor_digest((f'{index}.{name}', value)
                               for index, values in sorted(state['state'].items())
                               for name, value in sorted(values.items()))


def record_evaluation(net, validation, batch, device, plan, writer, log, step, tokens, lr):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss, count = evaluate(net, validation, batch, device, plan)
    torch.cuda.synchronize(device)
    train.write_record(log, {'event': 'eval', 'step': step, 'tokens_seen': tokens, 'eval_targets': count,
                             'loss': loss, 'lr': lr, 'seconds': time.perf_counter() - started,
                             **train.memory_record(device)})
    writer.add_scalar('tokens/val_lm_loss', loss, tokens)
    writer.add_scalar('updates/val_lm_loss', loss, step)
    writer.flush()
    print(f'eval step={step} tokens={tokens} val_loss={loss:.6f} eval_targets={count}', flush=True)


def main():
    from torch.utils.tensorboard import SummaryWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--arm', choices=TREATMENTS, required=True)
    parser.add_argument('--bits', type=int, choices=(2, 3, 4, 8), default=3)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--stop-at', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--eval-every', type=int, default=128)
    parser.add_argument('--eval-rows', type=int, default=64)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    stop = args.steps if args.stop_at is None else args.stop_at
    if min(args.steps, args.batch, args.eval_every, args.eval_rows) <= 0 or not 0 <= stop <= args.steps:
        parser.error('Expected a positive schedule, batch and evaluation size, with stop-at inside the schedule')

    paths = {split: args.data / f'{split}_160.npy' for split in ('train', 'dev')}
    corpus, validation = (np.load(path, mmap_mode='r') for path in paths.values())
    if corpus.shape[1] != train.ROW_LENGTH or validation.shape[1] != train.ROW_LENGTH:
        raise ValueError('Expected 512 tokens per training and development row')
    if len(corpus) < args.steps * args.batch or len(validation) < args.eval_rows:
        raise ValueError('Corpus does not cover the fixed schedule and development panel')
    validation = validation[:args.eval_rows]

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda')
    disable_tf32(device)
    source = torch.load(args.ckpt, map_location='cpu', mmap=True, weights_only=True)
    source_config = source['config']
    if source['step'] != SOURCE_STEP or source_config['arm'] != 'v6' or source_config['model']['d_model'] != 160:
        raise ValueError('Expected the d160 V6 source checkpoint at step 1024')
    torch.manual_seed(source_config['seed'])
    net = load_net(args.ckpt, device=device)
    net.train()
    initial = train.initial_summary(net)
    source_optimizer = source['optimizer']
    optimizer = train.build_optimizer(net)
    stats_sha = train.sha256_file(args.stats)
    plan = None
    if args.arm != 'native':
        stats = torch.load(args.stats, map_location='cpu', weights_only=True)
        plan = move_plan(make_plan({write: stats[write] for write in READERS}, args.arm, args.bits), device)

    config = {
        'arm': 'v6', 'treatment': args.arm, 'bits': args.bits, 'model': source_config['model'],
        'seed': source_config['seed'], 'source_path': str(args.ckpt.resolve()),
        'source_sha256': train.sha256_file(args.ckpt), 'source_step': source['step'],
        'source_tokens_seen': source['tokens_seen'], 'source_optimizer_sha256': optimizer_digest(source_optimizer),
        'stats_path': str(args.stats.resolve()), 'stats_sha256': stats_sha,
        'data_sha256': {split: train.sha256_file(path) for split, path in paths.items()},
        'steps': args.steps, 'batch': args.batch, 'eval_every': args.eval_every, 'eval_rows': args.eval_rows,
        'targets_per_row': train.TARGETS_PER_ROW,
        'train_targets': args.steps * args.batch * train.TARGETS_PER_ROW,
        'eval_targets': args.eval_rows * train.TARGETS_PER_ROW,
        'precision': 'FP32', 'loss': 'mean next-token CE over all targets',
        'optimizer': {'name': 'fused AdamW', 'peak_lr': PEAK_LR, 'clip_norm': train.CLIP,
                      'warmup_updates': math.ceil(0.05 * args.steps), 'lr_floor_fraction': train.LR_FLOOR,
                      'source_groups': [{key: value for key, value in group.items() if key != 'params'}
                                        for group in source_optimizer['param_groups']]},
    }
    start_step, tokens = 0, 0
    if args.resume is None:
        optimizer.load_state_dict(source_optimizer)
    else:
        state = torch.load(args.resume, map_location='cpu', mmap=True, weights_only=True)
        start_step, tokens = restore_resume(net, optimizer, state, config, initial, stop, device)
        del state
    del source, source_optimizer

    args.out.mkdir()
    params = sum(p.numel() for p in net.parameters())
    info = {'config': config, 'initial': initial, 'params_total': params,
            'params_nonembedding': params - net.emb.weight.numel(),
            'data_paths': {split: str(path.resolve()) for split, path in paths.items()},
            'resume_from': str(args.resume.resolve()) if args.resume is not None else None,
            'start_step': start_step, 'start_tokens': tokens, 'stop_at': stop,
            'device': torch.cuda.get_device_name(device), 'torch_version': str(torch.__version__)}
    with (args.out / 'config.json').open('x', encoding='utf-8') as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
        stream.write('\n')

    segment = 'initial' if args.resume is None else f'resume_from_{start_step:06d}'
    with SummaryWriter(str(args.out / 'tensorboard' / segment)) as writer, \
            (args.out / 'metrics.jsonl').open('x', encoding='utf-8') as log:
        if args.resume is None:
            record_evaluation(net, validation, args.batch, device, plan, writer, log, 0, tokens,
                              optimizer.param_groups[0]['lr'])
            train.checkpoint(args.out, net, optimizer, config, initial, 0, tokens)
        for step in range(start_step + 1, stop + 1):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            inputs, targets = train.split_batch(train.train_rows(corpus, step, args.batch), device)
            lr = learning_rate(step, args.steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(net, inputs, targets, plan)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f'Non-finite training CE at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), train.CLIP, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            effective = targets.numel()
            tokens += effective
            record = {'event': 'train', 'step': step, 'tokens_seen': tokens, 'effective_tokens': effective,
                      'loss': value, 'lr': lr, 'grad_norm': norm.item(), 'seconds': time.perf_counter() - started,
                      **train.memory_record(device)}
            train.write_record(log, record)
            train.record_update(writer, record)
            if step == start_step + 1 or step % 20 == 0 or step == stop:
                print(f'{args.arm} step={step} tokens={tokens} loss={value:.6f} lr={lr:.4g}', flush=True)
            if step % args.eval_every == 0 or step == stop:
                record_evaluation(net, validation, args.batch, device, plan, writer, log, step, tokens, lr)
                train.checkpoint(args.out, net, optimizer, config, initial, step, tokens)


if __name__ == '__main__':
    main()
