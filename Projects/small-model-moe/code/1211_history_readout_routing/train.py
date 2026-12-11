"""Train and evaluate a single matched K1 routing arm."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import build_model, build_opt, upstream_config


def replace_file(path, write):
    tmp = path.with_suffix(path.suffix + '.tmp')
    write(tmp)
    os.replace(tmp, path)


def dump(path, data):
    replace_file(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n'))


def save(path, state):
    replace_file(path, lambda tmp: torch.save(state, tmp))


def append(path, data):
    with path.open('a') as f:
        f.write(json.dumps(data, allow_nan=False) + '\n')


def fingerprint_state(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def independent_donors(indices):
    """Deterministic cyclic derangement preserving the upstream sample draws.

    Packed source documents are at most 512 tokens, so nonadjacent 512-token
    rows cannot contain parts of the same source document. Check four hops:
    an earlier routing choice can affect a later donor's current query.
    """
    positions = np.arange(len(indices))
    shifts = sorted(range(1, len(indices)), key=lambda s: (abs(s - len(indices) / 2), s))
    shuffled = np.random.default_rng(1211).permutation(positions)
    for order in (positions, shuffled):
        ordered_rows = indices[order]
        for shift in shifts:
            neighbors = np.stack([np.roll(ordered_rows, hop * shift) for hop in range(1, 5)])
            if np.all(np.abs(ordered_rows - neighbors) > 1):
                donors = positions.copy()
                donors[order] = np.roll(order, shift)
                return torch.as_tensor(donors, device='cuda')
    raise ValueError('No independent no-self cyclic context donor in this batch')


@torch.no_grad()
def evaluate(model, val, batch, bucket, window=None):
    model.eval()
    t0 = time.monotonic()
    layers = val.shape[1]
    mask = None
    if window is not None and window < layers:
        axis = torch.arange(layers, device='cuda')
        delta = axis[:, None] - axis[None, :]
        mask = ((delta >= 0) & (delta < window))[None, None]
    losses, counts = [], []
    for start in range(0, len(val), batch):
        ids = torch.as_tensor(val[start:start + batch].astype(np.int64), device='cuda')
        if model.arm == 'A2':
            model.route_permutation = independent_donors(np.arange(start, start + len(ids)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores, _ = model(ids, attn_mask=mask)
        y = ids[:, 1:]
        nll = F.cross_entropy(scores[:, :-1].flatten(0, 1).float(), y.flatten(),
                              reduction='none').view_as(y)
        if not torch.isfinite(nll).all().item():
            raise ValueError('nonfinite evaluation loss')
        which = bucket[y]
        loss = torch.zeros((len(y), 5), device='cuda').scatter_add_(1, which, nll)
        count = torch.zeros_like(loss, dtype=torch.int64).scatter_add_(1, which, torch.ones_like(y))
        losses.append(loss.cpu().numpy().astype(np.float64))
        counts.append(count.cpu().numpy())
    sums, n = np.concatenate(losses), np.concatenate(counts)
    total = sums.sum(0)
    den = n.sum(0)
    stats = dict(val_ce=float(total.sum()/den.sum()), eval_seconds=time.monotonic()-t0, counts=den.tolist(),
                 buckets=[float(s/c) if c else None for s, c in zip(total, den)])
    per_record = dict(sums=sums.sum(1), counts=n.sum(1), bucket_sums=sums, bucket_counts=n)
    model.train()
    return stats, per_record


def mark(writer, update, tokens, lr, loss, stats, weights, valid_per_update):
    writer.add_scalar('tokens/train_lm_loss', stats['ntp'], tokens)
    writer.add_scalar('updates/train_lm_loss', stats['ntp'], update)
    writer.add_scalar('tokens/train_total_loss', loss, tokens)
    writer.add_scalar('updates/learning_rate', lr, update)
    writer.add_scalar('progress/tokens_seen', tokens, update)
    writer.add_scalar('progress/optimizer_step', update, tokens)
    writer.add_scalar('progress/effective_tokens_per_update', valid_per_update, update)
    for key, value in stats.items():
        if key == 'ntp':
            continue
        weight = weights.get(key)
        if weight is not None:
            for axis, x in (('tokens', tokens), ('updates', update)):
                writer.add_scalar(f'{axis}/loss_component/{key}_raw', value, x)
                writer.add_scalar(f'{axis}/loss_component/{key}_weighted', value * weight, x)


def run(args):
    from torch.utils.tensorboard import SummaryWriter

    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name():
        raise RuntimeError('This run requires exactly one visible H100 or H100 MIG')
    cfg = {**upstream_config(), 'seed': args.seed, 'steps': args.steps}
    cfg['batch'] = args.batch
    cfg['accum'] = 64 // args.batch
    if args.batch != 32 and not args.smoke:
        raise ValueError('The paired formal comparison uses the original microbatch of 32')
    data = args.data
    train = np.load(data / 'train.npy', mmap_mode='r')
    val = np.load(data / 'val.npy', mmap_mode='r')
    bucket_path = data / 'bucket.npy'
    if not bucket_path.is_file():
        bucket_path = data / 'tok_bucket.npy'
    bucket = torch.as_tensor(np.load(bucket_path), device='cuda', dtype=torch.long)
    if train.shape[1] != 512 or val.shape[1] != 512 or bucket.shape != (16384,):
        raise ValueError('Train/eval shapes or frequency buckets do not match K1')
    if len(val) % args.batch:
        raise ValueError('Validation rows must form whole matched evaluation batches')
    run_root = args.run
    seed_root = run_root / f'seed{args.seed}'
    out = seed_root / args.arm
    out.mkdir(parents=True, exist_ok=args.resume is not None)
    train_hash = json.loads((data / 'meta.json').read_text())
    if torch.cuda.get_device_properties(0).total_memory < 36 * 1024**3:
        raise RuntimeError('Unexpected H100 capacity')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model(cfg, args.arm).cuda()
    adam, muon = build_opt(model, cfg, cfg['lr'])
    initial = seed_root / 'initial.pt'
    init_hash = fingerprint_state(model.state_dict())
    if not initial.exists():
        save(initial, model.state_dict())
    else:
        initial_weights = torch.load(initial, map_location='cpu', weights_only=True)
        if fingerprint_state(initial_weights) != init_hash:
            raise ValueError('Initial weights changed across matched arms')
        model.load_state_dict(initial_weights)
    n_params = sum(p.numel() for p in model.parameters())
    nonemb = sum(p.numel() for name, p in model.named_parameters()
                 if not name.startswith(('emb','head')))
    stat = dict(arm=args.arm, cfg=cfg, data=str(data), lineage=train_hash,
                initial_sha256=init_hash, params_total=n_params, params_nonemb=nonemb,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                expert_dispatch='BF16 grouped GEMM over nonempty experts',
                resource_profile=os.getenv('RESOURCE_PROFILE', 'local_h100_mig'),
                job=os.getenv('SCO_JOB_NAME'), validation_rows=len(val))
    if args.arm == 'A2':
        stat['donor_policy'] = 'deterministic cyclic shift; nonadjacent original rows over four hops'
    token_per_update = 64 * 511
    start = 0
    if args.resume:
        old = torch.load(args.resume, map_location='cpu', weights_only=False)
        if old['cfg'] != cfg or old['arm'] != args.arm or old['initial_sha256'] != init_hash:
            raise ValueError('Resume must use the same arm, schedule and initialization')
        model.load_state_dict(old['model'])
        adam.load_state_dict(old['adam'])
        for a, b in zip(muon.bufs, old['muon']):
            a.copy_(b)
        rng.bit_generator.state = old['data_rng']
        torch.set_rng_state(old['cpu_rng'])
        torch.cuda.set_rng_state(old['cuda_rng'])
        start = old['step']
        if old['valid_tokens'] != start * token_per_update:
            raise ValueError('Resume token counter mismatch')
    dump(out / 'run_config.json', stat)
    tb = out / 'tensorboard'
    writer = SummaryWriter(str(tb / f'resume_{start:05d}' if start else tb))
    t0 = time.monotonic()
    milestones = {s for s in (500, 1000, 2000, args.steps) if s <= args.steps}
    if args.smoke:
        milestones = {args.steps}
    last = None
    weights = dict(mtp2=.2, mtp3=.1, mtp4=.05, aux=.01)
    try:
        for s in range(start + 1, args.steps + 1):
            base_lr = cfg['lr']
            warm = cfg['warmup']
            j = s - 1
            lr = base_lr * ((j + 1) / warm if j < warm else
                            .1 + .45 * (1+math.cos(math.pi*(j-warm)/max(1,args.steps-warm))))
            adam.param_groups[0]['lr'] = lr
            adam.zero_grad(set_to_none=True)
            for p in muon.params:
                p.grad = None
            stats = dict(ntp=0., aux=0., mtp2=0., mtp3=0., mtp4=0.)
            objective = 0.
            for _ in range(cfg['accum']):
                inds = rng.integers(0, len(train), args.batch)
                if args.arm == 'A2':
                    model.route_permutation = independent_donors(inds)
                ids = torch.as_tensor(train[inds].astype(np.int64), device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, detail = model(ids, ids)
                scalar = float(loss.detach())
                if not math.isfinite(scalar):
                    raise ValueError(f'Nonfinite objective at {s}')
                (loss / cfg['accum']).backward()
                objective += scalar / cfg['accum']
                raw = dict(ntp=float(detail['ntp']), aux=float(detail['aux']) / .01)
                raw.update({f'mtp{k}': float(v) for k,v in enumerate(detail['ahead'][1:], 2)})
                if raw.keys() != stats.keys() or not all(math.isfinite(v) for v in raw.values()):
                    raise ValueError(f'Unexpected training loss components at {s}: {raw}')
                for k,v in raw.items():
                    stats[k] += v / cfg['accum']
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
            adam.step()
            muon.step(lr)
            valid = s * token_per_update
            progress = dict(step=s, input_tokens=s * 32768, valid_tokens=valid, lr=lr,
                            objective=objective, grad_norm=norm, seconds=time.monotonic()-t0, **stats)
            mark(writer, s, valid, lr, objective, stats, weights, token_per_update)
            append(out / 'train.jsonl', progress)
            if s == start + 1 or s % 25 == 0 or s == args.steps:
                dump(out/'progress.json', progress)
                print(json.dumps(progress), flush=True)
            if s in milestones:
                path = out / f'step_{s:05d}.pt'
                ckpt = dict(cfg=cfg, arm=args.arm, step=s, valid_tokens=valid, input_tokens=s*32768,
                            initial_sha256=init_hash, model=model.state_dict(), adam=adam.state_dict(),
                            muon=muon.bufs, data_rng=rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state())
                save(path, ckpt)
                panel = val[:args.batch] if args.smoke else val[:512]
                score, records = evaluate(model, panel, args.batch, bucket)
                np.savez_compressed(out / f'eval_{s:05d}.npz', **records)
                last = {**progress, **score, 'checkpoint': str(path)}
                append(out/'curve.jsonl', last)
                writer.add_scalar('tokens/validation_ce', score['val_ce'], valid)
                writer.flush()
        if not args.smoke and last is not None:
            full, records = evaluate(model, val, args.batch, bucket)
            np.savez_compressed(out / 'eval_full.npz', **records)
            ctx, ctx_times = {}, {}
            for w in (16, 32, 128, 512):
                score, records = evaluate(model, val[:512], args.batch, bucket, window=w)
                ctx[str(w)] = score['val_ce']
                ctx_times[str(w)] = score['eval_seconds']
                np.savez_compressed(out / f'ctx{w:03d}.npz', **records)
            stat.update(final_val=full['val_ce'], final_buckets=full['buckets'],
                        final_counts=full['counts'], ctx_windows=ctx, ctx_eval_seconds=ctx_times,
                        full_eval_seconds=full['eval_seconds'], ctx_gain=ctx['16']-ctx['512'])
        stat.update(last=last, step=args.steps,
                    seconds=time.monotonic()-t0, max_memory_bytes=torch.cuda.max_memory_allocated())
        dump(out/'metrics.json', stat)
    finally:
        writer.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument('data', type=Path)
    cli.add_argument('arm', choices=('A0','A1','A2'))
    cli.add_argument('--seed', type=int, default=0)
    cli.add_argument('--steps', type=int, default=3000)
    cli.add_argument('--batch', type=int, default=32, choices=(2,4,8,16,32))
    cli.add_argument('--resume', type=Path)
    cli.add_argument('--smoke', action='store_true')
    run(cli.parse_args())
