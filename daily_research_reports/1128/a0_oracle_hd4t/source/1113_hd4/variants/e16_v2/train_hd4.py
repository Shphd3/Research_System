"""HD4 50B training and native A0 numerical qualification."""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from dense_sae.data import BinaryTokenDataset
from lm_step import a0_mean_hook, build_optimizer, configure_runtime
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint
from moe_baseline.model import DenseAlignedMoE, MoeConfig
from hd4_model import HD4LM
from hd4_teacher import TEACHER_LABEL, encode, load_ht_tree, load_teacher
from side import Side
from teacher import dump, offline_paths, sha
from tree import node_deltas
from evaluate_hd4 import FrozenEval, evaluate, measure_rebuild_flip

ROOT = Path(__file__).resolve().parent
R04 = Path('/data/250010109/MoE_Router/experiments/20261109_atom_concentration_regularizer')
TOTAL = 262144
MICRO = 16
SEQ = 2048
EVAL_STEPS = {250, 500, 1000, 2000, 3816, 5000, 11446, 19076}
WARMUP = 1000

def gate_beta(step, begin=100, full=300):
    return min(1., max(0., (step - begin) / (full - begin)))


def gate_tau(side):
    if side is None:
        return None
    value = float(side.tau)
    return value if math.isfinite(value) else None


def gather_rows(local, world):
    if world == 1:
        return local
    gathered = local.new_empty((len(local) * world, *local.shape[1:]))
    dist.all_gather_into_tensor(gathered, local.contiguous())
    return gathered


class GateObserver:
    """Collect actual LM gradients and gate statistics for one optimizer update."""

    def __init__(self, layers, device):
        self.margins = [[] for _ in range(layers)]
        self.path_matches = torch.zeros(layers, 4, device=device, dtype=torch.long)
        self.norm2 = torch.zeros(layers, 4, device=device, dtype=torch.float64)
        self.unit = torch.ones((), device=device, dtype=torch.long)

    def _norm_hook(self, layer, field, valid):
        def observe(grad):
            flat = grad.detach().reshape(len(valid), -1)
            self.norm2[layer, field] += flat[valid].float().square().sum(dtype=torch.float64)
        return observe

    def observe(self, layer, gate_input, expert_input, path, valid, gates, margins, fresh_path):
        if gates is not None:
            self.unit *= torch.all(gates.detach() == 1).long()
            gate_input.register_hook(self._norm_hook(layer, 0, valid))
        expert_input.register_hook(self._norm_hook(layer, 1, valid))
        self.margins[layer].append(margins.detach()[valid])
        self.path_matches[layer] += (fresh_path[valid] == path[valid]).sum(dim=0)
        norms = expert_input.detach().reshape(len(valid), -1)[valid].float().norm(dim=1)
        self.norm2[layer, 2] += norms.sum(dtype=torch.float64)
        self.norm2[layer, 3] += valid.sum()

    def finalize(self, side, beta, step, rank, world):
        reduce(self.path_matches)
        reduce(self.norm2)
        reduce(self.unit, op=dist.ReduceOp.MIN)
        layers = []
        for layer, chunks in enumerate(self.margins):
            margins = gather_rows(torch.cat(chunks), world)
            if rank != 0:
                continue
            values = margins.cpu().numpy()
            q10, q50, q90 = np.quantile(values, (.1, .5, .9))
            gate_sq, expert_sq, norm_sum, valid = self.norm2[layer].tolist()
            stat = side.grad_norms[layer]
            layers.append(dict(
                layer=layer, lm_norm=stat['lm_norm'], reconstruction_norm=stat['reconstruction_norm'],
                encoder_lm_to_reconstruction=stat['ratio'], m_p10=float(q10), m_p50=float(q50),
                m_p90=float(q90), m_negative_fraction=float(np.mean(values < 0)),
                fresh_path_agreement=(self.path_matches[layer].double() / valid).tolist(),
                gate_to_expert_grad_norm=math.sqrt(gate_sq / max(expert_sq, 1e-300)),
                h_norm_mean=norm_sum / valid, positions=int(valid)))
        return dict(step=step, beta=beta, tau=gate_tau(side), unit_forward_exact=bool(self.unit), layers=layers)


@torch.no_grad()
def calibrate_gate(model, side, batches, device, rank, world, step, *, amp=True):
    # Replay the actual update batch after the newly matched tree is in place.
    was_training = model.training
    model.eval()
    chunks = []
    try:
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            valid = y.flatten().ne(-100)
            with torch.autocast('cuda', torch.bfloat16, enabled=amp and device.type == 'cuda'):
                _, captured = model.forward_features(x, side=side, samples=torch.arange(x.numel(), device=device))
            margins = []
            for layer, (h, block) in enumerate(zip(captured, model.deep_blocks)):
                _, signed, _ = side.gate(layer, h, block.moe.last_routes, block.moe.load_bias,
                                          0., diagnostics=True)
                margins.append(signed[valid].float().abs())
            chunks.append(torch.cat(margins, dim=1))
        all_margins = gather_rows(torch.cat(chunks), world)
        if rank == 0:
            side.tau.fill_(float(np.median(all_margins.cpu().numpy())))
        if world > 1:
            dist.broadcast(side.tau, src=0)
        tau = gate_tau(side)
        if tau is None or tau <= 0:
            raise FloatingPointError(f'Invalid gate temperature {tau} at step {step}')
        return dict(step=step, tau=tau, positions=len(all_margins), layers=len(model.deep_blocks), depths=4,
                    source='Replay of this actual global update batch after the matched rebuild',
                    median='Pooled absolute pre-bias selected-side margins')
    finally:
        model.train(was_training)


def utc():
    return datetime.now(timezone.utc).isoformat()


def reduce(tensor, op=dist.ReduceOp.SUM):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor


def append_json(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')


class Stream:
    """One physical rank owns one or two original A0 logical 32-sequence lanes."""
    def __init__(self, cfg, rank, world, cursor=0):
        self.ds = BinaryTokenDataset(cfg['data_dir'], SEQ, max_tokens=cfg['unique_data_tokens'])
        self.nseq = 128 // world
        self.first = rank * self.nseq
        self.lanes = []
        for lane_id in range(self.first // 32, (self.first + self.nseq) // 32):
            lane = DenseReferenceStream(self.ds, cfg, lane_id)
            epoch, offset = divmod(cursor, lane.steps_per_epoch)
            if epoch or offset:
                lane = DenseReferenceStream(self.ds, cfg, lane_id, progress=offset, epoch=epoch)
            self.lanes.append(lane)

    def batches(self):
        ids = []
        for lane in self.lanes:
            ids.extend(lane.next_ids())
            lane.progress += 1
        batches = []
        for start in range(0, len(ids), MICRO):
            rows = [self.ds[i] for i in ids[start:start + MICRO]]
            x, y = zip(*rows)
            batches.append((torch.stack(x), torch.stack(y)))
        return batches, ids

    def calibration_batches(self):
        return self.batches()[0]

    def state(self):
        return [lane.state() for lane in self.lanes]


def setup():
    rank, world, local = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    configure_runtime()
    torch.set_num_threads(4)
    return rank, world, torch.device('cuda', local)


def initialize(config, arm, device, mode):
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    c = MoeConfig.from_dict(config['model'])
    if mode == 'reference':
        model = DenseAlignedMoE(c)
    else:
        model = HD4LM(c, deep_mode=mode)
    data = torch.load(R04 / 'inputs/initial_state.pt', map_location='cpu', weights_only=False, mmap=True)
    if mode == 'reference':
        model.load_state_dict(data['model'])
    else:
        model.load_a0_initial(data['model'])
    del data
    return model.to(device)


def wrap(model, device):
    ddp = DDP(model, device_ids=[device.index], broadcast_buffers=False,
              gradient_as_bucket_view=True, bucket_cap_mb=25, find_unused_parameters=False)
    ddp.register_comm_hook(None, a0_mean_hook)
    return ddp


def topology_contract(cfg, world):
    return dict(micro_batch_size=MICRO, sequence_length=SEQ, gradient_accumulation_steps=128 // world // MICRO,
                logical_lanes=4, effective_tokens=TOTAL, world=world,
                normalization='Per-microbatch CE sum × physical world / global valid targets; NCCL predivide mean once',
                parameter_dtype='float32', gradient_dtype='float32', expert_accumulation_dtype='float32',
                data_manifest_sha256=cfg['data_manifest_sha256'])


def distributed_batch_identity(batches, ids, rank, world, device):
    rows = [None] * world
    dist.all_gather_object(rows, ids)
    flattened = [i for row in rows for i in row]
    if len(flattened) != 128 or len(set(flattened)) != 128:
        raise RuntimeError('Global update did not contain 128 distinct ordered sequences')
    local = torch.cat([y.ne(-100) for _, y in batches], dim=0).to(device)
    all_masks = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(all_masks, local)
    batch_hash, first, last, valid = global_fingerprint(rows, torch.cat(all_masks).cpu().numpy())
    if valid != TOTAL:
        raise RuntimeError(f'Global update had {valid} valid positions')
    return dict(batch_sha256=batch_hash, sample_min=first, sample_max=last, tokens=valid,
                logical_lane_sample_ids=[flattened[i:i+32] for i in range(0, 128, 32)])


def engine_step(model, ddp, opt, schedule, cfg, batches, world, device, *, reference=False,
                side=None, teacher=None, tree=None, step=1, seq_offset=0, observer=None):
    opt.zero_grad(set_to_none=True)
    model.train()
    model.begin_load_step()
    beta = gate_beta(step) if side is not None else 0.
    samples, sample_chunks = None, []
    if side is not None:
        side.zero_grad()
        offsets = np.random.default_rng(170000 + step).integers(32, size=(128, 64)) + np.arange(64) * 32
        sample_chunks = [[] for _ in model.deep_blocks]
    local = torch.zeros(2, device=device, dtype=torch.float64)
    for micro, (x, y) in enumerate(batches):
        if tuple(x.shape) != (MICRO, SEQ) or y.shape != x.shape:
            raise RuntimeError(f'Unexpected physical microbatch shape {tuple(x.shape)}')
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
        teacher_deltas = None
        if teacher is not None:
            teacher_deltas = node_deltas(*encode(*teacher, x, bf16=True), tree)
        if side is not None:
            lo = seq_offset + micro * MICRO
            idx = offsets[lo:lo + MICRO] + np.arange(MICRO)[:, None] * SEQ
            samples = torch.as_tensor(idx.flatten(), device=device)
        sync = ddp.no_sync() if micro + 1 < len(batches) else nullcontext()
        with sync:
            with torch.autocast('cuda', torch.bfloat16):
                if reference:
                    out = ddp(x, target_ids=y)
                    ce, tokens, captured = out.lm_loss_sum, out.lm_tokens, []
                else:
                    ce, tokens, captured = ddp(x, y, teacher_deltas=teacher_deltas, side=side,
                                               samples=samples, gate_beta=beta, gate_observer=observer)
                loss = ce * (world / TOTAL)
            loss.backward()  # A0 and repaired HA5 require backward outside autocast.
        local += torch.stack((ce.detach().double(), tokens.double()))
        for layer, capture in zip(sample_chunks, captured):
            layer.append(capture)
    reduce(local)
    if int(local[1]) != TOTAL:
        raise RuntimeError(f'Expected {TOTAL} valid targets, observed {int(local[1])}')
    ce = float(local[0] / local[1])
    dtypes = sorted({str(p.grad.dtype) for p in model.parameters() if p.grad is not None})
    if dtypes != ['torch.float32']:
        raise RuntimeError(f'A0-equivalent gradient accumulation requires FP32: {dtypes}')
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip']))
    if not math.isfinite(grad_norm) or not math.isfinite(ce):
        raise FloatingPointError(f'Nonfinite CE or gradient at attempted update {step}: CE={ce}, grad_norm={grad_norm}')
    if side is not None:
        side.update([torch.cat(layer) for layer in sample_chunks], record_grad_norms=observer is not None)
    lr = opt.param_groups[0]['lr']
    opt.step()
    schedule.step()
    counts = model.end_load_step()
    if torch.is_tensor(counts):
        if not torch.all(counts[:, 0].sum(1) == TOTAL):
            raise RuntimeError('Deep router lost token positions')
        model.update_load_bias(counts)
        native = model.last_native_load
    else:
        native, counts = counts, None
    if any(x['valid_tokens'] != TOTAL or x['dropped_assignments'] != 0 for x in native.values()):
        raise RuntimeError('A0 router lost valid assignments')
    return dict(train_ce=ce, grad_norm=grad_norm, lr=lr, shallow_load=native,
                deep_counts=None if counts is None else counts.tolist(), gate_beta=beta if side else None)


def optimizer_audit(model, optimizer, side, cfg, arm):
    with torch.device('meta'):
        baseline = DenseAlignedMoE(MoeConfig.from_dict(cfg['model']))
    def summarize(parameters, policies):
        patterns = {}
        for name, p in parameters:
            wd = policies[id(p)]
            group = patterns.setdefault(wd, dict(parameters=0, elements=0, name_patterns=set()))
            group['parameters'] += 1
            group['elements'] += p.numel()
            group['name_patterns'].add('.'.join('*' if t.isdecimal() else t for t in name.split('.')))
        return [dict(weight_decay=wd, lr_multiplier=1., **{**group, 'name_patterns': sorted(group['name_patterns'])})
                for wd, group in sorted(patterns.items())]
    baseline_groups = {id(p): cfg['weight_decay'] if p.ndim >= 2 else 0. for p in baseline.parameters()}
    actual_groups = {id(p): g['weight_decay'] for g in optimizer.param_groups for p in g['params']}
    baseline_named = dict(baseline.named_parameters())
    actual_named = dict(model.named_parameters())
    mismatches = [k for k in actual_named.keys() & baseline_named.keys()
                  if actual_groups[id(actual_named[k])] != baseline_groups[id(baseline_named[k])]]
    new_policy_bad = [k for k, p in actual_named.items()
                      if actual_groups[id(p)] != (cfg['weight_decay'] if p.ndim >= 2 else 0.)]
    side_groups = None if side is None else [dict(weight_decay=g['weight_decay'], lr=g['lr'],
                        parameters=len(g['params']), elements=sum(p.numel() for p in g['params'])) for g in side.opt.param_groups]
    buffers = [k for k, _ in model.named_buffers() if k.endswith('.load_bias')]
    passed = not mismatches and not new_policy_bad and not any(g['weight_decay'] for g in side_groups or [])
    return dict(passed=passed, arm=arm, baseline=summarize(baseline_named.items(), baseline_groups),
                actual=summarize(actual_named.items(), actual_groups),
                common_parameter_group_mismatches=mismatches, new_parameter_group_mismatches=new_policy_bad,
                non_trainable_buffers=buffers, side_optimizer=side_groups, side_ema_is_buffer=True)


def run_checks(args, cfg, rank, world, device):
    checks = ROOT / 'checks'
    checks.mkdir(exist_ok=True)
    if args.phase == 'topology_check':
        model = initialize(cfg, args.arm, device, 'native')
        ddp = wrap(model, device)
        opt, sched = build_optimizer(model, cfg)
        batches, ids = Stream(cfg, rank, world).batches()
        identity = distributed_batch_identity(batches, ids, rank, world, device)
        row = engine_step(model, ddp, opt, sched, cfg, batches, world, device)
        result = dict(passed=True, arm=args.arm, job=args.job, **topology_contract(cfg, world),
                      **identity, grad_norm=row['grad_norm'], train_ce=row['train_ce'])
        if rank == 0:
            dump(checks / f'G2_world{world}.json', result)
            print('G2', json.dumps(result), flush=True)
        return
    new = initialize(cfg, args.arm, device, 'native')
    old = initialize(cfg, args.arm, device, 'reference')
    new_ddp, old_ddp = wrap(new, device), wrap(old, device)
    new_opt, new_sched = build_optimizer(new, cfg)
    old_opt, old_sched = build_optimizer(old, cfg)
    reference_ce = json.loads((ROOT / 'references/A0_train_ce.json').read_text())
    reference_grad = json.loads((ROOT / 'references/A0_grad_norm.json').read_text())
    stream = Stream(cfg, rank, world)
    steps = []
    for step in range(1, 21):
        batches, ids = stream.batches()
        identity = distributed_batch_identity(batches, ids, rank, world, device)
        actual = engine_step(new, new_ddp, new_opt, new_sched, cfg, batches, world, device)
        new_opt.zero_grad(set_to_none=True)
        expected = engine_step(old, old_ddp, old_opt, old_sched, cfg, batches, world, device, reference=True)
        old_opt.zero_grad(set_to_none=True)
        diff = abs(actual['train_ce'] - expected['train_ce'])
        grad_diff = abs(actual['grad_norm'] - expected['grad_norm']) / max(abs(expected['grad_norm']), 1e-30)
        hist_ce = reference_ce[str(step)]
        hist_g = reference_grad[str(step)]
        row = dict(step=step, actual_ce=actual['train_ce'], reference_ce=expected['train_ce'],
                   historical_A0_ce=hist_ce, abs_historical_A0_ce_difference=abs(actual['train_ce'] - hist_ce),
                   actual_grad_norm=actual['grad_norm'], reference_grad_norm=expected['grad_norm'],
                   historical_A0_grad_norm=hist_g, abs_ce_diff=diff, relative_grad_norm_diff=grad_diff,
                   relative_historical_grad_norm_diff=abs(actual['grad_norm'] - hist_g) / max(abs(hist_g), 1e-30),
                   batch_sha256=identity['batch_sha256'])
        steps.append(row)
        if rank == 0:
            print('G3', json.dumps(row), flush=True)
    passed = all(x['abs_ce_diff'] < 1e-3 and x['relative_grad_norm_diff'] < 1e-3
                 and x['abs_historical_A0_ce_difference'] < 1e-3 for x in steps)
    if rank == 0:
        dump(checks / f'G3_native_equivalence_world{world}.json', dict(
            passed=passed, world=world, arm=args.arm, job=args.job, steps=steps,
            max_abs_ce_diff=max(x['abs_ce_diff'] for x in steps),
            max_abs_historical_A0_ce_difference=max(x['abs_historical_A0_ce_difference'] for x in steps),
            max_relative_grad_norm_diff=max(x['relative_grad_norm_diff'] for x in steps)))
    if not passed:
        raise RuntimeError('G3 native A0 numerical equivalence failed')


def rng_state():
    return dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(value):
    torch.set_rng_state(value['torch_cpu'])
    torch.cuda.set_rng_state(value['torch_cuda'])
    np.random.set_state(value['numpy'])
    random.setstate(value['python'])


def atomic_torch_save(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_checkpoint(out, arm, phase, model, opt, sched, side, world, rank, state, *, milestone=False, forensic=False):
    ranks = [None] * world
    dist.all_gather_object(ranks, rng_state())
    if rank == 0:
        ckpts = out / 'checkpoints'
        ckpts.mkdir(exist_ok=True)
        step = state['step']
        path = ckpts / (f'forensic_{step:06d}.pt' if forensic else f'step_{step:06d}.pt')
        atomic_torch_save(path, dict(**state, model=model.state_dict(), optimizer=opt.state_dict(),
                                     scheduler=sched.state_dict(), side=side.state() if side else None,
                                     rng=ranks, arm=arm, phase=phase, world=world, resumable=not forensic))
        receipt = dict(step=step, tokens=step * TOTAL, path=path.name, size=path.stat().st_size,
                       sha256=sha(path), milestone=milestone, resumable=not forensic, utc=utc())
        dump(path.with_suffix('.json'), receipt)
        if not forensic:
            dump(out / 'latest_checkpoint.json', receipt)
            if not (out / 'first_checkpoint.json').exists():
                dump(out / 'first_checkpoint.json', receipt)
            rolling = [p for p in sorted(ckpts.glob('step_*.json')) if not json.loads(p.read_text())['milestone']]
            for old in rolling[:-2]:
                old.with_suffix('.pt').unlink(missing_ok=True)
                old.unlink()
    dist.barrier()
    return path if rank == 0 else None


def find_checkpoint(out, rank, device):
    result = [None, None]
    if rank == 0:
        ckpts = out / 'checkpoints'
        receipts = sorted(ckpts.glob('step_*.json'), reverse=True)
        try:
            for meta in receipts:
                row = json.loads(meta.read_text())
                p = ckpts / row['path']
                if p.is_file() and p.stat().st_size == row['size'] and sha(p) == row['sha256']:
                    result[0] = str(p)
                    break
            if receipts and result[0] is None:
                raise RuntimeError(f'No verified checkpoint in {ckpts}')
        except (ValueError, RuntimeError, OSError) as exc:
            result[1] = str(exc)
    dist.broadcast_object_list(result, src=0, device=device)
    if result[1]:
        raise RuntimeError(result[1])
    return result[0]


def reconcile(out, step):
    stamp = time.time_ns()
    log = out / 'metrics.jsonl'
    if log.exists():
        temp = out / 'metrics.reconcile.tmp'
        archived = out / f'uncommitted_metrics_{stamp}.jsonl'
        had_extra = False
        with log.open() as source, temp.open('w') as committed, archived.open('w') as extra:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith('\n'):
                        raise
                    extra.write(line)
                    had_extra = True
                    continue
                if row['step'] > step:
                    extra.write(line)
                    had_extra = True
                else:
                    committed.write(line if line.endswith('\n') else line + '\n')
        temp.replace(log)
        if not had_extra:
            archived.unlink()
    future = []
    for pattern in ('eval_*.json', 'positions_*.npz', 'tree_[0-9]*.json', 'tree_ce_after_*.json', 'gate_[0-9]*.json'):
        for p in out.glob(pattern):
            if int(p.stem.rsplit('_', 1)[1]) > step:
                future.append(p)
    if future:
        archived = out / f'uncommitted_outputs_{stamp}'
        archived.mkdir()
        for p in future:
            p.replace(archived / p.name)


def evaluate_boundary(model, side, tree, ev, step, out, device, rank, world, tb, rebuild, counts,
                      previous_step, teacher, smoke):
    try:
        return evaluate(model, side, tree, ev, step, 1024, out, device, rank, world, tb, rebuild, counts,
                        previous_step=previous_step or None, teacher=teacher)
    except FloatingPointError as exc:
        if rank == 0:
            reason = dict(step=step, reason=str(exc), stage='full_eval', stop=True, utc=utc(),
                          checkpoint=str(out / 'latest_checkpoint.json'))
            append_json(out / 'alerts.jsonl', reason)
            dump(out / 'halted.json', reason)
            if smoke:
                dump(out / 'smoke_gate.json', dict(passed=False, **reason))
        dist.barrier()
        raise


def write_tb(tb, row, model, side):
    step, tokens = row['step'], row['tokens']
    tb.add_scalar('updates/train_lm_loss', row['train_ce'], step)
    tb.add_scalar('tokens/train_lm_loss', row['train_ce'], tokens)
    tb.add_scalar('updates/train_total_loss', row['train_ce'], step)
    tb.add_scalar('tokens/train_total_loss', row['train_ce'], tokens)
    tb.add_scalar('updates/learning_rate', row['lr'], step)
    tb.add_scalar('updates/gradient_norm', row['grad_norm'], step)
    tb.add_scalar('updates/valid_tokens_per_second', row['valid_tokens_per_second'], step)
    tb.add_scalar('progress/tokens_seen', tokens, step)
    tb.add_scalar('progress/optimizer_step', step, tokens)
    tb.add_scalar('progress/effective_tokens_per_update', TOTAL, step)
    for key, metrics in row['shallow_load'].items():
        for expert, frac in enumerate(metrics['load_fraction']):
            tb.add_scalar(f'train/shallow/{key}/expert_{expert}/fraction', frac, step)
        tb.add_scalar(f'train/shallow/{key}/routing_entropy', metrics['routing_entropy'], step)
    for local_layer, nodes in enumerate(row['deep_counts']):
        layer = local_layer + model.deep_start
        for n, ((left, right), bias) in enumerate(zip(nodes, row['node_bias'][local_layer])):
            if left + right:
                tb.add_scalar(f'train/deep/layer_{layer}/node_{n}/right_fraction', right / (left + right), step)
            tb.add_scalar(f'train/deep/layer_{layer}/node_{n}/load_bias', bias, step)
    if side is not None:
        tb.add_scalar('train/dictionary/gate_beta', row['gate_beta'], step)
        for k, err in enumerate(side.error):
            layer = k + model.deep_start
            tb.add_scalar(f'train/dictionary/layer_{layer}/reconstruction_mse', err, step)
            tb.add_scalar(f'train/dictionary/layer_{layer}/active_atoms_ever', side.width - side.dead[k], step)
    if step == 1 or step % 10 == 0:
        tb.flush()


def max_node_load(deep_counts, shallow_load):
    deep = max(max(left, right) / TOTAL for layer in deep_counts for left, right in layer)
    shallow = max(max(row['load_fraction']) for row in shallow_load.values())
    conditional, visits = max((max(left, right) / (left + right), left + right)
                              for layer in deep_counts for left, right in layer if left + right)
    return max(deep, shallow), conditional, visits


def alarm_conditions(history, step, a0_diff, above01, above03, rolling_active):
    above01 = above01 + 1 if a0_diff is not None and a0_diff > .1 else 0
    above03 = above03 + 1 if a0_diff is not None and a0_diff > .3 else 0
    values = list(history)
    rise = None if len(values) < 400 or step <= WARMUP else (
        math.fsum(values[-200:]) - math.fsum(values[:200])) / 200
    triggered = []
    if rise is not None and rise > .1 and not rolling_active:
        triggered.append(dict(reason='rolling_CE200_rise', delta=rise, stop=False))
    if above01 == 200:
        triggered.append(dict(reason='above_A0_0.1_for_200_updates', delta=a0_diff, stop=False))
    if above03 == 200:
        triggered.append(dict(reason='above_A0_0.3_for_200_updates', delta=a0_diff, stop=True))
    return above01, above03, rise is not None and rise > .1, triggered


def g5_smoke_gate(rows, arm, baseline):
    by_step = {r['step']: r for r in rows}
    complete = sorted(by_step) == list(range(1, 301))
    if not complete:
        return dict(passed=False, reason='incomplete_300_step_smoke', observed_steps=sorted(by_step))
    ce = [by_step[t]['train_ce'] for t in range(1, 301)]
    endpoints = []
    for t in (100, 200, 300):
        value = baseline.get(str(t))
        endpoints.append(dict(step=t, train_ce=ce[t-1], a0_train_ce=value,
                              delta=None if value is None else ce[t-1] - value,
                              passed=value is not None and ce[t-1] <= value + .05))
    smooth = {t: math.fsum(ce[t-50:t]) / 50 for t in range(50, 301)}
    allowed_rebuilds = (100, 250) if arm == 'HD4_B' else ()
    rises, unresolved_rebuilds = [], []
    for t in range(100, 301):
        rise = smooth[t] - smooth[t-50]
        in_grace = any(s < t < s+50 for s in allowed_rebuilds)
        if rise > .05 and not in_grace:
            rises.append(dict(step=t, ce50_rise=rise))
    for t in allowed_rebuilds:
        delta = smooth[t+50] - smooth[t]
        if delta > 0:
            unresolved_rebuilds.append(dict(rebuild_step=t, ce50_delta_after_50=delta))
    bad_grad = [t for t, row in by_step.items() if not math.isfinite(row['grad_norm'])]
    collapse = [dict(step=t, largest_fraction=row['max_node_load'])
                for t, row in by_step.items() if row['max_node_load'] > .9]
    passed = complete and all(e['passed'] for e in endpoints) and not (rises or unresolved_rebuilds or bad_grad or collapse)
    return dict(passed=passed, evaluated_steps=300, comparisons=endpoints,
                rolling_rises=rises, unrecovered_rebuilds=unresolved_rebuilds,
                nonfinite_gradient_steps=bad_grad, collapse_steps=collapse,
                max_node_load=max(row['max_node_load'] for row in rows),
                tokens_per_second_median=float(np.median([row['valid_tokens_per_second'] for row in rows])),
                rolling_scope='50-step trailing means compared 50 updates apart; B grace ends at rebuild+50',
                collapse_scope='Maximum fraction of all assignments at a level or shallow layer; conditional sibling share logged separately')


@torch.no_grad()
def bootstrap_side(model, side, stream, device):
    chunks = [[] for _ in model.deep_blocks]
    for micro, (x, _) in enumerate(stream.calibration_batches()):
        selected = (stream.first + micro * MICRO + np.arange(MICRO)) % 32 < 8
        offset = np.flatnonzero(selected)[:, None] * SEQ + np.arange(0, SEQ, 8)
        if offset.size:
            x = x.to(device)
            with torch.autocast('cuda', torch.bfloat16):
                _, samples = model.forward_features(x, side=side,
                    samples=torch.as_tensor(offset.flatten(), device=device))
            for layer, sample in zip(chunks, samples):
                layer.append(sample)
    return side.bootstrap([torch.cat(layer) for layer in chunks])


@torch.no_grad()
def check_teacher_paths(model, teacher, tree, ev, device):
    x, _, _, _ = ev.batch([0, 1], device)
    i, v = encode(*teacher, x, bf16=True)
    with torch.autocast('cuda', torch.bfloat16):
        model.forward_features(x, teacher_deltas=node_deltas(i, v, tree))
    counts = []
    for block in model.deep_blocks:
        expected = offline_paths(i, v, tree, block.moe.load_bias)
        counts.append(int((block.moe.last_routes == expected).all(1).sum()))
    if any(x != 4096 for x in counts):
        raise RuntimeError(f'{TEACHER_LABEL} same-bias path oracle failed: {counts}')
    return dict(passed=True, positions=4096, per_deep_layer_match=counts, teacher=TEACHER_LABEL)


def is_eval(step, final):
    return step == final or step in EVAL_STEPS or step > 19076 and step % 5000 == 0


def rebuild_due(step):
    return step == 100 or step >= 250 and step % 250 == 0


def run_training(args, cfg, rank, world, device):
    arm, phase = args.arm, args.phase
    smoke = phase == 'smoke'
    out = ROOT / 'runs' / arm / phase
    out.mkdir(parents=True, exist_ok=True)
    cfg_hash = sha(ROOT / 'config.json')
    release_hash = sha(ROOT / 'release.sha256')
    model = initialize(cfg, arm, device, 'tree')
    opt, schedule = build_optimizer(model, cfg)
    side = Side(4, cfg['model']['hidden_size'], device, rank, world) if arm == 'HD4_B' else None
    audit = optimizer_audit(model, opt, side, cfg, arm)
    if rank == 0:
        checks = ROOT / 'checks'
        checks.mkdir(exist_ok=True)
        dump(checks / f'G1_{arm}.json', audit)
    if not audit['passed']:
        raise RuntimeError('G1 optimizer parameter groups do not match A0')
    checkpoint = find_checkpoint(out, rank, device)
    step = above01 = above03 = 0
    history, rebuild = deque(maxlen=400), None
    rolling_active = False
    previous_load = None
    contract = dict(config_sha256=cfg_hash, release_manifest_sha256=release_hash,
                    arm=arm, phase=phase, world=world, architecture=model.parameter_counts())
    if checkpoint:
        z = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
        if z['contract'] != contract or z['step'] != z['data_cursor'] or not z['resumable']:
            raise RuntimeError('Checkpoint training contract or data position differs')
        model.load_state_dict(z['model'])
        opt.load_state_dict(z['optimizer'])
        schedule.load_state_dict(z['scheduler'])
        if side is not None:
            side.restore(z['side'])
        step = z['step']
        above01, above03, rolling_active = z['alarm_state']
        history.extend(z['history'])
        rebuild, previous_load = z['rebuild'], z['previous_load']
        resume_rng = z['rng'][rank]
        del z
    ddp = wrap(model, device)
    if checkpoint:
        restore_rng(resume_rng)
    else:
        lane = rank * (4 // world)
        saved_rng = torch.load(R04 / f'inputs/rng_rank_{lane:05d}.pt', map_location='cpu', weights_only=False)
        cuda = saved_rng['torch_cuda']
        source_cuda = cuda[min(lane, len(cuda) - 1)] if isinstance(cuda, (list, tuple)) else cuda
        restore_rng(dict(**{k: saved_rng[k] for k in ('torch_cpu', 'numpy', 'python')}, torch_cuda=source_cuda))
    if rank == 0:
        reconcile(out, step)
    stream = Stream(cfg, rank, world, step)
    tree, provenance = load_ht_tree(device, verify=rank == 0)
    teacher = None
    if arm == 'HD4_T':
        with torch.random.fork_rng(devices=[device.index]):
            teacher = load_teacher(device)
    ev = FrozenEval()
    tb = SummaryWriter(str(out / 'tensorboard'), purge_step=step + 1) if rank == 0 else None
    if teacher is not None:
        path_error = [None]
        if rank == 0 and not (out / 'path_check.json').exists():
            try:
                dump(out / 'path_check.json', check_teacher_paths(model, teacher, tree, ev, device))
            except (RuntimeError, ValueError, OSError) as exc:
                path_error[0] = str(exc)
        dist.broadcast_object_list(path_error, src=0, device=device)
        if path_error[0]:
            raise RuntimeError(path_error[0])
    if side is not None and not side.ready:
        initial = bootstrap_side(model, side, Stream(cfg, rank, world), device)
        if rank == 0:
            dump(out / 'tree_000000.json', dict(step=0, layers=initial, bootstrap_positions=8192))
    if rank == 0:
        dump(out / 'startup.json', dict(arm=arm, phase=phase, job=args.job, attempt=args.attempt,
            started_at_utc=utc(), start_step=step, resume_checkpoint=checkpoint, model=model.parameter_counts(),
            release_manifest_sha256=release_hash, variant=ROOT.name,
            **topology_contract(cfg, world), warmup_steps=WARMUP, max_steps=cfg['max_steps'],
            stop_after_updates=300 if smoke else cfg['max_steps'],
            schedule_horizon_tokens=cfg['schedule_horizon_tokens'], effective_target_tokens=cfg['target_tokens'],
            shallow_layers=list(range(model.deep_start)), deep_layers=list(range(model.deep_start, len(model.blocks))),
            auxiliary_balance_loss='NONE, A0 sign bias only', **provenance))
    dist.barrier()
    reference = json.loads((ROOT / 'references/A0_train_ce.json').read_text())
    final = 300 if smoke else cfg['max_steps']
    last_eval = max([int(p.stem.split('_')[1]) for p in out.glob('eval_*.json')] or [0])
    state = lambda: dict(step=step, data_cursor=step, contract=contract, history=list(history),
                         alarm_state=[above01, above03, rolling_active],
                         rebuild=rebuild, previous_load=previous_load)
    if step and is_eval(step, final) and step > last_eval:
        evaluate_boundary(model, side, tree, ev, step, out, device, rank, world, tb,
                          rebuild, previous_load, last_eval, teacher, smoke)
        last_eval = step
    while step < final:
        stopping = torch.tensor(int((out / 'STOP').exists()) if rank == 0 else 0, device=device)
        dist.broadcast(stopping, src=0)
        if int(stopping):
            break
        t = step + 1
        batches, ids = stream.batches()
        observer = GateObserver(len(model.deep_blocks), device) if side is not None and t % 50 == 0 else None
        torch.cuda.synchronize()
        begin = time.monotonic()
        try:
            row = engine_step(model, ddp, opt, schedule, cfg, batches, world, device, side=side, teacher=teacher,
                              tree=tree, step=t, seq_offset=stream.first, observer=observer)
        except FloatingPointError as exc:
            forensic = save_checkpoint(out, arm, phase, model, opt, schedule, side, world, rank, state(), forensic=True)
            if rank == 0:
                reason = dict(step=t, last_completed_step=step, reason=str(exc), checkpoint=str(forensic), stop=True, utc=utc())
                append_json(out / 'alerts.jsonl', reason)
                dump(out / 'halted.json', reason)
                if smoke:
                    dump(out / 'smoke_gate.json', dict(passed=False, **reason))
            raise
        torch.cuda.synchronize()
        seconds = float(reduce(torch.tensor(time.monotonic() - begin, device=device), op=dist.ReduceOp.MAX))
        if observer is not None:
            diag = observer.finalize(side, row['gate_beta'], t, rank, world)
            if not diag['unit_forward_exact']:
                raise RuntimeError('HA5-B gate unexpectedly altered forward weights')
            if rank == 0:
                dump(out / f'gate_{t:06d}.json', diag)
        step = t
        previous_load = row['deep_counts']
        ce = row['train_ce']
        history.append(ce)
        a0 = reference.get(str(step))
        delta = None if a0 is None else ce - a0
        above01, above03, rolling_active, alarms = alarm_conditions(history, step, delta, above01, above03, rolling_active)
        counts = row['deep_counts']
        max_load, max_conditional, conditional_visits = max_node_load(counts, row['shallow_load'])
        row.update(step=step, optimizer_step=step, tokens=step * TOTAL, step_tokens=TOTAL, utc=utc(),
                   job=args.job, attempt=args.attempt, step_seconds=seconds, valid_tokens_per_second=TOTAL / seconds,
                   a0_ce=a0, delta_a0=delta, node_bias=model.load_biases().cpu().tolist(),
                   dictionary_loss=None if side is None else float(np.mean(side.error)), gate_tau=gate_tau(side),
                   max_node_load=max_load, max_conditional_sibling_fraction=max_conditional,
                   max_conditional_sibling_visits=conditional_visits, alarms=alarms if not smoke else [])
        if rank == 0:
            append_json(out / 'metrics.jsonl', row)
            write_tb(tb, row, model, side)
            print(f'STEP {step} CE {ce:.7f} grad {row["grad_norm"]:.7f} tokens/s {TOTAL / seconds:.1f}', flush=True)
        if side is not None and step >= 150 and rebuild_due(step - 50) and rank == 0:
            values = list(history)
            pre, post = math.fsum(values[-100:-50]) / 50, math.fsum(values[-50:]) / 50
            dump(out / f'tree_ce_after_{step - 50:06d}.json',
                 dict(rebuild_step=step - 50, observed_at_step=step, before_ce50=pre, after_ce50=post,
                      after_minus_before=post-pre))
        if side is not None and rebuild_due(step):
            old = side.route_snapshot()
            receipts = side.rebuild(step, capped=step >= 500)
            if step == 100:
                calibration = Stream(cfg, rank, world, step - 1)
                temp = calibrate_gate(model, side, calibration.calibration_batches(), device, rank, world, step)
                if rank == 0:
                    dump(out / 'gate_temperature.json', temp)
            flips = measure_rebuild_flip(model, side, old, ev, 32, device, rank, world)
            rebuild = dict(step=step, layers=receipts, before_after_path_flip=flips, probe_positions=65536)
            if rank == 0:
                dump(out / f'tree_{step:06d}.json', rebuild)
                for k, receipt in enumerate(receipts):
                    for depth, movement in enumerate(receipt['movement'] or [], 1):
                        tb.add_scalar(f'train/dictionary/layer_{model.deep_start + k}/move_{depth}', movement, step)
        due = is_eval(step, final)
        checkpoint_due = due or step % 500 == 0 or (alarms and not smoke)
        if checkpoint_due:
            checkpoint_written = save_checkpoint(out, arm, phase, model, opt, schedule, side, world, rank,
                                                 state(), milestone=due)
        if alarms and not smoke:
            if rank == 0:
                for alarm in alarms:
                    append_json(out / 'alerts.jsonl', dict(step=step, utc=utc(), checkpoint=str(checkpoint_written), **alarm))
            if any(alarm['stop'] for alarm in alarms):
                if rank == 0:
                    dump(out / 'halted.json', dict(step=step, alarms=alarms, checkpoint=str(checkpoint_written), utc=utc()))
                break
        if due:
            evaluate_boundary(model, side, tree, ev, step, out, device, rank, world, tb, rebuild,
                              counts, last_eval, teacher, smoke)
            last_eval = step
    if rank == 0 and step == final:
        if smoke:
            rows = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
            g5 = g5_smoke_gate(rows, arm, reference)
            dump(out / 'smoke_gate.json', dict(**g5, arm=arm, job=args.job, world=world, utc=utc()))
            if g5['passed']:
                dump(out / 'completion.json', dict(arm=arm, phase=phase, passed=True, step=step, tokens=step * TOTAL, utc=utc()))
        else:
            dump(out / 'completion.json', dict(arm=arm, phase=phase, step=step, tokens=step * TOTAL, utc=utc()))
    if tb:
        tb.close()
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['HD4_T', 'HD4_B'])
    parser.add_argument('phase', choices=['topology_check', 'native_check', 'smoke', 'formal'])
    parser.add_argument('--job', required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'config.json').read_text())
    rank, world, device = setup()
    try:
        expected_world = 4 if args.arm == 'HD4_T' else 2
        if world != expected_world or cfg['micro_batch_size'] != MICRO:
            raise RuntimeError('HD4 physical topology or A0 microbatch shape differs from its protocol')
        if not torch.cuda.get_device_name(device).startswith('NVIDIA H100') or 'MIG' in torch.cuda.get_device_name(device):
            raise RuntimeError('HD4 requires full H100 target GPUs')
        if sha(cfg['data_manifest_path']) != cfg['data_manifest_sha256']:
            raise RuntimeError('Frozen DCLM manifest hash mismatch')
        if args.phase in ('topology_check', 'native_check'):
            run_checks(args, cfg, rank, world, device)
        else:
            run_training(args, cfg, rank, world, device)
    except Exception as exc:
        if rank == 0 and args.phase == 'smoke':
            gate = ROOT / 'runs' / args.arm / 'smoke' / 'smoke_gate.json'
            if not gate.exists():
                dump(gate, dict(passed=False, arm=args.arm, job=args.job, world=world, utc=utc(),
                                reason=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
