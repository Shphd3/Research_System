"""Measure transfer between home and guest updates to the V7 expert W2 bank."""

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bank_ops
import bias_causality as bc
from evaluate_history import save_json, trace_forward
from home_replay import make_rules, save_npz
import route


CURSOR = 3353600
PAIRS, ROWS, MICRO = 8, 128, 8
ARM_READS = {
    'raw': ('parent', 'parent'),
    'zero': ('zero', 'zero'),
    'shared': ('joint', 'joint'),
    'home': ('home', 'home'),
    'guest': ('guest', 'guest'),
    'private': ('home', 'guest'),
    'to_guest': ('home', 'joint'),
    'to_home': ('joint', 'guest'),
    'boost': ('boost', 'boost'),
    'twice': ('twice', 'twice'),
}


@contextmanager
def source_training(model):
    ffn = model.ffn
    training = model.training
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    model.zero_grad(set_to_none=True)
    model.train()
    try:
        yield
    finally:
        with torch.no_grad():
            ffn.expert_bias.copy_(bias)
            ffn.usage_ema.copy_(usage)
        model.zero_grad(set_to_none=True)
        model.train(training)


@torch.no_grad()
def accumulate_roles(home, guest, active, home_at_step, grad):
    is_home = home_at_step.index_select(0, active)
    values = grad.float()
    home.index_add_(0, active[is_home], values[is_home])
    guest.index_add_(0, active[~is_home], values[~is_home])


def source_gradients(model, rows, home_table):
    w2 = model.ffn.w2
    home, guest = torch.zeros_like(w2), torch.zeros_like(w2)
    calls = [0] * model.n_loops
    backward_calls = calls.copy()
    original = bank_ops.ExpertBank.for_loop

    def observe(bank, step, counts):
        offsets, weights = original(bank, step, counts)
        active = (counts > 0).nonzero(as_tuple=True)[0]
        calls[step] += 1

        def capture(grad):
            backward_calls[step] += 1
            accumulate_roles(home, guest, active, home_table[step], grad)

        weights[2].register_hook(capture)
        return offsets, weights

    losses = []
    expected = [ROWS // MICRO] * model.n_loops
    with source_training(model), patch.object(bank_ops.ExpertBank, 'for_loop', observe):
        for ids in rows.split(MICRO):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(ids, targets=ids)[0]
            (loss / (ROWS // MICRO)).backward()
            losses.append(loss.detach().float())
        bc.require(calls == backward_calls == expected, 'Wrong number of W2 forwards or gradient hooks per loop')
        full_norm = float(torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm())
        bc.require(np.isfinite(full_norm) and full_norm < 1., 'Full model gradient is non-finite or would be clipped')
        joint = w2.grad.detach()
        relative_error = float((home + guest - joint).norm() / joint.norm())
        bc.require(np.isfinite(relative_error) and relative_error < 2e-6, 'Home plus guest does not reconstruct W2 gradient')
        loss = float(torch.stack(losses).mean())
        bc.require(np.isfinite(loss), 'Non-finite source loss')

    h, g = home.flatten(1), guest.flatten(1)
    geometry = dict(home_grad_norm=h.norm(dim=1).cpu().numpy(), guest_grad_norm=g.norm(dim=1).cpu().numpy(),
                    home_guest_grad_dot=(h * g).sum(dim=1).cpu().numpy())
    return home, guest, joint, geometry, dict(loss=loss, full_grad_norm=full_norm,
                                              w2_relative_error=relative_error, calls_by_loop=calls)


@torch.no_grad()
def muon_step(weight, momentum, grad, updater, hyper, lr):
    temp = nn.Parameter(weight.detach().clone())
    muon = updater([temp], **hyper)
    muon.bufs[0].copy_(momentum)
    temp.grad = grad
    muon.step(lr)
    return temp.detach().to(torch.bfloat16)


class EvaluationBank:
    def __init__(self, w1, w3, home_weight, guest_weight, home_table):
        self.w1, self.w3 = w1, w3
        self.home_weight, self.guest_weight = home_weight, guest_weight
        self.home_table = home_table

    def for_loop(self, step, counts):
        w2 = self.home_weight
        if w2 is not self.guest_weight:
            w2 = torch.where(self.home_table[step, :, None, None], w2, self.guest_weight)
        return counts.cumsum(0, dtype=torch.int32), (self.w1, self.w3, w2)

    def inject(self, _ffn, args, kwargs):
        return args, {**kwargs, 'bank': self}


@torch.inference_mode()
def evaluate_pair(model, ids, home_table, w1, w3, weights):
    model.eval()
    ffn = model.ffn
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    banks = {name: EvaluationBank(w1, w3, weights[h], weights[g], home_table)
             for name, (h, g) in ARM_READS.items()}
    losses = {name: [] for name in ARM_READS}
    traces = []

    def loss_rows(logits, tokens):
        return torch.stack([F.cross_entropy(row[:-1].float(), target[1:], reduction='none')
                            for row, target in zip(logits, tokens, strict=True)]).cpu().numpy()

    for i, tokens in enumerate(ids.split(MICRO)):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            (raw, _), selected = trace_forward(model, tokens, ffn.E, model.n_loops)
            if i == 0:
                with ffn.register_forward_pre_hook(banks['raw'].inject, with_kwargs=True):
                    identity, _ = model(tokens)
                bc.require(torch.equal(identity, raw), 'Parent W2 override changed raw logits')
                del identity
        traces.append(selected.to(torch.int16).cpu().numpy())
        losses['raw'].append(loss_rows(raw, tokens))
        del raw, selected
        for name in ARM_READS:
            if name == 'raw':
                continue
            with (ffn.register_forward_pre_hook(banks[name].inject, with_kwargs=True),
                  torch.autocast('cuda', dtype=torch.bfloat16)):
                logits, _ = model(tokens)
            losses[name].append(loss_rows(logits, tokens))
            del logits
    bc.require(torch.equal(bias, ffn.expert_bias) and torch.equal(usage, ffn.usage_ema), 'Evaluation changed routing buffers')
    arrays = {f'{name}_ce': np.concatenate(rows) for name, rows in losses.items()}
    bc.require(all(value.shape == (ROWS, bc.SEQ - 1) and np.isfinite(value).all() for value in arrays.values()),
               'Invalid receiver losses')
    return dict(arrays, raw_top3=np.concatenate(traces))


def load_train_rows(path, permutation):
    flat = np.memmap(path, mode='r', dtype=np.uint16)
    n_rows = len(flat) // bc.SEQ
    data = flat[:n_rows * bc.SEQ].reshape(n_rows, bc.SEQ)
    bc.require(permutation.shape == (n_rows,), 'Sampler permutation must match the number of complete training rows')
    return data


def batch_hashes(rows):
    return [hashlib.sha256(rows[i:i + MICRO].astype('<u2', copy=False).tobytes()).hexdigest()
            for i in range(0, len(rows), MICRO)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'rules', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--start-pair', type=int, choices=range(PAIRS), default=0)
    parser.add_argument('--pairs', type=int, choices=range(1, PAIRS + 1), default=PAIRS)
    args = parser.parse_args(argv)
    stop = args.start_pair + args.pairs
    if stop > PAIRS:
        parser.error('Requested pairs exceed the fixed eight-pair sample')
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    with np.load(args.rules, allow_pickle=False) as rules:
        counts = rules['counts']
        bc.require(counts.shape == (bc.LOOPS, bc.EXPERTS) and counts.dtype.kind == 'i' and (counts >= 0).all(),
                   'Invalid home history counts')
        home_table = make_rules(counts)['home']
        bc.require(np.array_equal(home_table, rules['home']), 'Home rule differs from history counts')
    args.output.mkdir(parents=True, exist_ok=False)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    model, cfg, _ = bc.load_model(args.parent)
    import runner
    import train_d3_v6_ceiling as source

    route.attach(model, 'defer_compact')
    ffn = model.ffn
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    index, = (i for i, parameter in enumerate(muon.params) if parameter is ffn.w2)
    updater, hyper = type(muon), dict(lr_mult=muon.lr_mult, momentum=muon.momentum, wd=muon.wd)
    del adam, muon
    saved = runner.load_checkpoint(args.parent)
    sampler = saved['sampler']
    bc.require(sampler['cursor'] == CURSOR, 'Unexpected parent sampler')
    data_path = args.data / 'train.bin'
    data = load_train_rows(data_path, sampler['permutation'])
    count = PAIRS * 2 * ROWS
    rows = sampler['permutation'][CURSOR:CURSOR + count].cpu().numpy().copy()
    momentum = saved['arms']['base']['muon'][index]
    bc.require(momentum.shape == ffn.w2.shape, 'Saved W2 Muon buffer has the wrong shape')
    momentum = momentum.to(ffn.w2.device)
    del saved, sampler
    bc.require(rows.size == count and np.unique(rows).size == count and ((0 <= rows) & (rows < len(data))).all(),
               'Invalid fixed sample row indices')
    rows = rows.reshape(PAIRS, 2, ROWS)
    lr = runner.learning_rate(cfg, bc.PARENT_STEP + 1)
    with torch.no_grad():
        w1, w3, parent = (p.detach().to(torch.bfloat16) for p in (ffn.w1, ffn.w3, ffn.w2))
        zero = muon_step(ffn.w2, momentum, torch.zeros_like(ffn.w2), updater, hyper, lr)
    home_table = torch.as_tensor(home_table, device=ffn.w2.device)
    receipts = []
    for i in range(args.start_pair, stop):
        pair_started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        a_rows, b_rows = rows[i]
        a, b = data[a_rows], data[b_rows]
        a_ids, b_ids = (torch.from_numpy(tokens.astype(np.int64)).to(ffn.w2.device) for tokens in (a, b))
        with torch.random.fork_rng(devices=[ffn.w2.device.index]):
            h, g, joint, geometry, stats = source_gradients(model, a_ids, home_table)
        weights = dict(parent=parent, zero=zero)
        for name, grad in (('home', h), ('guest', g), ('joint', joint)):
            weights[name] = muon_step(ffn.w2, momentum, grad, updater, hyper, lr)
        weights['boost'] = muon_step(ffn.w2, momentum, h + 2 * g, updater, hyper, lr)
        weights['twice'] = muon_step(ffn.w2, momentum, 2 * joint, updater, hyper, lr)
        del h, g, joint, grad, a_ids
        arrays = evaluate_pair(model, b_ids, home_table, w1, w3, weights)
        del weights, b_ids
        path = args.output / f'pair_{i:02d}.npz'
        save_npz(path, ids=b, source_rows=a_rows, receiver_rows=b_rows, **geometry, **arrays)
        receipts.append(dict(pair=i, complete=True, file=path.name, sha256=bc.digest(path),
                             source_rows=a_rows.tolist(), receiver_rows=b_rows.tolist(),
                             source_microbatch_sha256=batch_hashes(a), receiver_microbatch_sha256=batch_hashes(b),
                             seconds=perf_counter() - pair_started, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                             **stats))
        print(f'Completed {path.name}', flush=True)
    save_json(args.output / 'done.json', dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha,
              rules=str(args.rules.resolve()), rules_sha256=bc.digest(args.rules), data=str(data_path.resolve()),
              parent_step=bc.PARENT_STEP, update_step=bc.PARENT_STEP + 1, learning_rate=lr, muon=hyper,
              w2_muon_index=index, sampler_cursor=CURSOR, microbatch_rows=MICRO, arm_reads=ARM_READS,
              pairs=receipts, seconds=perf_counter() - started))


if __name__ == '__main__':
    main()
