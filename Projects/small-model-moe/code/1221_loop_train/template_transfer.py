"""Replay the component of a V7 W2 update along its mean routed activation."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bank_ops
import bias_causality as bc
from evaluate_history import save_json
import frequency_parts as frequency
from home_replay import make_rules, save_npz
import role_transfer as rt
import route


PAIRS = 16
ARMS = ('raw', 'zero', 'shared', 'residual', 'template', 'wrong', 'norm', 'constant')


@contextmanager
def capture_activations(ffn, loops):
    """Capture the real W2 input before the H100 adapter pads expert groups."""
    import h100_progress

    weight = ffn.w2
    sums = weight.new_zeros(weight.shape[:2])
    hits = torch.zeros(weight.shape[0], device=weight.device, dtype=torch.int64)
    calls = [0] * loops
    pending = None
    original_bank = bank_ops.ExpertBank.for_loop
    original_mm = h100_progress.grouped_mm

    def observe_bank(bank, step, counts):
        nonlocal pending
        bc.require(pending is None, 'Previous loop did not consume its compact W2')
        offsets, weights = original_bank(bank, step, counts)
        active = counts.nonzero(as_tuple=True)[0]
        pending = step, active, counts.index_select(0, active), weights[2]
        return offsets, weights

    def observe_mm(x, w, *, offs):
        nonlocal pending
        bc.require(int(offs[-1]) == x.shape[0], 'GroupedMM offsets do not match unpadded input rows')
        if pending is not None and w is pending[3]:
            step, active, counts, _ = pending
            pending = None
            bc.require(x.ndim == 2 and x.shape[1] == sums.shape[1], 'Unexpected routed W2 activation shape')
            with torch.no_grad():
                experts = active.repeat_interleave(counts, output_size=x.shape[0])
                sums.index_add_(0, experts, x.detach().float())
                hits.index_add_(0, active, counts)
            calls[step] += 1
        return original_mm(x, w, offs=offs)

    with (patch.object(bank_ops.ExpertBank, 'for_loop', observe_bank),
          patch.object(h100_progress, 'grouped_mm', observe_mm)):
        yield sums, hits, calls
        bc.require(pending is None, 'Final loop did not consume its compact W2')


@torch.no_grad()
def muon_fp32(weight, momentum, grad, updater, hyper, lr):
    temp = nn.Parameter(weight.detach().clone())
    muon = updater([temp], **hyper)
    muon.bufs[0].copy_(momentum)
    temp.grad = grad
    muon.step(lr)
    return temp.detach()


def unit_direction(mean):
    length = mean.norm(dim=1, keepdim=True)
    return mean / torch.where(length == 0, 1., length)


def project(delta, direction):
    return direction.unsqueeze(2) * torch.bmm(direction.unsqueeze(1), delta)


@torch.no_grad()
def weight_arms(parent, zero, shared, mean):
    with torch.autocast(parent.device.type, enabled=False):
        delta = shared - zero
        projected = project(delta, unit_direction(mean))
        residual = delta - projected
        delta_norm = torch.linalg.vector_norm(delta, dim=(1, 2))
        projected_norm = torch.linalg.vector_norm(projected, dim=(1, 2))
        scale = torch.linalg.vector_norm(residual, dim=(1, 2)) / delta_norm.clamp_min(1e-30)
        weights = {
            'raw': parent.to(torch.bfloat16),
            'zero': zero.to(torch.bfloat16),
            'shared': shared.to(torch.bfloat16),
            'residual': (shared - projected).to(torch.bfloat16),
            'template': (zero + projected).to(torch.bfloat16),
            'wrong': (shared - project(delta, unit_direction(mean.roll(1, dims=1)))).to(torch.bfloat16),
            'norm': (zero + delta * scale[:, None, None]).to(torch.bfloat16),
            'constant': (shared - delta.mean(dim=1, keepdim=True)).to(torch.bfloat16),
        }
    return weights, dict(delta_norm=delta_norm.cpu().numpy(), projected_norm=projected_norm.cpu().numpy())


def loss_parts(logits, ids, groups):
    rows = []
    for row, tokens in zip(logits, ids, strict=True):
        scores, target = row[:-1].float(), tokens[1:]
        ce = F.cross_entropy(scores, target, reduction='none')
        group, within = frequency.decompose(scores, target, groups)
        group, within = group.reshape_as(ce), within.reshape_as(ce)
        frequency.check_torch_sum(ce, group, within)
        rows.append(torch.stack((ce, group, within)))
    values = torch.stack(rows, dim=1).cpu().numpy()
    bc.require(np.isfinite(values).all(), 'Non-finite receiver loss')
    return values


@torch.inference_mode()
def evaluate(model, ids, home_table, weights, groups):
    model.eval()
    ffn = model.ffn
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    w1, w3 = ffn.w1.to(torch.bfloat16), ffn.w3.to(torch.bfloat16)
    arrays = {}
    for name in ARMS:
        bank = rt.EvaluationBank(w1, w3, weights[name], weights[name], home_table)
        batches = []
        for tokens in ids.split(rt.MICRO):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if name == 'raw':
                    logits, _ = model(tokens)
                else:
                    with ffn.register_forward_pre_hook(bank.inject, with_kwargs=True):
                        logits, _ = model(tokens)
            batches.append(loss_parts(logits, tokens, groups))
            del logits
        losses = np.concatenate(batches, axis=1)
        bc.require(losses.shape == (len(frequency.PARTS), rt.ROWS, bc.SEQ - 1), 'Invalid receiver loss layout')
        arrays.update({f'{name}_{key}': value for key, value in zip(frequency.PARTS, losses, strict=True)})
    bc.require(torch.equal(bias, ffn.expert_bias) and torch.equal(usage, ffn.usage_ema),
               'Evaluation changed routing buffers')
    return arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'rules', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--start-pair', type=int, choices=range(PAIRS), default=0)
    parser.add_argument('--pairs', type=int, choices=range(1, PAIRS + 1), default=rt.PAIRS)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    stop = args.start_pair + args.pairs
    if stop > PAIRS:
        parser.error('Requested pairs exceed the fixed sixteen-pair sample')
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    bc.require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    with np.load(args.rules, allow_pickle=False) as rules:
        counts = rules['counts']
        bc.require(counts.shape == (bc.LOOPS, bc.EXPERTS) and counts.dtype.kind == 'i' and (counts >= 0).all(),
                   'Invalid home history counts')
        home = make_rules(counts)['home']
        bc.require(np.array_equal(home, rules['home']), 'Home rule differs from history counts')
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
    weight = ffn.w2
    home_table = torch.as_tensor(home, device=weight.device)
    adam, muon = source.build_opt_v5(model, cfg, cfg['lr'])
    index, = (i for i, parameter in enumerate(muon.params) if parameter is weight)
    updater, hyper = type(muon), dict(lr_mult=muon.lr_mult, momentum=muon.momentum, wd=muon.wd)
    del adam, muon

    saved = runner.load_checkpoint(args.parent)
    sampler = saved['sampler']
    bc.require(sampler['cursor'] == rt.CURSOR, 'Unexpected parent sampler')
    data_path, bucket_path = (args.data / name for name in ('train.bin', 'tok_bucket.npy'))
    data = rt.load_train_rows(data_path, sampler['permutation'])
    size = PAIRS * 2 * rt.ROWS
    rows = sampler['permutation'][rt.CURSOR:rt.CURSOR + size].cpu().numpy().copy()
    bc.require(rows.size == size and np.unique(rows).size == size and ((0 <= rows) & (rows < len(data))).all(),
               'Invalid fixed sample row indices')
    rows = rows.reshape(PAIRS, 2, rt.ROWS)
    momentum = saved['arms']['base']['muon'][index]
    bc.require(momentum.shape == weight.shape, 'Saved W2 Muon buffer has the wrong shape')
    momentum = momentum.to(weight.device)
    bucket_sha = bc.digest(bucket_path)
    bc.require(bucket_sha == saved['config']['data_sha256']['tok_bucket.npy'], 'Frequency buckets differ from parent')
    del sampler, saved
    buckets = np.load(bucket_path, allow_pickle=False)
    bc.require(buckets.shape == (cfg['vocab'],) and buckets.dtype.kind in 'iu', 'Invalid vocabulary bucket layout')
    groups = frequency.prepare_groups(buckets, weight.device)
    lr = runner.learning_rate(cfg, bc.PARENT_STEP + 1)
    zero = muon_fp32(weight, momentum, torch.zeros_like(weight), updater, hyper, lr)

    receipts = []
    for i in range(args.start_pair, stop):
        pair_started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        a_rows, b_rows = rows[i]
        a, b = data[a_rows], data[b_rows]
        a_ids, b_ids = (torch.from_numpy(tokens.astype(np.int64)).to(weight.device) for tokens in (a, b))
        with (torch.random.fork_rng(devices=[weight.device.index]),
              capture_activations(ffn, model.n_loops) as (sums, hits, calls)):
            h, g, joint, geometry, stats = rt.source_gradients(model, a_ids, home_table)
        del h, g, a_ids
        expected = rt.ROWS * bc.SEQ * ffn.k * model.n_loops
        bc.require(calls == [rt.ROWS // rt.MICRO] * model.n_loops and int(hits.sum()) == expected,
                   'Incomplete routed activation capture')
        mean = sums / hits.clamp_min(1).unsqueeze(1)
        bc.require(bool(mean.isfinite().all()), 'Non-finite expert mean activation')
        shared = muon_fp32(weight, momentum, joint, updater, hyper, lr)
        weights, norms = weight_arms(weight.detach(), zero, shared, mean)
        del shared, joint, sums
        arrays = evaluate(model, b_ids, home_table, weights, groups)
        del weights, b_ids
        path = args.output / f'pair_{i:02d}.npz'
        save_npz(path, ids=b, source_rows=a_rows, receiver_rows=b_rows, mu=mean.cpu().numpy(),
                 expert_counts=hits.cpu().numpy(), **geometry, **norms, **arrays)
        receipts.append(dict(pair=i, complete=True, file=path.name, sha256=bc.digest(path),
                             source_rows=a_rows.tolist(), receiver_rows=b_rows.tolist(),
                             source_microbatch_sha256=rt.batch_hashes(a), receiver_microbatch_sha256=rt.batch_hashes(b),
                             activation_calls_by_loop=calls, seconds=perf_counter() - pair_started,
                             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), **stats))
        print(f'Completed {path.name}', flush=True)
    save_json(args.output / 'done.json', dict(command=[sys.executable, sys.argv[0], *argv],
              parent=str(args.parent.resolve()), parent_sha256=parent_sha, rules=str(args.rules.resolve()),
              rules_sha256=bc.digest(args.rules), data=str(data_path.resolve()),
              frequency_parts=frequency.rule_metadata(bucket_sha), parent_step=bc.PARENT_STEP,
              update_step=bc.PARENT_STEP + 1, learning_rate=lr, muon=hyper, w2_muon_index=index,
              sampler_cursor=rt.CURSOR, microbatch_rows=rt.MICRO, arms=ARMS, start_pair=args.start_pair,
              requested_pairs=args.pairs, pairs=receipts, seconds=perf_counter() - started))


if __name__ == '__main__':
    main()
