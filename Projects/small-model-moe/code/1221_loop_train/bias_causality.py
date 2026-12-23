"""Audit suffix effects through native V7 load-balancing bias."""

import argparse
from dataclasses import dataclass, replace
import faulthandler
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_history import (BATCH, EXPERTS, LOOPS, PARENT_STEP, SEQ, digest,
                              require, save_json, trace_forward)


PARENT_SHA = '9e62971dff4ba6395ac9497904caa7674265371673aab3ec70d735bc37c16c28'
PREFIX = 512
PAIRS = 4


@dataclass
class Trace:
    logits: torch.Tensor
    top3: torch.Tensor
    ce: torch.Tensor
    bias: torch.Tensor
    buffers: dict

    def prefix_copy(self, prefix):
        return replace(self, logits=self.logits[:, :prefix].clone(), top3=self.top3[:, :prefix].clone())


@torch.inference_mode()
def forward(model, ids, prefix, *, training, forced=None, keep_full=False):
    ffn = model.ffn
    bias, usage = ffn.expert_bias, ffn.usage_ema
    initial, initial_usage = bias.clone(), usage.clone()
    was_training = model.training
    before, incoming = [], []

    def capture(module, _args, kwargs):
        step = kwargs['step_idx']
        require(step == len(before), 'Unexpected FFN loop order')
        incoming.append(module.expert_bias.clone())
        if forced is not None:
            module.expert_bias.copy_(forced[step])
        before.append(module.expert_bias.clone())

    devices = [ids.device.index] if ids.is_cuda else []
    try:
        model.train(training)
        with torch.random.fork_rng(devices=devices):
            with ffn.register_forward_pre_hook(capture, with_kwargs=True):
                with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
                    (logits, _), top3 = trace_forward(model, ids, ffn.E, model.n_loops)
        used = torch.stack(before)
        after = torch.stack([*incoming[1:], bias])
        buffers = dict(training=training, bias_updated_by_loop=(after != used).any(dim=-1).tolist(),
                       final_bias_changed=not torch.equal(bias, initial),
                       final_usage_changed=not torch.equal(usage, initial_usage))
    finally:
        bias.copy_(initial)
        usage.copy_(initial_usage)
        model.train(was_training)

    ce = torch.stack([F.cross_entropy(scores[:prefix - 1].float(), tokens[1:prefix], reduction='none')
                      for scores, tokens in zip(logits, ids, strict=True)])
    result = Trace(logits, top3, ce, used, buffers)
    return result if keep_full else result.prefix_copy(prefix)


def first_changed(counts):
    return next((step for step, count in enumerate(counts) if count), None)


def compare(lhs, rhs, changed_row=None):
    set_counts = (lhs.top3.sort(dim=-1).values != rhs.top3.sort(dim=-1).values).any(dim=-1).sum(dim=1)
    top1_counts = (lhs.top3[..., 0] != rhs.top3[..., 0]).sum(dim=1)
    ce = lhs.ce.double() - rhs.ce.double()
    positions = lhs.top3.shape[1]
    rows = []
    for i, (a, b) in enumerate(zip(lhs.logits, rhs.logits, strict=True)):
        changed, maxes = [], []
        for x, y in zip(a.split(64), b.split(64), strict=True):
            changed.append((x != y).any(dim=-1).sum())
            maxes.append((x.float() - y.float()).abs().amax())
        sets, firsts = set_counts[i].tolist(), top1_counts[i].tolist()
        rows.append(dict(row=i, prefix_positions=positions, ce_targets=ce.shape[1],
                         top3_set_changed=sets, top1_changed=firsts,
                         first_top3_set_changed_loop=first_changed(sets), first_top1_changed_loop=first_changed(firsts),
                         first_routing_changed_loop=first_changed([s + f for s, f in zip(sets, firsts, strict=True)]),
                         logits_changed_positions=int(torch.stack(changed).sum()),
                         logits_max_abs_diff=float(torch.stack(maxes).max()),
                         ce_delta_sum=float(ce[i].sum()), ce_abs_delta_sum=float(ce[i].abs().sum())))

    def summarize(group):
        return dict(rows=len(group), prefix_positions=sum(r['prefix_positions'] for r in group),
                    ce_targets=sum(r['ce_targets'] for r in group),
                    top3_set_changed=[sum(r['top3_set_changed'][t] for r in group) for t in range(lhs.bias.shape[0])],
                    top1_changed=[sum(r['top1_changed'][t] for r in group) for t in range(lhs.bias.shape[0])],
                    logits_changed_positions=sum(r['logits_changed_positions'] for r in group),
                    logits_max_abs_diff=max(r['logits_max_abs_diff'] for r in group),
                    ce_delta_sum=sum(r['ce_delta_sum'] for r in group),
                    ce_abs_delta_sum=sum(r['ce_abs_delta_sum'] for r in group))

    bias_max = (lhs.bias.double() - rhs.bias.double()).abs().amax(dim=-1).tolist()
    groups = {'all': summarize(rows)} if changed_row is None else {
        'changed_row': summarize([rows[changed_row]]),
        'other_rows': summarize([r for r in rows if r['row'] != changed_row])}
    return dict(rows=rows, groups=groups, bias_max_abs_diff_by_loop=bias_max,
                first_bias_changed_loop=first_changed(bias_max))


def prefix_matches(comparison):
    return all(row['logits_changed_positions'] == 0 and row['ce_abs_delta_sum'] == 0
               and row['first_routing_changed_loop'] is None for row in comparison['rows'])


def audit_batch(model, ids, donor, prefix):
    evidence, runs = {}, {}
    failures = []
    fixed = model.ffn.expert_bias.clone().expand(model.n_loops, -1)

    def run(name, tokens, training, forced=None, keep_full=False):
        trace = forward(model, tokens, prefix, training=training, forced=forced, keep_full=keep_full)
        evidence[name + '_bias'] = trace.bias.cpu().numpy()
        evidence[name + '_top3'] = trace.top3[:, :prefix].to(torch.int16).cpu().numpy()
        runs[name] = trace.buffers
        updated = any(trace.buffers['bias_updated_by_loop'])
        if training and not updated:
            failures.append(name + '_bias_never_updated')
        if not training and (updated or trace.buffers['final_usage_changed']):
            failures.append(name + '_eval_buffers_changed')
        return trace

    def check(name, result):
        if not prefix_matches(result) or result['first_bias_changed_loop'] is not None:
            failures.append(name)

    train_full = run('original_train', ids, True, keep_full=True)
    evaluation = run('original_eval', ids, False)
    frozen = run('original_fixed', ids, True, fixed)
    replay_full = run('original_replay', ids, True, train_full.bias, keep_full=True)
    replay_exact = dict(logits=torch.equal(replay_full.logits, train_full.logits),
                        top3=torch.equal(replay_full.top3, train_full.top3),
                        bias=torch.equal(replay_full.bias, train_full.bias))
    if not all(replay_exact.values()):
        failures.append('original_self_replay')
    train = train_full.prefix_copy(prefix)
    baseline = dict(train_vs_eval=compare(train, evaluation), fixed_vs_eval=compare(frozen, evaluation),
                    replay_vs_train=compare(replay_full.prefix_copy(prefix), train))
    del train_full, replay_full
    check('original_fixed_vs_eval', baseline['fixed_vs_eval'])

    interventions = []
    for row in range(len(ids)):
        edited = ids.clone()
        edited[row, prefix:] = donor[row, prefix:]
        tag = f'row_{row}'
        suffix_train = run(tag + '_suffix_train', edited, True)
        comparisons = dict(suffix_train_vs_original_train=compare(suffix_train, train, row),
                           suffix_eval_vs_original_eval=compare(run(tag + '_suffix_eval', edited, False), evaluation, row),
                           suffix_fixed_vs_original_fixed=compare(run(tag + '_suffix_fixed', edited, True, fixed), frozen, row))
        transplanted = run(tag + '_transplant', ids, True, suffix_train.bias)
        comparisons['transplant_vs_suffix_train'] = compare(transplanted, suffix_train, row)
        comparisons['transplant_vs_original_train'] = compare(transplanted, train, row)
        del transplanted, suffix_train
        for name in ('suffix_eval_vs_original_eval', 'suffix_fixed_vs_original_fixed', 'transplant_vs_suffix_train'):
            check(tag + '_' + name, comparisons[name])
        interventions.append(dict(row=row, suffix_changed_tokens=int((edited[row, prefix:] != ids[row, prefix:]).sum()),
                                  comparisons=comparisons))
    evidence.update(original_ids=ids.cpu().numpy(), donor_ids=donor.cpu().numpy())
    return dict(forwards=len(runs), status='failure' if failures else 'pass', failures=failures,
                runs=runs, original_replay_exact=replay_exact, baseline=baseline, interventions=interventions), evidence


def load_model(path):
    import compat
    import h100_progress
    import pair_single
    import runner
    import train_d3_v6_ceiling as source

    compat.install(source)
    h100_progress.install()
    import v7_arch

    snapshot = runner.load_checkpoint(path)
    config = snapshot['config']
    cfg = config['model']
    require(snapshot['step'] == PARENT_STEP and config['arms'] == list(snapshot['arms']) == ['base'],
            'Expected the V7 Base parent at step 26200')
    require((cfg['stride'], cfg['d_model'], cfg['aux_ntp'], cfg['seq']) == (1, 384, 0, SEQ),
            'Unexpected parent model geometry')
    device = torch.device('cuda:0')
    with torch.random.fork_rng(devices=[device.index]):
        model = pair_single.build_model(v7_arch, cfg)
        model.load_state_dict(snapshot['arms']['base']['model'], strict=True)
        model.to(device).eval()
    ffn = model.ffn
    require((model.n_loops, ffn.E, ffn.k, ffn.aux_free, ffn.per_loop_bias, ffn.route_act)
            == (LOOPS, EXPERTS, 3, True, False, 'sigmoid') and ffn.expert_bias.shape == (EXPERTS,),
            'Expected native V7 shared expert bias and sigmoid Top3')
    return model, cfg, h100_progress.TIMEOUT_SECONDS


def panel_batch(panel, i, vocab):
    path = panel / f'batch_{i:03d}.npz'
    with np.load(path, allow_pickle=False) as data:
        ids = data['ids']
    require(ids.shape == (BATCH, SEQ) and ids.dtype.kind in 'iu'
            and ((ids >= 0) & (ids < vocab)).all(), f'Invalid panel tokens in {path.name}')
    return torch.from_numpy(ids.astype(np.int64)).to('cuda:0'), dict(file=path.name, sha256=digest(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'panel', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    parent_sha = digest(args.parent)
    require(parent_sha == PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    model, cfg, timeout = load_model(args.parent)
    batches = []
    try:
        for i in range(PAIRS):
            faulthandler.dump_traceback_later(timeout, exit=True)
            batch_started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            ids, original = panel_batch(args.panel, i, cfg['vocab'])
            donor, source = panel_batch(args.panel, i + PAIRS, cfg['vocab'])
            report, evidence = audit_batch(model, ids, donor, PREFIX)
            torch.cuda.synchronize()
            stem = f'batch_{i:03d}'
            with (args.output / f'{stem}.npz').open('xb') as stream:
                np.savez_compressed(stream, **evidence)
            report.update(original=original, donor=source, evidence=f'{stem}.npz',
                          seconds=perf_counter() - batch_started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            save_json(args.output / f'{stem}.json', report)
            batches.append(dict(batch=i, file=f'{stem}.json', status=report['status'], forwards=report['forwards'],
                                peak_cuda_allocated_bytes=report['peak_cuda_allocated_bytes']))
            print(f'Batch {i + 1}/{PAIRS} {report["status"]}', flush=True)
            require(all(report['original_replay_exact'].values()), 'Full original self-replay differs')
    finally:
        faulthandler.cancel_dump_traceback_later()
    save_json(args.output / 'done.json', dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha,
              parent_step=PARENT_STEP, panel=str(args.panel.resolve()), model=cfg, autocast='bfloat16',
              deterministic_algorithms=True, prefix_positions=[0, PREFIX], ce_target_positions=[1, PREFIX],
              loops=list(range(LOOPS)), comparison_direction='lhs minus rhs', intervals='half-open',
              status='failure' if any(b['status'] == 'failure' for b in batches) else 'pass', batches=batches,
              forwards=sum(b['forwards'] for b in batches), seconds=perf_counter() - started,
              peak_cuda_allocated_bytes=max(b['peak_cuda_allocated_bytes'] for b in batches)))


if __name__ == '__main__':
    main()
