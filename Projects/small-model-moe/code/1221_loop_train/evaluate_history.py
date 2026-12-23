"""Score the frozen V7 history panel and compare answer-matched changes."""

import argparse
import faulthandler
import gc
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np

import direct_view


START, STOP, SEQ = 1024, 2048, 1024
BATCH, TRACE_ROWS, LOOPS, EXPERTS = 8, 32, 10, 224
PARENT_STEP, FINAL_STEP = 26200, 26500
DRAWS, SEED = 4000, 20261221
BUCKETS = ('all', 'common', 'rare_first', 'rare_repeat')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def parse_case(text):
    name, sep, file = text.partition('=')
    if not sep or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name) or name == 'parent' or not Path(file).is_absolute():
        raise argparse.ArgumentTypeError('Expected a non-parent name and an absolute path as name=/path')
    return name, Path(file)


def case_map(cases):
    result = dict(cases)
    require(len(result) == len(cases), 'Duplicate case names')
    return result


def load_panel(path):
    keys = ('val_row', 'target_pos', 'a', 'b', 'y', 'bucket', 'parent', 'early', 'late', 'group', 'control')
    with np.load(path, allow_pickle=False) as archive:
        panel = {key: archive[key] for key in keys}
    row, pos, group, control = (panel[key] for key in ('val_row', 'target_pos', 'group', 'control'))
    require(row.ndim == 1 and all(value.shape == row.shape for value in panel.values()), 'Panel columns differ in length')
    require(all(panel[key].dtype.kind in 'iu' for key in keys if key != 'group') and group.dtype.kind == 'U',
            'Invalid panel column types')
    require(((START <= row) & (row < STOP) & (8 <= pos) & (pos < SEQ)).all(), 'Panel coordinate outside evaluation scope')
    require(np.unique(row.astype(np.int64) * SEQ + pos).size == len(row), 'Duplicate panel coordinates')
    require((panel['bucket'] >= 2).all() and ((control >= -1) & (control < len(row))).all(), 'Invalid bucket or control index')
    p, e, l = (panel[key].astype(np.int64) for key in ('parent', 'early', 'late'))
    require(((p >= 0) & (e >= 0) & (l >= 0)).all(), 'Negative exposure count')
    new = (p == 0) & (e + l >= 1) & (e + l <= 3)
    old = (p >= 1) & (p <= 3) & (e + l == 0)
    unseen = p + e + l == 0
    require((new | old | unseen).all() and np.array_equal(group, np.select((new, old), ('new', 'old'), default='unseen')),
            'Panel group does not match exposure counts')
    paired = np.flatnonzero(control >= 0)
    match = control[paired]
    require(((group[paired] != 'unseen') & (group[match] == 'unseen') & (row[paired] != row[match])
             & (panel['y'][paired] == panel['y'][match])).all(), 'Invalid same-answer control')
    return panel


def check_tokens(panel, rows, buckets):
    row, pos = panel['val_row'] - START, panel['target_pos']
    for key, shift in (('a', 2), ('b', 1), ('y', 0)):
        np.testing.assert_array_equal(panel[key], rows[row, pos - shift], err_msg=f'Panel {key} differs from validation')
    np.testing.assert_array_equal(panel['bucket'], buckets[panel['y']], err_msg='Panel buckets differ from source')


def trace_forward(model, ids, experts, loops):
    """Record the result of each original Tensor.topk call without changing it."""
    import torch

    topk = torch.Tensor.topk
    calls = []

    def traced(tensor, *args, **kwargs):
        result = topk(tensor, *args, **kwargs)
        calls.append((tuple(tensor.shape), result.indices))
        return result

    with patch.object(torch.Tensor, 'topk', traced):
        output = model(ids)
    positions = ids.numel()
    require(len(calls) == loops and all(shape == (positions, experts) and index.shape == (positions, 3)
                                       for shape, index in calls), 'Unexpected native Top3 call count or shape')
    trace = torch.stack([index for _, index in calls], dim=1).reshape(*ids.shape, loops, 3)
    return output, trace


def unique_expert_mean(selected):
    ordered = np.sort(selected.reshape(*selected.shape[:2], LOOPS * 3), axis=-1)
    return float((1 + (np.diff(ordered, axis=-1) != 0).sum(-1)).mean())


def set_change(selected, native):
    changed = (np.sort(selected, axis=-1) != np.sort(native, axis=-1)).any(axis=-1)
    return changed.mean(axis=(0, 1)).tolist()


def score_model(model, rows, *, frequency=None):
    import torch
    from torch.nn import functional as F

    ce = np.empty((len(rows), SEQ - 1), dtype=np.float32)
    if frequency is not None:
        from frequency_parts import check_torch_sum, decompose

        group_ce, within_ce = np.empty_like(ce), np.empty_like(ce)
    selected = np.empty((TRACE_ROWS, SEQ, LOOPS, 3), dtype=np.int16)
    bias, ema = model.ffn.expert_bias.clone(), model.ffn.usage_ema.clone()
    for start in range(0, len(rows), BATCH):
        stop = start + BATCH
        ids = torch.from_numpy(rows[start:stop].astype(np.int64)).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if start < TRACE_ROWS:
                (logits, _), trace = direct_view.trace_batch(trace_forward, model, ids, EXPERTS, LOOPS)
                selected[start:stop] = trace.to(torch.int16).cpu().numpy()
                del trace
            else:
                logits, _ = model(ids)
        for i, (logit, target) in enumerate(zip(logits, ids, strict=True)):
            scores, gold = logit[:-1].float(), target[1:]
            loss = F.cross_entropy(scores, gold, reduction='none')
            ce[start + i] = loss.cpu().numpy()
            if frequency is not None:
                group, within = decompose(scores, gold, frequency)
                check_torch_sum(loss, group, within)
                group_ce[start + i] = group.cpu().numpy()
                within_ce[start + i] = within.cpu().numpy()
            del scores, loss
        del logit, logits
    require(np.isfinite(ce).all() and (ce >= 0).all(), 'Invalid evaluation cross entropy')
    require(torch.equal(model.ffn.expert_bias, bias) and torch.equal(model.ffn.usage_ema, ema),
            'Evaluation changed routing buffers')
    require(all(not module.training for module in model.modules()), 'Evaluation mode changed')
    if frequency is not None:
        return ce, selected, group_ce, within_ce
    return ce, selected


def canonical_model(config):
    return json.loads(json.dumps(config['model'], allow_nan=False))


def checkpoint_weights(snapshot, name, parent_sha, cfg, data_sha):
    config = snapshot['config']
    require(canonical_model(config) == cfg and config['data_sha256'] == data_sha, f'{name}: model or data config differs')
    if name == 'parent':
        require(snapshot['step'] == PARENT_STEP and config['arms'] == ['base'] and list(snapshot['arms']) == ['base'],
                'Expected the native V7 Base parent at step 26200')
        return snapshot['arms']['base']['model'], None
    require(snapshot['step'] == FINAL_STEP and snapshot['offset'] == FINAL_STEP - PARENT_STEP
            and config['parent_step'] == PARENT_STEP and config['parent_sha256'] == parent_sha
            and config['mode'] == name and name in config['modes'] and list(snapshot['arms']) == [name],
            f'{name}: invalid rolling checkpoint provenance or arm')
    return snapshot['arms'][name]['model'], config['width']


def collect(args):
    import torch

    cases = case_map(args.case)
    require(cases or not args.skip_parent, '--skip-parent requires a case')
    jobs = cases if args.skip_parent else {'parent': args.parent, **cases}
    args.output.mkdir(parents=True, exist_ok=args.skip_parent)
    for name in jobs:
        for ext in ('npz', 'json'):
            path = args.output / f'{name}.{ext}'
            if os.path.lexists(path):
                raise FileExistsError(path)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    import compat
    import h100_progress
    import pair_single
    import panels
    import route
    import runner
    import train_d3_v6_ceiling as source

    compat.install(source)
    try:
        h100_progress.install()
        import v7_arch

        parent_sha = digest(args.parent)
        snapshot = runner.load_checkpoint(args.parent)
        cfg = canonical_model(snapshot['config'])
        data_sha = snapshot['config']['data_sha256']
        checkpoint_weights(snapshot, 'parent', parent_sha, cfg, data_sha)
        del snapshot
        require((cfg['d_model'], cfg['stride'], cfg['aux_ntp'], cfg['seq']) == (384, 1, 0, SEQ), 'Expected V7 Base d384')
        panel_sha = digest(args.panel)
        panel = load_panel(args.panel)
        val_path, bucket_path = (args.data / name for name in ('val.npy', 'tok_bucket.npy'))
        require(digest(val_path) == data_sha['val.npy'] and digest(bucket_path) == data_sha['tok_bucket.npy'],
                'Validation or bucket hash differs from the parent')
        val = np.load(val_path, mmap_mode='r', allow_pickle=False)
        buckets = np.load(bucket_path, allow_pickle=False)
        require(val.shape == (4096, SEQ) and val.dtype == np.uint16 and buckets.shape == (50304,)
                and buckets.dtype.kind in 'iu', 'Unexpected validation or bucket layout')
        rows = val[START:STOP]
        check_tokens(panel, rows, buckets)
        masks = panels.masks(rows, buckets)
        if args.frequency_parts:
            from frequency_parts import frequency_metadata, prepare_groups

            frequency = prepare_groups(buckets, device='cuda')
        for name, path in jobs.items():
            extra_arrays, extra_metadata = {}, {}
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), direct_view.capture(args.direct_view, name) as direct:
                saved = runner.load_checkpoint(path)
                state, width = checkpoint_weights(saved, name, parent_sha, cfg, data_sha)
                if args.frequency_parts:
                    extra_metadata['frequency_parts'] = frequency_metadata(path, name, saved['config'], data_sha['tok_bucket.npy'])
                model = pair_single.build_model(v7_arch, saved['config']['model'])
                if name != 'parent':
                    route.attach(model, name, width)
                model.load_state_dict(state, strict=True)
                step = saved['step']
                del state, saved
                model.to('cuda').eval()
                require((model.ffn.E, model.ffn.k, model.n_loops) == (EXPERTS, 3, LOOPS), 'Unexpected router geometry')
                if args.frequency_parts:
                    ce, selected, group_ce, within_ce = score_model(model, rows, frequency=frequency)
                    extra_arrays.update(group_ce=group_ce, within_ce=within_ce)
                else:
                    ce, selected = score_model(model, rows)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                elapsed = perf_counter() - started
                del model
            gc.collect()
            torch.cuda.empty_cache()
            groups = {}
            for group in BUCKETS:
                count = int(masks[group].sum())
                total = float(ce[masks[group]].sum(dtype=np.float64))
                groups[group] = dict(count=count, nll_sum=total, mean=total / count if count else None)
            artifact = args.output / f'{name}.npz'
            with artifact.open('xb') as stream:
                np.savez_compressed(stream, ce=ce, selected=selected, **extra_arrays)
            save_json(artifact.with_suffix('.json'), dict(name=name, step=step, checkpoint=str(path.resolve()),
                      parent_sha256=parent_sha, panel_sha256=panel_sha, val_sha256=data_sha['val.npy'],
                      bucket_sha256=data_sha['tok_bucket.npy'], model=cfg, val_rows=[START, STOP],
                      trace_val_rows=[START, START + TRACE_ROWS], targets=ce.size, groups=groups,
                      **({'direct_view': direct.report()} if direct is not None else {}),
                      seconds_load_and_eval=elapsed, peak_cuda_allocated_bytes=peak,
                      mean_distinct_experts_per_position=unique_expert_mean(selected), npz_sha256=digest(artifact),
                      **extra_metadata))
            faulthandler.dump_traceback_later(h100_progress.TIMEOUT_SECONDS, exit=True)
    finally:
        faulthandler.cancel_dump_traceback_later()


def load_scores(path, name, panel_sha):
    meta = read_json(path.with_suffix('.json'))
    require(meta['name'] == name and meta['step'] == (PARENT_STEP if name == 'parent' else FINAL_STEP)
            and meta['panel_sha256'] == panel_sha and meta['val_rows'] == [START, STOP]
            and meta['trace_val_rows'] == [START, START + TRACE_ROWS]
            and meta['targets'] == (STOP - START) * (SEQ - 1) and meta['npz_sha256'] == digest(path),
            f'{name}: invalid score provenance')
    with np.load(path, allow_pickle=False) as archive:
        ce, selected = archive['ce'], archive['selected']
    require(ce.shape == (STOP - START, SEQ - 1) and ce.dtype == np.float32 and np.isfinite(ce).all()
            and (ce >= 0).all(), f'{name}: invalid CE')
    require(selected.shape == (TRACE_ROWS, SEQ, LOOPS, 3) and selected.dtype == np.int16
            and ((0 <= selected) & (selected < EXPERTS)).all()
            and (np.diff(np.sort(selected, axis=-1), axis=-1) != 0).all(), f'{name}: invalid expert indices')
    return meta, ce, selected


def cohort(panel, group, minimum):
    return (panel['group'] == group) & (panel['bucket'] >= minimum)


def paired_changes(changes, control, mask):
    subset = np.flatnonzero(mask & (control >= 0))
    return subset, changes[subset] - changes[control[subset]]


def answer_bootstrap(values, answers, draws=DRAWS, seed=SEED):
    """Keep every occurrence, including each use of a repeated control."""
    if not len(answers):
        return [dict(mean=None, lo=None, hi=None, samples=0, answers=0) for _ in range(values.shape[1])]
    unique, index, counts = np.unique(answers, return_inverse=True, return_counts=True)
    sums = np.zeros((len(unique), values.shape[1]), dtype=np.float64)
    np.add.at(sums, index, values)
    boot = np.empty((draws, values.shape[1]), dtype=np.float64)
    rng = np.random.default_rng(seed)
    prob = np.full(len(unique), 1. / len(unique))
    for start in range(0, draws, 64):
        take = min(64, draws - start)
        weights = rng.multinomial(len(unique), prob, size=take)
        boot[start:start + take] = (weights @ sums) / (weights @ counts)[:, None]
    lo, hi = np.quantile(boot, (.025, .975), axis=0)
    point = sums.sum(axis=0) / len(answers)
    return [dict(mean=float(mean), lo=float(lower), hi=float(upper), samples=len(answers), answers=len(unique))
            for mean, lower, upper in zip(point, lo, hi, strict=True)]


def comparison(panel, father, observed, names, reference='native'):
    ref = names.index(reference)
    suffix = 'native' if reference == 'native' else 'reference'
    delta = observed - father[:, None]
    relative = delta - delta[:, ref:ref + 1]
    result = {}
    for group in ('new', 'old'):
        for minimum in (2, 3):
            mask = cohort(panel, group, minimum)
            cols = np.column_stack((father, delta, relative))
            father_stats, *whole = answer_bootstrap(cols[mask], panel['y'][mask])
            subset, pairs = paired_changes(delta, panel['control'], mask)
            centered = pairs - pairs[:, ref:ref + 1]
            matched = answer_bootstrap(np.column_stack((pairs, centered)), panel['y'][subset])
            size = len(names)
            result[f'{group}_bucket_ge_{minimum}'] = dict(parent_ce=father_stats,
                unique_controls=int(np.unique(panel['control'][subset]).size),
                arms={name: {'change_vs_parent': whole[i], f'change_vs_{suffix}': whole[size + i],
                             'exposure_minus_control_change': matched[i],
                             f'paired_change_vs_{suffix}': matched[size + i]}
                      for i, name in enumerate(names)})
    return result


def compare(args):
    cases = case_map(args.case)
    reference = getattr(args, 'reference', 'native')
    require(reference in cases, f'Comparison requires a {reference} continuation')
    suffix = 'native' if reference == 'native' else 'reference'
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    panel = load_panel(args.panel)
    panel_sha = digest(args.panel)
    provenance, parent, trace = load_scores(args.parent, 'parent', panel_sha)
    row, pos = panel['val_row'] - START, panel['target_pos'] - 1
    parent_values = parent[row, pos].astype(np.float64)
    values, traces = [], {'parent': trace}
    for name, path in cases.items():
        meta, ce, selected = load_scores(path, name, panel_sha)
        for key in ('parent_sha256', 'val_sha256', 'bucket_sha256', 'model'):
            require(meta[key] == provenance[key], f'{name}: {key} differs from parent evaluation')
        values.append(ce[row, pos].astype(np.float64))
        traces[name] = selected
    report = dict(parent_sha256=provenance['parent_sha256'], panel_sha256=panel_sha,
                  val_sha256=provenance['val_sha256'], bucket_sha256=provenance['bucket_sha256'],
                  val_rows=[START, STOP], draws=DRAWS, seed=SEED,
                  signs={'change_vs_parent': 'arm CE minus parent CE',
                         f'change_vs_{suffix}': f'arm CE minus {reference} CE',
                         'exposure_minus_control_change': 'exposed change from parent minus matched unseen change from parent',
                         f'paired_change_vs_{suffix}':
                             f'arm exposed-minus-unseen change minus {reference} exposed-minus-unseen change'},
                  cohorts=comparison(panel, parent_values, np.column_stack(values), list(cases), reference))
    report[f'top3_set_change_vs_{suffix}'] = dict(loops=list(range(LOOPS)), val_rows=[START, START + TRACE_ROWS],
                                               rates={name: set_change(ids, traces[reference]) for name, ids in traces.items()})
    if reference != 'native':
        report['reference'] = reference
    save_json(args.output, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    collect_parser = commands.add_parser('collect')
    collect_parser.add_argument('--data', type=Path, required=True)
    collect_parser.add_argument('--skip-parent', action='store_true')
    collect_parser.add_argument('--direct-view', action='store_true')
    collect_parser.add_argument('--frequency-parts', action='store_true')
    compare_parser = commands.add_parser('compare')
    compare_parser.add_argument('--reference', default='native')
    for command in (collect_parser, compare_parser):
        for name in ('panel', 'parent', 'output'):
            command.add_argument(f'--{name}', type=Path, required=True)
        command.add_argument('--case', type=parse_case, action='append', default=[])
    args = parser.parse_args(argv)
    if args.command == 'collect':
        collect(args)
    else:
        compare(args)


if __name__ == '__main__':
    main()
