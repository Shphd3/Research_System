"""Attribute the X188 paired score change by swapping V7 checkpoint state."""

import argparse
import faulthandler
from math import comb
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import evaluate_history as history
import frequency_parts as frequency
import score_contrast as contrast


GROUPS = ('H', 'E', 'R', 'S', 'M')
BITS = {group: 1 << i for i, group in enumerate(GROUPS)}
FULL = (1 << len(GROUPS)) - 1
MODE = 'bank_compact'
TIED = ('emb.weight', 'head.weight')
ENDPOINTS = {0: 'parent', FULL: 'base175'}
ENDPOINT_ATOL = 1e-5


def group_keys(state):
    groups = {group: [] for group in GROUPS}
    for key in sorted(state):
        if key in TIED:
            group = 'H'
        elif key in ('ffn.w1', 'ffn.w2', 'ffn.w3'):
            group = 'E'
        elif key.startswith('ffn.gates.') or key in ('ffn.expert_bias', 'ffn.usage_ema', 'ffn.route_scale'):
            group = 'R'
        elif key.startswith('ffn.sh_'):
            group = 'S'
        elif key.startswith('ffn.'):
            raise ValueError(f'Unclassified FFN state: {key}')
        else:
            group = 'M'
        groups[group].append(key)
    return groups


def check_states(old, new, live):
    history.require(old.keys() == new.keys() == live.keys(), 'Checkpoint and live model state keys differ')
    for key, tensor in old.items():
        history.require(tensor.shape == new[key].shape == live[key].shape
                        and tensor.dtype == new[key].dtype == live[key].dtype, f'State shape or dtype differs: {key}')
    for name, state in (('parent', old), ('after', new), ('live model', live)):
        history.require(state[TIED[0]].is_set_to(state[TIED[1]]), f'{name}: embedding and head are not tied')
    return group_keys(old)


def mixed_state(mask, groups, old, new):
    return {key: state[key] for group in GROUPS
            for state in (new if mask & BITS[group] else old,) for key in groups[group]}


def check_endpoint(arrays, reference, name):
    errors = {}
    for gap in contrast.GAPS:
        for i, part in enumerate(contrast.PARTS):
            key = f'{gap}_{part}'
            actual, expected = arrays[key], reference[gap][..., i]
            np.testing.assert_allclose(actual, expected, rtol=0., atol=ENDPOINT_ATOL, err_msg=f'{name}: {key}')
            errors[key] = float(np.abs(actual.astype(np.float64) - expected).max(initial=0.))
    return errors


def read_prompts(data, panels, data_sha):
    train_path, bucket_path = (data / name for name in ('train.bin', 'tok_bucket.npy'))
    bucket_sha = history.digest(bucket_path)
    history.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket hash differs from parent')
    buckets = np.load(bucket_path, allow_pickle=False)
    history.require(buckets.shape == (contrast.VOCAB,) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
    raw = np.memmap(train_path, mode='r', dtype='<u2')
    history.require(len(raw) // contrast.SEQ == contrast.TRAIN_ROWS, 'Unexpected number of complete corpus rows')
    train = raw[:contrast.TRAIN_ROWS * contrast.SEQ].reshape(contrast.TRAIN_ROWS, contrast.SEQ)
    stat = train_path.stat()
    binding = dict(path=str(train_path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                   shape=list(train.shape), ignored_trailing_words=len(raw) % contrast.SEQ)
    prompts = {gap: contrast.checked_prompts(panels[gap], train, buckets, i) for i, gap in enumerate(contrast.GAPS)}
    return prompts, buckets, binding


def score(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    import compat
    import h100_progress
    import pair_single
    import route
    import runner
    import train_d3_v6_ceiling as source

    compat.install(source)
    try:
        h100_progress.install()
        import v7_arch

        parent_sha = history.digest(args.parent)
        snapshot = runner.load_checkpoint(args.parent)
        model_cfg = snapshot['config']['model']
        cfg = history.canonical_model(snapshot['config'])
        data_sha = snapshot['config']['data_sha256']
        old, _ = history.checkpoint_weights(snapshot, 'parent', parent_sha, cfg, data_sha)
        del snapshot
        after_sha = history.digest(args.after)
        snapshot = runner.load_checkpoint(args.after)
        new, width = history.checkpoint_weights(snapshot, MODE, parent_sha, cfg, data_sha)
        del snapshot
        history.require((cfg['d_model'], cfg['stride'], cfg['aux_ntp'], cfg['seq']) == (384, 1, 0, contrast.SEQ),
                        'Expected V7 Base d384')
        history.require(all(t.device.type == 'cpu' for state in (old, new) for t in state.values()),
                        'Expected CPU checkpoint state')
        panels, hashes = contrast.load_panels(args.panel)
        prompts, buckets, train_file = read_prompts(args.data, panels, data_sha)
        bucket_sha = data_sha['tok_bucket.npy']
        binding = dict(parent_sha256=parent_sha, after_sha256=after_sha, mode=MODE, model=cfg,
                       parent_step=history.PARENT_STEP, after_step=history.FINAL_STEP,
                       parent=str(args.parent.resolve()), after=str(args.after.resolve()),
                       train_sha256=data_sha['train.bin'], train_file=train_file,
                       train_sha256_source='parent config, corpus bytes verified externally',
                       bucket_sha256=bucket_sha, frequency_rule=frequency.rule_metadata(bucket_sha),
                       panel_sha256=hashes, pairs={gap: len(panels[gap]['y']) for gap in contrast.GAPS},
                       prefix=contrast.TEST_PREFIX, batch=contrast.BATCH, autocast='bfloat16')
        references, reference_meta = {}, {}
        for mask, label in ENDPOINTS.items():
            path = args.scores / f'{label}.npz'
            meta, references[mask] = contrast.load_scores(path, label, panels, hashes)
            expected_mode, expected_sha = ('parent', parent_sha) if mask == 0 else (MODE, after_sha)
            history.require(meta['mode'] == expected_mode and meta['checkpoint_sha256'] == expected_sha
                            and all(meta[key] == binding[key] for key in
                                    ('parent_sha256', 'train_sha256', 'bucket_sha256', 'model')),
                            f'{label}: endpoint reference differs from checkpoint or data')
            reference_meta[str(mask)] = dict(path=str(path.resolve()), **meta)

        model = pair_single.build_model(v7_arch, model_cfg)
        route.attach(model, MODE, width)
        groups = check_states(old, new, model.state_dict())
        device = torch.device('cuda:0')
        model.to(device).eval()
        history.require(model.emb.weight is model.head.weight
                        and (model.ffn.E, model.ffn.k, model.n_loops) == (history.EXPERTS, 3, history.LOOPS),
                        'Unexpected live weight tying or router geometry')
        freq = frequency.prepare_groups(buckets, device)
        receipts, endpoint_checks = {}, {}
        for mask in (0, FULL, *range(1, FULL)):
            mask_started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            model.load_state_dict(mixed_state(mask, groups, old, new), strict=True)
            arrays = {}
            for gap in contrast.GAPS:
                parts = contrast.score_prompts(model, prompts[gap], panels[gap]['y'], freq, device)
                arrays.update({f'{gap}_{part}': values for part, values in parts.items()})
            torch.cuda.synchronize(device)
            if mask in ENDPOINTS:
                endpoint_checks[str(mask)] = check_endpoint(arrays, references[mask], ENDPOINTS[mask])
            path = args.output / f'{mask}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            receipts[str(mask)] = dict(file=path.name, sha256=history.digest(path),
                                       seconds=perf_counter() - mask_started,
                                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
            print(f'Completed mask {mask}', flush=True)
            faulthandler.dump_traceback_later(h100_progress.TIMEOUT_SECONDS, exit=True)
        history.save_json(args.output / 'manifest.json', dict(binding, bits=BITS, groups=groups,
                          references=reference_meta, endpoint_atol=ENDPOINT_ATOL, endpoint_checks=endpoint_checks,
                          masks=receipts, seconds=perf_counter() - started))
    finally:
        faulthandler.cancel_dump_traceback_later()


def load_mask(directory, mask, receipt, counts):
    path = directory / f'{mask}.npz'
    history.require(receipt['file'] == path.name and receipt['sha256'] == history.digest(path),
                    f'Mask {mask}: invalid score provenance')
    scores = {}
    with np.load(path, allow_pickle=False) as archive:
        for gap in contrast.GAPS:
            ce, group, within = (archive[f'{gap}_{part}'] for part in contrast.PARTS)
            history.require(all(x.shape == (counts[gap], 2) and x.dtype == np.float32
                                and np.isfinite(x).all() and (x >= 0).all() for x in (ce, group, within)),
                            f'Mask {mask}: invalid {gap} score array')
            np.testing.assert_allclose(group + within, ce, rtol=frequency.RTOL, atol=frequency.ATOL,
                                       err_msg=f'Mask {mask}: {gap} CE decomposition')
            scores[gap] = np.stack((ce, group, within), axis=-1).astype(np.float64)
    return scores


def attributions(values):
    """Return FP64 contributions for every pair, side, and CE component."""
    values = np.asarray(values, dtype=np.float64)
    total = values[FULL] - values[0]
    shapley = {}
    for group, bit in BITS.items():
        shapley[group] = sum((values[mask | bit] - values[mask]) /
                            (len(GROUPS) * comb(len(GROUPS) - 1, mask.bit_count()))
                            for mask in range(FULL) if not mask & bit)
    history.require((np.abs(sum(shapley.values()) - total) < 1e-8).all(), 'Shapley additivity failed')
    return total, {group: dict(shapley=shapley[group], alone=values[bit] - values[0],
                                removal=values[FULL] - values[FULL ^ bit]) for group, bit in BITS.items()}


def summarize(values, panel, minimum):
    keep = panel['bucket'] >= minimum
    y = panel['y'][keep]
    values = values[:, keep]
    total, by_group = attributions(values)
    blocks = {f'mask_{mask}': values[mask] for mask in range(FULL + 1)}
    blocks['total'] = total
    blocks.update({f'{group}_{effect}': value for group, effects in by_group.items()
                   for effect, value in effects.items()})
    contrasts = np.concatenate([value[:, 0] - value[:, 1] for value in blocks.values()], axis=1)
    intervals = iter(history.answer_bootstrap(contrasts, y))
    reports = {name: dict(**contrast.side_means(value), A_minus_B={part: next(intervals) for part in contrast.PARTS})
               for name, value in blocks.items()}
    return dict(pairs=len(y), unique_answers=int(np.unique(y).size),
                raw_masks={str(mask): reports[f'mask_{mask}'] for mask in range(FULL + 1)}, total=reports['total'],
                groups={group: {effect: reports[f'{group}_{effect}'] for effect in effects}
                        for group, effects in by_group.items()})


def compare(args):
    started = perf_counter()
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    panels, hashes = contrast.load_panels(args.panel)
    manifest_path = args.input / 'manifest.json'
    manifest = history.read_json(manifest_path)
    counts = {gap: len(panels[gap]['y']) for gap in contrast.GAPS}
    history.require(manifest['mode'] == MODE and manifest['bits'] == BITS
                    and manifest['panel_sha256'] == hashes and manifest['pairs'] == counts
                    and manifest['prefix'] == contrast.TEST_PREFIX and manifest['batch'] == contrast.BATCH
                    and manifest['autocast'] == 'bfloat16'
                    and (manifest['parent_step'], manifest['after_step']) == (history.PARENT_STEP, history.FINAL_STEP)
                    and manifest['frequency_rule'] == frequency.rule_metadata(manifest['bucket_sha256'])
                    and set(manifest['masks']) == {str(mask) for mask in range(FULL + 1)},
                    'Invalid switch-score manifest or different panel')
    groups = manifest['groups']
    history.require(set(groups) == set(GROUPS) and group_keys(key for keys in groups.values() for key in keys) == groups
                    and sum(map(len, groups.values())) == len({key for keys in groups.values() for key in keys}),
                    'Invalid state group partition')
    fields = {f'{gap}_{part}' for gap in contrast.GAPS for part in contrast.PARTS}
    history.require(manifest['endpoint_atol'] == ENDPOINT_ATOL
                    and set(manifest['endpoint_checks']) == {str(mask) for mask in ENDPOINTS}
                    and all(set(errors) == fields and all(0 <= error <= ENDPOINT_ATOL for error in errors.values())
                            for errors in manifest['endpoint_checks'].values()), 'Missing or failed endpoint checks')
    masks = [load_mask(args.input, mask, manifest['masks'][str(mask)], counts) for mask in range(FULL + 1)]
    gaps = {}
    for gap in contrast.GAPS:
        values = np.stack([score[gap] for score in masks])
        gaps[gap] = {f'bucket_ge_{minimum}': summarize(values, panels[gap], minimum) for minimum in (2, 3)}
    history.save_json(args.output, dict(sources=manifest, manifest_sha256=history.digest(manifest_path),
                      draws=history.DRAWS, seed=history.SEED,
                      direction='Total is new minus parent on A minus the same change on B. Negative favors exposure.',
                      effects=dict(shapley='Marginal change averaged over all group orders',
                                   alone='Single group switched minus parent', removal='Full minus full without the group'),
                      scope='Evaluation-time replacement at fixed checkpoints', gaps=gaps, seconds=perf_counter() - started))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    scorer, comparer = commands.add_parser('score'), commands.add_parser('compare')
    for command, names in ((scorer, ('panel', 'scores', 'parent', 'after', 'data', 'output')),
                           (comparer, ('panel', 'input', 'output'))):
        for name in names:
            command.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    (score if args.command == 'score' else compare)(args)


if __name__ == '__main__':
    main()
