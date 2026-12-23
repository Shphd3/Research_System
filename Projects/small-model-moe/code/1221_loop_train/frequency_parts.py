"""Decompose next-token cross entropy and audit paired X171 endpoints."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import torch


RULE = {'common': [0], 'middle': [1, 2], 'rare': [3, 4]}
BUCKET_TO_GROUP = np.array([0, 1, 1, 2, 2], dtype=np.int64)
PARTS = ('ce', 'group_ce', 'within_ce')
ATOL, RTOL = 2.e-5, 2.e-6
DRAWS, BLOCK_ROWS, SEED = 4000, 8, 20261221


def json_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def rule_metadata(bucket_sha):
    rule = dict(bucket_groups=RULE, bucket_sha256=bucket_sha)
    return dict(rule, rule_sha256=json_hash(rule))


def frequency_metadata(path, name, config, bucket_sha):
    metadata = rule_metadata(bucket_sha)
    if name != 'parent':
        # In joint output, each rolling checkpoint lives under run/<mode>/.
        shared_config = {key: value for key, value in config.items() if key != 'mode'}
        metadata.update(experiment_root=str(path.resolve().parent.parent),
                        experiment_config_sha256=json_hash(shared_config))
    return metadata


def prepare_groups(buckets, device):
    if not ((0 <= buckets) & (buckets < len(BUCKET_TO_GROUP))).all():
        raise ValueError('Expected frequency buckets 0 through 4')
    group = BUCKET_TO_GROUP[buckets]
    members = [np.flatnonzero(group == i) for i in range(len(RULE))]
    if not all(len(ids) for ids in members):
        raise ValueError('Every frequency group must contain vocabulary items')
    return torch.as_tensor(group, device=device), tuple(torch.as_tensor(ids, device=device) for ids in members)


def decompose(logits, target, frequency):
    """Use one row of logits, with local shifts for stable group partitions."""
    group_ids, members = frequency
    scores = logits.float()
    target_group = group_ids[target].unsqueeze(-1)
    target_score = scores.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    peaks, local_partitions = [], []
    for ids in members:
        subset = scores.index_select(-1, ids)
        peak = subset.amax(dim=-1)
        peaks.append(peak)
        local_partitions.append((subset - peak.unsqueeze(-1)).logsumexp(dim=-1))
        del subset
    peaks = torch.stack(peaks, dim=-1)
    local = torch.stack(local_partitions, dim=-1)
    masses = (peaks - peaks.amax(dim=-1, keepdim=True)) + local
    group_ce = masses.logsumexp(dim=-1) - masses.gather(-1, target_group).squeeze(-1)
    selected_peak = peaks.gather(-1, target_group).squeeze(-1)
    selected_local = local.gather(-1, target_group).squeeze(-1)
    within_ce = (selected_peak - target_score) + selected_local
    return group_ce, within_ce


def check_torch_sum(ce, group, within):
    torch.testing.assert_close(group + within, ce, atol=ATOL, rtol=RTOL)


def paired_summaries(arrays, masks, *, draws=DRAWS, block_rows=BLOCK_ROWS, seed=SEED, reference='native'):
    """Recompute target-weighted means with one block draw shared across all arms."""
    if reference not in arrays:
        raise ValueError(f'Missing reference arm: {reference}')
    names, groups = tuple(arrays), tuple(masks)
    starts = np.arange(0, next(iter(masks.values())).shape[0], block_rows)
    counts = np.stack([mask.sum(axis=1, dtype=np.int64) for mask in masks.values()], axis=1)
    block_counts = np.add.reduceat(counts, starts, axis=0)
    n = len(starts)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1. / n), size=draws)
    total_count = counts.sum(axis=0)
    boot_count = weights @ block_counts
    if (boot_count <= 0).any() or (total_count <= 0).any():
        raise ValueError('Empty target denominator in a frequency group')
    point, sampled = {}, {}
    for name, parts in arrays.items():
        sums = np.stack([np.stack([np.where(mask, parts[key], 0.).sum(axis=1, dtype=np.float64)
                                   for key in PARTS], axis=1) for mask in masks.values()], axis=1)
        blocks = np.add.reduceat(sums, starts, axis=0)
        point[name] = sums.sum(axis=0) / total_count[:, None]
        sampled[name] = (weights @ blocks.reshape(n, -1)).reshape(draws, len(groups), len(PARTS)) / boot_count[..., None]
    summary = {name: {group: {key: dict(count=int(total_count[i]), mean=float(point[name][i, j]))
                             for j, key in enumerate(PARTS)} for i, group in enumerate(groups)} for name in names}
    others = [name for name in names if name != reference]
    pairs = [(name, reference) for name in others]
    for right, left in combinations(others, 2):
        if right == 'coupled' or (right, left) == ('tilt', 'shift'):
            left, right = right, left
        pairs.append((left, right))
    contrasts = []
    for left, right in pairs:
        delta = point[left] - point[right]
        lo, hi = np.quantile(sampled[left] - sampled[right], (.025, .975), axis=0)
        contrasts.append(dict(lhs=left, rhs=right, direction='lhs minus rhs', groups={
            group: {key: dict(delta=float(delta[i, j]), lo=float(lo[i, j]), hi=float(hi[i, j]))
                    for j, key in enumerate(PARTS)} for i, group in enumerate(groups)}))
    return summary, contrasts


def report(data, run, modes, reference='native'):
    import evaluate_history as history
    import panels

    history.require(reference in modes and len(set(modes)) == len(modes), f'Expected distinct modes including {reference}')
    history.require(all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', mode) and mode != 'parent' for mode in modes),
                    'Invalid continuation mode name')
    val_path, bucket_path = (data / name for name in ('val.npy', 'tok_bucket.npy'))
    val_sha, bucket_sha = history.digest(val_path), history.digest(bucket_path)
    val = np.load(val_path, mmap_mode='r', allow_pickle=False)
    buckets = np.load(bucket_path, allow_pickle=False)
    history.require(val.shape == (4096, history.SEQ) and val.dtype == np.uint16 and buckets.shape == (50304,)
                    and buckets.dtype.kind in 'iu' and ((0 <= buckets) & (buckets <= 4)).all(),
                    'Unexpected validation or bucket layout')
    rows = val[history.START:history.STOP]
    masks = panels.masks(rows, buckets)
    masks['middle'] = BUCKET_TO_GROUP[buckets[rows[:, 1:]]] == 1
    baseline = history.read_json(run / f'{reference}.json')
    binding = baseline['frequency_parts']
    rule = rule_metadata(bucket_sha)
    history.require(all(binding[key] == value for key, value in rule.items()),
                    f'{reference}: frequency group rules differ')
    history.require(baseline['model']['seq'] == history.SEQ and baseline['model']['d_model'] == 384
                    and baseline['model']['n_loops'] == 10 and baseline['model']['stride'] == 1
                    and baseline['model']['aux_ntp'] == 0, 'Expected V7 Base d384')
    arrays, files = {}, {}
    for mode in modes:
        path = run / f'{mode}.npz'
        meta, ce, _ = history.load_scores(path, mode, baseline['panel_sha256'])
        history.require(meta['val_sha256'] == val_sha and meta['bucket_sha256'] == bucket_sha
                        and meta['model'] == baseline['model'] and meta['parent_sha256'] == baseline['parent_sha256']
                        and meta['frequency_parts'] == binding, f'{mode}: different data, model or experiment')
        with np.load(path, allow_pickle=False) as archive:
            g, w = archive['group_ce'], archive['within_ce']
        history.require(g.shape == w.shape == ce.shape and g.dtype == w.dtype == np.float32
                        and np.isfinite(g).all() and np.isfinite(w).all()
                        and (g >= 0.).all() and (w >= 0.).all(), f'{mode}: invalid frequency parts')
        np.testing.assert_allclose(g + w, ce, atol=ATOL, rtol=RTOL, err_msg=f'{mode}: decomposition differs from CE')
        for group in history.BUCKETS:
            mask = masks[group]
            total, count = float(ce[mask].sum(dtype=np.float64)), int(mask.sum())
            expected = dict(count=count, nll_sum=total, mean=total / count if count else None)
            history.require(meta['groups'][group] == expected, f'{mode}: original {group} summary differs')
        arrays[mode] = dict(ce=ce, group_ce=g, within_ce=w)
        files[mode] = dict(file=str(path.resolve()), sha256=meta['npz_sha256'])
    means, contrasts = paired_summaries(arrays, masks, reference=reference)
    result = dict(parent_sha256=baseline['parent_sha256'], panel_sha256=baseline['panel_sha256'], val_sha256=val_sha,
                  val_rows=[history.START, history.STOP], step=history.FINAL_STEP, model=baseline['model'],
                  frequency_parts=binding, artifacts=files, arms=means, contrasts=contrasts,
                  bootstrap=dict(draws=DRAWS, block_rows=BLOCK_ROWS, seed=SEED, paired=True), units='nats per target')
    if reference != 'native':
        result['reference'] = reference
    return result


def main(argv=None):
    from evaluate_history import save_json

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'run', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', required=True)
    parser.add_argument('--reference', default='native')
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    save_json(args.output, report(args.data, args.run, args.modes, args.reference))


if __name__ == '__main__':
    main()
