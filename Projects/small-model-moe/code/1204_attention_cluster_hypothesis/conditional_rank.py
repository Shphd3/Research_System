"""Held-out conditional rank and basis affinity in the pre-attention, Q, and K spaces."""
import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch

from panel import GPU_LOCK, LENGTH, OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '1203_qwen_representation_hypothesis'))
from group_frequency import save
from group_score import buckets, shuffle


GRID = (8, 16, 32, 64, 128, 256, 384, 512, 768, 1024)


def positions(arm, split, seed):
    rng = np.random.default_rng(seed)
    with np.load(OUT / f'{arm}_{split}.npz') as cache:
        docs, ids, values = (cache[k] for k in ('docs', 'j', 'v'))
    order = rng.random((len(docs), LENGTH)).argsort(axis=1)[:, :2]
    doc_idx = np.arange(len(docs))[:, None]
    return (docs, order, torch.from_numpy(ids[doc_idx, order].reshape(-1, ids.shape[-1]).astype(np.int64)).cuda(),
            torch.from_numpy(values[doc_idx, order].reshape(-1, values.shape[-1])).cuda().double())


def restrict(ids, coeff, lookup, width):
    mapped = lookup[ids]
    selected = (mapped >= 0) & (coeff > 0)
    # One extra column absorbs all nonmember coordinates from each token.
    dense = torch.zeros((len(ids), width+1), device=ids.device, dtype=coeff.dtype)
    dense.scatter_add_(1, torch.where(selected, mapped, width), coeff)
    return dense[:, :-1], selected.any(-1)


def component(decoder, indices, sample):
    ids, coeff = sample[2:]
    lookup = torch.full((len(decoder),), -1, device=decoder.device, dtype=torch.long)
    lookup[indices] = torch.arange(len(indices), device=decoder.device)
    active, seen = restrict(ids, coeff, lookup, len(indices))
    return active @ decoder[indices], seen


def eigensystem(x):
    cov = (x.T @ x) / len(x)
    return torch.linalg.eigh(cov)[1].flip(dims=(1,))


def rank90(captured, total):
    good = np.flatnonzero(captured >= .9 * total)
    return int(good[0] + 1) if len(good) and total > 0 else None


def assess(decoder, labels, train, test, global_basis, group_count, grid):
    dimension = decoder.shape[1]
    n_docs = len(test[0])
    local_cumulative = np.zeros(dimension)
    global_cumulative = np.zeros(dimension)
    per_doc_total = np.zeros(n_docs)
    per_doc_local = np.zeros((n_docs, len(grid)))
    per_doc_global = np.zeros_like(per_doc_local)
    group_records, bases = [], {}
    by_grid = np.asarray(grid) - 1
    for g in range(group_count):
        members = torch.from_numpy(np.flatnonzero(labels == g)).cuda()
        if not len(members):
            continue
        # QR preserves Euclidean energy while keeping the local eigensystem
        # no wider than the number of dictionary vectors in the group.
        if len(members) < dimension:
            q, r = torch.linalg.qr(decoder[members].T, mode='reduced')
        else:
            q = None
        if q is None:
            a, use_a = component(decoder, members, train)
            b, use_b = component(decoder, members, test)
        else:
            lookup = torch.full((len(decoder),), -1, device=decoder.device, dtype=torch.long)
            lookup[members] = torch.arange(len(members), device=decoder.device)
            a, use_a = restrict(*train[2:], lookup, len(members))
            b, use_b = restrict(*test[2:], lookup, len(members))
            a, b = a @ r.T, b @ r.T
        n_train, n_test = int(use_a.sum()), int(use_b.sum())
        if n_test == 0:
            group_records.append(dict(group=g, members=len(members), train_active=n_train, holdout_active=0,
                                      centered_energy=0, rank90=None, retained_rank64=0, retained_rank128=0))
            continue
        if n_train < 16:
            center = a[use_a].mean(0) if n_train else 0.
            energy = (b[use_b] - center).square().sum(-1).cpu().numpy()
            rows = torch.where(use_b)[0].cpu().numpy() // 2
            per_doc_total += np.bincount(rows, energy, minlength=n_docs)
            group_records.append(dict(group=g, members=len(members), train_active=n_train, holdout_active=n_test,
                                      centered_energy=float(energy.sum()), rank90=None, retained_rank64=0, retained_rank128=0))
            continue
        a = a[use_a]
        b = b[use_b] - a.mean(0)
        b_doc = torch.where(use_b)[0].cpu().numpy() // 2
        a = a - a.mean(0)
        energy = b.square().sum(1)
        basis = eigensystem(a)
        projected = b @ basis
        cap = projected.square().sum(0).cumsum(0).cpu().numpy()
        captured = np.pad(cap, (0, dimension-len(cap)), mode='edge')
        global_coords = b @ (global_basis if q is None else q.T @ global_basis)
        global_squares = global_coords.square()
        global_cum = global_squares.sum(0).cumsum(0).cpu().numpy()
        grid_capt = projected.square().cumsum(1)[:, np.minimum(by_grid, basis.shape[1]-1)].cpu().numpy()
        grid_global = global_squares.cumsum(1)[:, by_grid].cpu().numpy()
        row_energy = energy.cpu().numpy()
        total = float(row_energy.sum(dtype=np.float64))
        assert abs(captured[-1] / total - 1) < .02, (captured[-1], total)
        for j in range(len(grid)):
            per_doc_local[:, j] += np.bincount(b_doc, grid_capt[:, j], minlength=n_docs)
            per_doc_global[:, j] += np.bincount(b_doc, grid_global[:, j], minlength=n_docs)
        per_doc_total += np.bincount(b_doc, row_energy, minlength=n_docs)
        local_cumulative += captured
        global_cumulative += global_cum
        leading = basis[:, :min(16, n_train-1)]
        bases[g] = leading if q is None else q @ leading
        group_records.append(dict(group=g, members=len(members), train_active=len(a), holdout_active=len(b),
                                  centered_energy=total, rank90=rank90(captured, total),
                                  retained_rank64=float(captured[min(63, dimension-1)] / total),
                                  retained_rank128=float(captured[min(127, dimension-1)] / total)))
    return dict(total=per_doc_total, local=per_doc_local, global_energy=per_doc_global,
                rank_curve=local_cumulative, global_curve=global_cumulative, groups=group_records,
                bases=bases)


def overlap(bases):
    rows = []
    for a, first in bases.items():
        for b, second in bases.items():
            if a >= b:
                continue
            cross = first.T @ second
            k = min(cross.shape)
            spectrum = torch.linalg.svdvals(cross)
            rows.append(dict(first=a, second=b, affinity=float(cross.square().sum()/k),
                             max_singular=float(spectrum.max()),
                             isotropic_expectation=max(cross.shape)/first.shape[0]))
    return rows


def analyze(arm, method, group_count, spaces, n_shuffles):
    root = OUT / arm
    train, test = positions(arm, 'build', 120420), positions(arm, 'fresh', 120421)
    path = OUT / 'routing' / f'groups{group_count}' / f'{arm}_labels.npz'
    with np.load(path) as z:
        labels, freq, energy = z[method], z['event_counts'], z['feature_energy']
        assert np.array_equal(z['discovery_docs'], train[0]) and np.array_equal(z['holdout_docs'], test[0])
    model_decoder = torch.from_numpy(np.load(OUT / f'{arm}_decoder.npy')).cuda().double()
    operator = torch.load(root / 'attention_operator.pt', weights_only=True, map_location='cuda')
    ids = np.flatnonzero(labels >= 0)
    matched = buckets(ids, freq, energy)
    rng = np.random.default_rng(120422)
    partitions = {'observed': labels}
    for i in range(n_shuffles):
        partitions[f'shuffle{i}'] = shuffle(labels, matched, rng)
    rng = np.random.default_rng(120423)
    boot = rng.poisson(1, size=(480, len(test[0]))).astype(np.float32)
    dest = OUT / 'rank' / f'groups{group_count}'
    dest.mkdir(parents=True, exist_ok=True)
    for space in spaces:
        decoder = model_decoder if space == 'h' else model_decoder @ operator[f'w{space}'].double().T
        grid = [r for r in GRID if r <= decoder.shape[1]]
        observed_ids = torch.from_numpy(ids).cuda()
        all_train, _ = component(decoder, observed_ids, train)
        global_basis = eigensystem(all_train - all_train.mean(0))
        data = {label: assess(decoder, part, train, test, global_basis, group_count, grid)
                for label, part in partitions.items()}
        group_rows, pair_rows = [], []
        raw = dict(docs=test[0], positions=test[1], fitted_docs=train[0], fitted_positions=train[1], grid=grid)
        curves, draw = {}, {}
        for name, result in data.items():
            group_rows.extend(dict(partition=name, **row) for row in result['groups'])
            pair_rows.extend(dict(partition=name, **row) for row in overlap(result['bases']))
            denom = result['total']
            curves[name] = result['rank_curve'] / denom.sum()
            draw[name] = (boot @ result['local'].astype(np.float32)) / (boot @ denom.astype(np.float32))[:, None]
            if name == 'observed':
                curves['global'] = result['global_curve'] / denom.sum()
                draw['global'] = ((boot @ result['global_energy'].astype(np.float32)) /
                                  (boot @ denom.astype(np.float32))[:, None])
            raw.update({f'{name}_{k}': result[k] for k in ('total', 'local', 'global_energy')})
        chance_names = [key for key in partitions if key != 'observed']
        curves['matched_random'] = np.mean([curves[k] for k in chance_names], axis=0)
        draw['matched_random'] = np.mean([draw[k] for k in chance_names], axis=0)
        records, curve_rows = [], []
        for label in ('observed', 'global', 'matched_random'):
            # A complete orthonormal basis can exceed one by roundoff only.
            assert curves[label].max() <= 1.00001, curves[label].max()
            curves[label] = curves[label].clip(0., 1.)
            draw[label] = draw[label].clip(0., 1.)
            r90 = rank90(curves[label], 1)
            for j, r in enumerate(grid):
                lo, hi = np.quantile(draw[label][:, j], [.025, .975])
                dlo, dhi = np.quantile(draw['observed'][:, j] - draw[label][:, j], [.025, .975])
                percent = curves[label][r-1]
                records.append(dict(model=arm, groups=group_count, method=method, space=space, partition=label,
                                    space_dimension=decoder.shape[1], train_docs=len(train[0]), test_docs=len(test[0]),
                                    train_positions=len(train[2]), test_positions=len(test[2]), rank=r,
                                    effective_rank90=r90, retained=float(percent), lo=float(lo), hi=float(hi),
                                    observed_minus=float(curves['observed'][r-1] - percent),
                                    difference_lo=float(dlo), difference_hi=float(dhi)))
            curve_rows.extend(dict(partition=label, rank=i+1, retained=float(v)) for i,v in enumerate(curves[label]))
        prefix = dest / f'{arm}_{method}_{space}'
        save(prefix.with_name(prefix.name+'_summary.csv'), records)
        save(prefix.with_name(prefix.name+'_per_group.csv'), group_rows)
        save(prefix.with_name(prefix.name+'_basis_affinity.csv'), pair_rows)
        save(prefix.with_name(prefix.name+'_full_curves.csv'), curve_rows)
        np.savez_compressed(prefix.with_name(prefix.name+'_raw.npz'), **raw)
        print(arm, method, group_count, space,
              {key: rank90(curves[key], 1) for key in ('observed', 'global', 'matched_random')}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--arm', choices=('qwen3', 'qwen35'), required=True)
    cli.add_argument('--groups', type=int, choices=(8, 32), required=True)
    cli.add_argument('--method', default='token_ppmi')
    cli.add_argument('--space', choices=('h', 'q', 'k'), nargs='+', default=['h', 'q', 'k'])
    cli.add_argument('--shuffles', type=int, default=3)
    a = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        analyze(a.arm, a.method, a.groups, a.space, a.shuffles)
