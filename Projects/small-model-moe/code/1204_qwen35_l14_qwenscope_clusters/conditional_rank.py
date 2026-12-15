"""Measure L14 conditional PCA and frozen-normalized L15 Q/K ranks in FP64."""

import argparse
import csv
import fcntl
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cluster_config import FIGURES, PRIOR, RUN as OUT

sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
from group_score import buckets, shuffle

SAMPLE_PER_DOC = 2
COVERAGE = .90
CONDITIONS = ('observed', 'matched_random', 'global')


@dataclass(frozen=True)
class Positions:
    docs: np.ndarray
    positions: np.ndarray
    rows: np.ndarray
    features: np.ndarray
    coeffs: np.ndarray
    inverse_rms: np.ndarray

    @property
    def count(self):
        return self.positions.size


@dataclass(frozen=True)
class Subset:
    indptr: torch.Tensor
    features: torch.Tensor
    coeffs: torch.Tensor
    rows: np.ndarray


def sample(split, seed):
    with np.load(OUT / f'qwen35_{split}.npz') as cache:
        docs = cache['docs']
        feature_ids, coefficients = cache['j'], cache['v']
        order = np.random.default_rng(seed).random((len(docs), feature_ids.shape[1])).argsort(axis=1)
        positions = order[:, :SAMPLE_PER_DOC]
        index = np.arange(len(docs))[:, None]
        features = feature_ids[index, positions].reshape(positions.size, -1).astype(np.int32)
        coeffs = coefficients[index, positions].reshape(features.shape).astype(np.float64)
    selected, entries = np.nonzero(coeffs != 0)
    inverse_rms = np.load(OUT / 'qwen35' / f'rms_{split}.npy', mmap_mode='r')
    inverse_rms = inverse_rms[index, positions].reshape(-1).astype(np.float64)
    assert np.isfinite(coeffs).all() and np.all(np.isfinite(inverse_rms) & (inverse_rms > 0))
    return Positions(docs, positions, selected, features[selected, entries], coeffs[selected, entries], inverse_rms)


def subset(points, selection, device):
    rows = points.rows[selection]
    counts = np.bincount(rows, minlength=points.count)
    active = np.flatnonzero(counts)
    indptr = np.r_[0, np.cumsum(counts[active], dtype=np.int32)].astype(np.int32)
    to_device = lambda a: torch.from_numpy(a).to(device)
    return Subset(to_device(indptr), to_device(points.features[selection]),
                  to_device(points.coeffs[selection]), active)


def reconstruct(part, points, decoder, use_norm):
    matrix = torch.sparse_csr_tensor(part.indptr, part.features, part.coeffs,
                                     size=(len(part.rows), decoder.shape[0]), device=decoder.device)
    vectors = torch.sparse.mm(matrix, decoder)
    if use_norm:
        inverse_rms = torch.from_numpy(points.inverse_rms[part.rows]).to(decoder.device)
        vectors.mul_(inverse_rms[:, None])
    assert vectors.dtype == torch.float64
    return vectors


def eigensystem(cov):
    return torch.linalg.eigh(cov)[1].flip(dims=(1,))


def r90(curve):
    found = np.flatnonzero(curve >= COVERAGE)
    return int(found[0] + 1) if found.size else None


def read_labels(groups, train, test, n_shuffles):
    path = OUT / 'routing' / f'groups{groups}' / 'qwen35_labels.npz'
    with np.load(path) as z:
        labels, freq, energy = z['token_ppmi'], z['event_counts'], z['feature_energy']
        assert np.array_equal(z['discovery_docs'], train.docs)
        assert np.array_equal(z['holdout_docs'], test.docs)
    assert len(labels) == 32768 and np.array_equal(np.unique(labels[labels >= 0]), np.arange(groups))
    eligible = np.flatnonzero(labels >= 0)
    strata = buckets(eligible, freq, energy)
    rng = np.random.default_rng(120422)
    result = {'observed': labels}
    for i in range(n_shuffles):
        variant = shuffle(labels, strata, rng)
        assert np.array_equal(np.bincount(labels[eligible]), np.bincount(variant[eligible]))
        assert all(np.array_equal(np.sort(labels[c]), np.sort(variant[c])) for c in strata)
        result[f'shuffle{i+1}'] = variant
    return result


def assess(groups, partitions, decoder, train, test, boot, space):
    d = decoder.shape[1]
    use_norm = space != 'h'
    observed = partitions['observed']
    active_train = subset(train, observed[train.features] >= 0, decoder.device)
    total_train = reconstruct(active_train, train, decoder, use_norm)
    # Include all sampled positions when fitting the shared basis, with zero vectors
    # for positions without assigned specialized activations.
    mean = total_train.sum(dim=0) / train.count
    covariance = (total_train.T @ total_train) / train.count - torch.outer(mean, mean)
    global_basis = eigensystem(covariance)
    del total_train, covariance
    curves, draws, detail, observed_energy = {}, {}, [], {}
    for key, labels in partitions.items():
        started = perf_counter()
        local_cumulative = np.zeros(d)
        shared_cumulative = np.zeros(d)
        per_doc_total = np.zeros(len(test.docs))
        per_doc_rank64 = np.zeros_like(per_doc_total)
        per_doc_shared64 = np.zeros_like(per_doc_total)
        train_group = labels[train.features]
        test_group = labels[test.features]
        for group in range(groups):
            source = subset(train, train_group == group, decoder.device)
            holdout = subset(test, test_group == group, decoder.device)
            if len(source.rows) < 16 or not len(holdout.rows):
                raise RuntimeError(f'Insufficient conditional support for {groups=} {space=} {key=} {group=}')
            a = reconstruct(source, train, decoder, use_norm)
            b = reconstruct(holdout, test, decoder, use_norm)
            mean = a.mean(0)
            a.sub_(mean)
            b.sub_(mean)
            basis = eigensystem((a.T @ a) / len(a))
            del a
            tokens_doc = holdout.rows // SAMPLE_PER_DOC
            total = b.square().sum(1).cpu().numpy()
            all_total = total.sum(dtype=np.float64)
            projected = (b @ basis).square_()
            curve = projected.sum(dim=0).cumsum(0).cpu().numpy()
            rank64 = projected[:, :64].sum(1).cpu().numpy()
            del projected
            if all_total <= 0 or not np.isclose(curve[-1], all_total, rtol=1e-10):
                raise RuntimeError(f'Projection failed energy audit for {groups=} {space=} {key=} {group=}')
            local_cumulative += curve
            per_doc_total += np.bincount(tokens_doc, total, minlength=len(test.docs))
            per_doc_rank64 += np.bincount(tokens_doc, rank64, minlength=len(test.docs))
            if key == 'observed':
                shared_projected = (b @ global_basis).square_()
                shared_cumulative += shared_projected.sum(0).cumsum(0).cpu().numpy()
                shared_rank64 = shared_projected[:, :64].sum(1).cpu().numpy()
                per_doc_shared64 += np.bincount(tokens_doc, shared_rank64, minlength=len(test.docs))
                del shared_projected
            detail.append(dict(partition=key, group=group, members=int(np.sum(labels==group)),
                               train_active=len(source.rows), heldout_active=len(holdout.rows),
                               centered_energy=all_total, own_group_r90=r90(curve / all_total)))
        total_energy = per_doc_total.sum()
        denominator = boot @ per_doc_total
        curves[key] = (local_cumulative / total_energy).clip(0, 1)
        draws[key] = (boot @ per_doc_rank64)/denominator
        observed_energy.update({
            f'{key}_total':per_doc_total, f'{key}_rank64':per_doc_rank64,
        })
        if key == 'observed':
            curves['global'] = (shared_cumulative / total_energy).clip(0, 1)
            draws['global'] = (boot @ per_doc_shared64)/denominator
            observed_energy['global_rank64'] = per_doc_shared64
        print(groups, space, key, f'{perf_counter()-started:.1f}s', flush=True)
    shuffled = [key for key in partitions if key != 'observed']
    curves['matched_random'] = np.mean([curves[k] for k in shuffled], axis=0)
    draws['matched_random'] = np.mean([draws[k] for k in shuffled], axis=0)
    summaries = []
    observed_rank = r90(curves['observed'])
    matched_rank = r90(curves['matched_random'])
    for key in (*CONDITIONS, *shuffled):
        curve, draw = curves[key], draws[key]
        paired = draws['observed'] - draw
        r = r90(curve)
        summaries.append(dict(groups=groups, space=space, condition=key, ambient_width=d,
                              rank90=r, rank90_fraction=r/d if r is not None else '',
                              observed_rank_reduction_vs_matched=1-observed_rank/matched_rank if key=='observed' else '',
                              rank64_retention=curve[63], rank64_low=np.quantile(draw, .025),
                              rank64_high=np.quantile(draw, .975),
                              observed_minus_rank64=curves['observed'][63]-curve[63],
                              difference_low=np.quantile(paired, .025), difference_high=np.quantile(paired,.975),
                              discovery_docs=len(train.docs), heldout_docs=len(test.docs),
                              positions_per_doc=SAMPLE_PER_DOC, heldout_positions=test.count, bootstrap_draws=len(boot)))
    curve_rows = [dict(condition=key, rank=rank, heldout_retention=value)
                  for key, curve in curves.items() for rank, value in enumerate(curve, 1)]
    return summaries, detail, curve_rows, observed_energy


def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(device, groups):
    started = perf_counter()
    train, test = sample('build', 120420), sample('fresh', 120421)
    assert len(train.docs) == len(test.docs) == 16384
    decoder = torch.from_numpy(np.load(OUT / 'qwen35_decoder.npy')).to(device, torch.float64)
    assert decoder.shape == (32768, 2048)
    operator = torch.load(OUT / 'qwen35/attention_operator.pt', weights_only=True, map_location='cpu')
    gamma = operator['input_gamma'].to(device, torch.float64)
    assert gamma.shape == (decoder.shape[1],)
    specs = dict(h=decoder)
    for space, width in [('q',2048),('k',512)]:
        w = operator[f'w{space}'].to(device, torch.float64)
        assert w.shape == (width, decoder.shape[1]), w.shape
        specs[space] = (decoder * gamma) @ w.T
    rng = np.random.default_rng(120423)
    boot = rng.multinomial(len(test.docs), np.full(len(test.docs), 1/len(test.docs)),
                           size=480).astype(np.float64)
    out = OUT / 'rank'
    out.mkdir(parents=True, exist_ok=True)
    all_results = []
    for count in groups:
        partitions = read_labels(count, train, test, n_shuffles=3)
        for space, basis in specs.items():
            summary, detail, curves, raw = assess(count, partitions, basis, train, test, boot, space)
            prefix = f'qwen35_groups{count}_{space}_'
            save(out / f'{prefix}summary.csv', summary)
            save(out / f'{prefix}details.csv', detail)
            save(out / f'{prefix}curves.csv', curves)
            np.savez_compressed(out / f'{prefix}raw.npz',
                                docs=test.docs, positions=test.positions, train_docs=train.docs,
                                train_positions=train.positions, **raw)
            all_results.extend(summary)
            print(count, space, {x['condition']:x['rank90'] for x in summary}, flush=True)
    save(out / 'rank_summary.csv', all_results)
    FIGURES.mkdir(parents=True, exist_ok=True)
    save(FIGURES / '01_within_cluster_low_rank.csv',
         [row for row in all_results if row['condition'] in CONDITIONS])
    (out/'rank_receipt.json').write_text(json.dumps(dict(
        hardware=torch.cuda.get_device_name() if device=='cuda' else 'CPU BLAS',
        dtype='float64', run_seconds=perf_counter()-started, seeds=dict(discovery=120420, heldout=120421, shuffles=120422, bootstrap=120423),
        positions_per_doc=SAMPLE_PER_DOC, matched_shuffle_count=3, bootstrap_count=480,
        basis='Discovery group-conditional PCA. Shared basis fitted to all discovery positions on the sum of specialized vectors.',
        projected='Original L15 input gamma and observed token inverse RMS applied to L14 SAE component before W_Q/W_K.',
        centered_energy='Active held-out vectors centered by discovery active group mean. Sum energies over groups.',
        grouping='Fixed discovery token_ppmi. Frequency × energy-stratified label shuffles preserve group sizes.',
    ), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--groups', nargs='+', type=int, choices=[8,32], default=[8,32])
    parser.add_argument('--lock', type=Path, default=Path('/tmp/rs_1204_qwen35_l14_qwenscope_gpu.lock'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with args.lock.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.device, args.groups)
