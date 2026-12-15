"""Reaggregate three SAE structure readouts and measure per-token dimensions on CPU."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

SOURCE = Path('/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis')
MODELS = {'qwen3': 1024, 'qwen35': 2048}
GROUPS = (8, 32)
METHOD = 'token_ppmi'


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def rank90(gram):
    values = np.linalg.eigvalsh(gram)[..., ::-1]
    scale = np.maximum(values[..., 0], 1.)
    if np.any(values[..., -1] < -1e-9 * scale):
        raise ValueError('The Gram matrix has a materially negative eigenvalue')
    np.maximum(values, 0, out=values)
    mass = values.sum(-1, keepdims=True)
    cumulative = np.cumsum(values, axis=-1)
    rank = (cumulative < .9 * mass).sum(-1) + 1
    return np.where(mass[..., 0] > 1e-20, rank, 0)


def include_remainder(gram, crosses, remainder_energy):
    n = gram.shape[-1]
    expanded = np.empty((*gram.shape[:-2], n + 1, n + 1), dtype=gram.dtype)
    expanded[..., :n, :n] = gram
    expanded[..., :n, n] = crosses
    expanded[..., n, :n] = crosses
    expanded[..., n, n] = remainder_energy
    return expanded


def grid(source, model):
    paths = [source / 'rank' / f'groups{k}' / f'{model}_{METHOD}_h_raw.npz' for k in GROUPS]
    with np.load(paths[0]) as x, np.load(paths[1]) as y:
        docs, positions = x['docs'], x['positions']
        assert np.array_equal(docs, y['docs']) and np.array_equal(positions, y['positions'])
        assert len(docs) == 16_384 and positions.shape == (len(docs), 2)
        assert np.all(positions[:, 0] != positions[:, 1])
    return docs, positions


def token_dimensions(source, output, model, dimension):
    docs, positions = grid(source, model)
    doc_ix = np.repeat(np.arange(len(docs)), positions.shape[1])
    slots = positions.ravel()
    with np.load(source / f'{model}_fresh.npz') as raw:
        assert np.array_equal(docs, raw['docs'])
        ids = raw['j'][doc_ix, slots].astype(np.int64)
        values = raw['v'][doc_ix, slots].astype(np.float64)
    roots = {k: source / 'routing' / f'groups{k}' / f'{model}_labels.npz' for k in GROUPS}
    labels = {}
    for k, f in roots.items():
        with np.load(f) as raw:
            assert np.array_equal(docs, raw['holdout_docs'])
            z = raw[METHOD]
            assert z.min() >= -1 and len(np.unique(z[z >= 0])) == k
        labels[k] = np.where(z >= 0, z, k)
    assert values.min() >= 0 and np.isfinite(values).all()

    h = np.load(source / model / 'h_fresh.npy', mmap_mode='r')
    assert h.shape == (len(docs), 64, dimension)
    sae = json.loads((source / model / 'sae_receipt.json').read_text())
    s = sae['normalization_rms']
    decoder = np.load(source / f'{model}_decoder.npy').astype(np.float64) * s
    dictionary_gram = decoder @ decoder.T
    eye = {k: np.eye(k + 1, dtype=np.float64) for k in GROUPS}
    conditions = ('features', 'groups8', 'groups32')
    output_rows = {mode: {key: np.empty(len(ids), dtype=np.int16) for key in conditions}
                   for mode in ('full_input', 'sae_only')}
    output_rows['assigned_only'] = {f'groups{k}': np.empty(len(ids), dtype=np.int16) for k in GROUPS}
    outside_share = {k: np.empty(len(ids), dtype=np.float64) for k in GROUPS}
    max_identity_error = 0.
    for start in range(0, len(ids), 128):
        batch = slice(start, start + 128)
        j, a = ids[batch], values[batch]
        x = h[doc_ix[batch], slots[batch]].astype(np.float64)
        v = decoder[j] * a[..., None]
        r = x - v.sum(1)
        r_squared = np.einsum('nd,nd->n', r, r)
        norm_x = np.einsum('nd,nd->n', x, x).clip(1e-20)
        cross = np.einsum('nkd,nd->nk', v, r)
        gram = dictionary_gram[j[:, :, None], j[:, None, :]] * a[:, :, None] * a[:, None, :]
        for k, name in zip((0, *GROUPS), conditions):
            if k:
                m = eye[k][labels[k][j]]
                gm = m.swapaxes(-1, -2) @ gram @ m
                cm = np.einsum('nkg,nk->ng', m, cross)
            else:
                gm, cm = gram, cross
            full = include_remainder(gm, cm, r_squared)
            error = np.max(np.abs(full.sum(axis=(-1, -2)) / norm_x - 1))
            max_identity_error = max(max_identity_error, float(error))
            output_rows['sae_only'][name][batch] = rank90(gm)
            output_rows['full_input'][name][batch] = rank90(full)
            if k:
                output_rows['assigned_only'][name][batch] = rank90(gm[:, :k, :k])
                outside_share[k][batch] = (gm[:, -1, -1] + r_squared) / np.trace(full, axis1=-2, axis2=-1)
            if start == 0:
                direct = m[0].T @ v[0] if k else v[0]
                direct = np.vstack((direct, r[0]))
                sing = np.linalg.svd(direct, compute_uv=False)**2
                expected = np.searchsorted(sing.cumsum(), .9 * sing.sum()) + 1
                assert output_rows['full_input'][name][0] == expected
                assert np.allclose(direct.sum(0), x[0], atol=1e-10, rtol=0)
        if start % 8192 == 0:
            print(model, 'positions', min(start + 128, len(ids)), 'of', len(ids), flush=True)

    assert max_identity_error < 1e-9
    all_rows = []
    for mode, by_condition in output_rows.items():
        for name, r in by_condition.items():
            k = 0 if name == 'features' else int(name[6:])
            limit = ids.shape[1] if k == 0 else k + 1
            limit += mode == 'full_input'
            if mode == 'assigned_only':
                limit = k
            assert r.min() >= int(mode != 'assigned_only') and r.max() <= limit
            q10, median, q90 = np.quantile(r, [.10, .50, .90])
            all_rows.append(dict(model=model, hidden_width=dimension, metric='token_component_svd',
                                 conditions=name, group_count=k, matrix_scope=mode,
                                 aggregation='token_median', docs=len(docs), tokens=len(r), r90=float(median),
                                 r90_over_hidden=float(median / dimension), mean_r90=float(r.mean()),
                                 p10_r90=float(q10), p90_r90=float(q90), maximum_possible_rank=limit,
                                 median_outside_cluster_energy_share=float(np.median(outside_share[k]))
                                 if k and mode=='full_input' else None,
                                 count_zero_rank=int((r==0).sum())))
    with gzip.open(output / f'{model}_token_dimensions_raw.csv.gz', 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(['document_id', 'token_position', 'active_features', 'feature_r90_full', 'groups8_r90_full',
                    'groups32_r90_full', 'feature_r90_sae', 'groups8_r90_sae', 'groups32_r90_sae',
                    'groups8_r90_assigned_only', 'groups32_r90_assigned_only',
                    'groups8_outside_energy_share', 'groups32_outside_energy_share'])
        w.writerows(zip(docs[doc_ix], slots, (values > 0).sum(1),
                        *output_rows['full_input'].values(), *output_rows['sae_only'].values(),
                        *output_rows['assigned_only'].values(), *outside_share.values()))
    return all_rows, dict(model=model, same_sampling_as_original_conditional_pca=True, tokens=len(ids),
                          max_relative_squared_norm_reconstruction_error=max_identity_error,
                          direct_svd_check_passed=True)


def conditional_ranks(source):
    result = []
    for model, d in MODELS.items():
        for k in GROUPS:
            filename = source / 'rank' / f'groups{k}' / f'{model}_{METHOD}_h_summary.csv'
            rows = [r for r in read_rows(filename) if r['rank']=='64']
            assert len(rows)==3 and {r['partition'] for r in rows} == {'observed','matched_random','global'}
            for r in rows:
                dim=int(r['effective_rank90'])
                result.append(dict(model=model, hidden_width=d, metric='within_cluster_pca',
                                   conditions=r['partition'], group_count=k, matrix_scope='conditional_sae',
                                   aggregation='pooled_energy_common_width', docs=int(r['test_docs']),
                                   tokens=int(r['test_positions']),r90=dim,r90_over_hidden=dim/d))
    return result


def joint_and_frequency(source, output):
    pairs, overlap, frequencies, fits = [], [], [], []
    for model in MODELS:
        for k in GROUPS:
            root = source / 'frequency' / f'groups{k}'
            p = [r for r in read_rows(root / f'{model}_rank_frequency.csv') if r['method']==METHOD]
            p.sort(key=lambda r: int(r['build_rank']))
            assert len(p) == k
            n = int(p[0]['heldout_tokens'])
            lookup = {int(r['group']):r for r in p}
            for r in p:
                assert np.isclose(int(r['heldout_hits'])/n,float(r['heldout_rate']))
                frequencies.append(dict(**r, group_count=k))
            rows = [r for r in read_rows(root / f'{model}_pairs.csv') if r['method']==METHOD]
            assert len(rows) == k*(k-1)//2
            for r in rows:
                a, b = lookup[int(r['a'])], lookup[int(r['b'])]
                n_a,n_b = (int(q['heldout_hits']) for q in (a,b))
                j = float(r['joint'])
                n_ab = round(j*n)
                assert np.isclose(n_ab/n,j) and np.isclose(n_a*n_b/n**2,float(r['product']))
                assert np.isclose(n_ab/(n_a+n_b-n_ab),float(r['jaccard']))
                pairs.append(dict(**r, rank_a=int(a['build_rank']), rank_b=int(b['build_rank']),
                                  n_tokens=n,n_a=n_a,n_b=n_b,n_ab=n_ab))
            summaries = {r['metric']:r for r in read_rows(root / f'{model}_independence.csv') if r['method']==METHOD}
            maximum = max(rows,key=lambda r:abs(float(r['phi'])))
            mean = float(summaries['mean_groups']['estimate'])
            assert np.isclose(mean,sum(float(q['heldout_rate']) for q in p))
            overlap.append(dict(model=model, group_count=k, n_tokens=n,
                                fraction_multi_group=float(summaries['multi_group']['estimate']),
                                mean_groups=mean, median_jaccard=float(np.median([float(r['jaccard']) for r in rows])),
                                median_abs_phi=float(summaries['median_abs_phi']['estimate']),
                                max_abs_phi=abs(float(maximum['phi'])), max_abs_phi_a=int(maximum['a']),
                                max_abs_phi_b=int(maximum['b']), selected_joint=float(maximum['joint']),
                                selected_independence=float(maximum['product'])))
            rf = {r['curve']:r for r in read_rows(root/f'{model}_model_fits.csv') if r['method']==METHOD}
            z, e, empirical = (rf[c] for c in ('zipf','exponential','empirical'))
            loss_difference = float(z['heldout_nats']) - float(e['heldout_nats'])
            assert np.isclose(loss_difference,float(e['zipf_minus_model']))
            fits.append(dict(model=model, group_count=k, n_tokens=n, zipf_alpha=float(z['zipf_decay']),
                             zipf_scale=float(z['zipf_amplitude']), lowest_rate=min(float(r['heldout_rate']) for r in p),
                             highest_rate=max(float(r['heldout_rate']) for r in p), zipf_nats=float(z['heldout_nats']),
                             exp_nats=float(e['heldout_nats']), empirical_nats=float(empirical['heldout_nats']),
                             zipf_minus_exponential=loss_difference, gap_lo=float(e['zipf_minus_model_low']),
                             gap_hi=float(e['zipf_minus_model_high'])))
    save_rows(output/'overlap_pairs.csv',pairs)
    save_rows(output/'overlap_summary.csv',overlap)
    save_rows(output/'cluster_frequency.csv',frequencies)
    save_rows(output/'frequency_fit_summary.csv', fits)
    return dict(group_pairs=len(pairs), group_frequencies=len(frequencies),
                count_checks='Marginals, co-hits, Jaccard, expected co-hits, sum of marginals and held-out fit gaps checked')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    assert rank90(np.eye(4)) == 4 and rank90(np.ones((4,4))) == 1
    joint = joint_and_frequency(args.source,args.output)
    audit, rows = [], conditional_ranks(args.source)
    with threadpool_limits(limits=2, user_api='blas'):
        for model,d in MODELS.items():
            rr, aa = token_dimensions(args.source,args.output,model,d)
            rows.extend(rr)
            audit.append(aa)
    save_rows(args.output/'effective_dimensions.csv', rows)
    (args.output/'data_audit.json').write_text(json.dumps(dict(source=str(args.source), method=METHOD,
        overlap_and_frequency=joint, token_dimensions=audit), indent=2)+'\n')
    print('All metric tables written and audited.', flush=True)


if __name__ == '__main__':
    main()
