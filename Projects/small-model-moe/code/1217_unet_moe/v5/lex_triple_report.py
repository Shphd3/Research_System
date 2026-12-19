"""Analyze matched-triple finite update transfer across four frozen LMs."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

import lex_pairs
import lex_report
import lex_triples
import sae_predict
from lex_report import sealed, verify_group, write_csv
from sae_predict import jackknife_interval, load_arrays


KINDS = lex_triples.KINDS
PAIRS = ((0, 1), (0, 2), (1, 2))
CONTRASTS = ('D01', 'D02', 'D12', 'D12_minus_D01')
SCOPES = ('different', 'same')


def matched_positions(target, blocks, n):
    """Apply one position mask to all three documents of each target triple."""
    pos = np.asarray(target['pos'], dtype=np.int64).reshape(blocks, KINDS, n)
    previous = np.asarray(target['previous_y'], dtype=np.int64).reshape(pos.shape)
    distance = pos[:, 1:] - previous[:, 1:]
    return (np.abs(distance[:, 0] - distance[:, 1]) <= 32) & (np.ptp(pos, axis=1) <= 24)


def directed_sums(improvement, keep):
    """Return [source block, target block, source kind, target kind] sums."""
    blocks, n = keep.shape
    change = improvement.reshape(blocks, KINDS, blocks, KINDS, n)
    total = np.where(keep[None, None, :, None, :], change, 0).sum(-1, dtype=np.float64)
    count = np.broadcast_to(keep.sum(1), (blocks, blocks))
    return total.transpose(0, 2, 1, 3), count


def decomposition(g):
    """Rows are update kinds, columns are target kinds."""
    result = {f'g{a}{b}': g[..., a, b] for a, b in np.ndindex(KINDS, KINDS)}
    for a, b in PAIRS:
        first = g[..., a, a] - g[..., b, a]
        second = g[..., b, b] - g[..., a, b]
        result[f'gain{a}_vs{b}_on{a}'] = first
        result[f'gain{b}_vs{a}_on{b}'] = second
        result[f'D{a}{b}'] = (first + second) / 2
    result['D12_minus_D01'] = result['D12'] - result['D01']
    return result


def scope_mask(blocks, scope):
    diagonal = np.eye(blocks, dtype=bool)
    return diagonal if scope == 'same' else ~diagonal


def scoped_mean(total, count, mask):
    denominator = int(count[mask].sum())
    if denominator == 0:
        return None, denominator
    return total[mask].sum(axis=0) / denominator, denominator


def block_effect(total, count, scope):
    """Delete every incidence of each block using the original target mask."""
    blocks = len(count)
    source, target = np.indices(count.shape)
    mask = scope_mask(blocks, scope)
    estimate, denominator = scoped_mean(total, count, mask)
    values = decomposition(np.full((KINDS, KINDS), np.nan) if estimate is None else estimate)
    replicates = []
    delete_count = []
    for i in range(blocks):
        reduced, retained = scoped_mean(total, count, mask & (source != i) & (target != i))
        replicates.append(None if reduced is None else decomposition(reduced))
        delete_count.append(retained)
    row = dict(scope=scope, directed_block_pairs=int(mask.sum()),
               supported_block_pairs=int((mask & (count > 0)).sum()), target_positions_per_cell=denominator,
               jackknife_blocks=blocks, jackknife_supported=sum(c > 0 for c in delete_count),
               support='ok' if denominator else 'no_support')
    row.update({key: float(val) if denominator else None for key, val in values.items()})
    for key in CONTRASTS:
        lo, hi = jackknife_interval(row[key], [None if r is None else r[key] for r in replicates])
        row[key + '_lo'], row[key + '_hi'] = lo, hi
    replicate_values = np.array([[np.nan if r is None else r[key] for key in CONTRASTS] for r in replicates])
    return row, replicate_values, np.asarray(delete_count)


def read_run(root, pair_root, pair_sha, selection, pair_manifest, dclm, u):
    cfg = u.read(root / 'config.json')
    groups = cfg['groups']
    assert groups and len(set(groups)) == len(groups) and set(groups) <= lex_report.GROUP_PREFIX.keys()
    assert cfg['hook'] in ('F', 'G') and cfg['etas'] and all(np.isfinite(e) and e >= 0 for e in cfg['etas'])
    required = ('config.json', 'pairs.json', 'model.json', 'finish.json', 'calibration.json',
                'src/lex_triples.py', *(name + '.npz' for name in (*lex_triples.SPLITS, *groups)))
    manifest, identity = sealed(root, 'v5_lexical_triple_step_transfer', required, u)
    pair_cfg = pair_manifest['config']
    assert cfg == manifest['config'] and cfg['pairs'] == pair_root.name
    assert (cfg['m'], cfg['n']) == (KINDS * pair_cfg['blocks'], pair_cfg['n'])
    pairs = manifest['pairs']
    assert pairs == u.read(root / 'pairs.json') and pairs['kind'] == 'v5_lexical_triples'
    assert pairs['selector'] == 'lex_triples' and pairs['manifest_sha256'] == pair_sha
    assert Path(pairs['root']).resolve() == pair_root.resolve()
    assert manifest['inputs'][str(dclm)]['manifest_sha256'] == pair_manifest['input']['manifest_sha256']
    assert manifest['fingerprint'] == u.read(root / 'model.json')['fingerprint'] == u.read(root / 'finish.json')['fingerprint']
    calibration = u.read(root / 'calibration.json')
    gradient = calibration['fit_gradient']
    size = cfg['m'] * cfg['n']
    marks = np.asarray(gradient['fit_indices'])
    assert gradient['passed'] and gradient['pair_mismatch'] == 0
    assert len(marks) == gradient['samples'] == len(np.unique(marks)) >= 8
    assert ((0 <= marks) & (marks < size)).all()
    assert set(gradient['gradients']) == set(groups) and all(gradient['gradients'][g]['passed'] for g in groups)
    for name in lex_triples.SPLITS:
        check = calibration['forward'][name]
        assert check['samples'] == size and check['pair_mismatch'] == 0
        assert all(np.isfinite(check[key]) and check[key] >= 0 for key in ('max_logit_error', 'max_nll_error', 'max_score_error'))
        rows = load_arrays(root / (name + '.npz'))
        for key, value in selection[name].items():
            np.testing.assert_array_equal(rows[key], value, err_msg=f'{root.name}.{name}.{key}')
        assert all(rows[key].shape == (size,) for key in ('nll', 'pair', 'margin'))
        assert (rows['nll'] >= 0).all() and (rows['margin'] >= 0).all() and ((0 <= rows['pair']) & (rows['pair'] < 6)).all()
        if name == 'fit':
            assert rows['pair_nll'].shape == (size, 6)
            np.testing.assert_allclose(rows['pair_nll'][np.arange(size), rows['pair']], rows['nll'], atol=3e-5, rtol=2e-6)
        if name == 'target':
            target = rows
    data = {}
    for group in groups:
        block = load_arrays(root / (group + '.npz'))
        verify_group(block, target, group, cfg)
        data[group] = block
    assert u.sha(identity['path']) == identity['sha256']
    return cfg, data, dict(identity, tag=root.name, lm=cfg['lm'], fingerprint=manifest['fingerprint'])


def diagnostics(data, eta_index, blocks, n, scope):
    """Report nine switch rates and the corresponding fit-direction geometry."""
    mask = scope_mask(blocks, scope)
    displacement = data['applied_norm'][:, eta_index].reshape(blocks, KINDS)
    own = data['source_self_improvement'][:, eta_index].reshape(blocks, KINDS, n)
    switches = data['switched'][:, eta_index].reshape(blocks, KINDS, blocks, KINDS, n)
    fit = data['fit_cosine'].reshape(blocks, KINDS, blocks, KINDS)
    legacy = data['fit_cosine_fp32'].reshape(fit.shape)
    row = dict(scope=scope, directions=blocks * KINDS, applied_norm_min=float(displacement.min()),
               applied_norm_max=float(displacement.max()), applied_norm_sum=float(displacement.sum(dtype=np.float64)),
               switch_positions_per_cell=int(mask.sum()) * n,
               same_source_positions_per_kind=blocks * n,
               fit_cosine_max_abs_fp64_minus_fp32=float(np.abs(fit - legacy).max()))
    row.update({f'self_gain{a}': float(own[:, a].mean(dtype=np.float64)) for a in range(KINDS)})
    for a, b in np.ndindex(KINDS, KINDS):
        row[f'switch{a}{b}'] = float(switches[:, a, :, b][mask].mean())
    fit_summary = decomposition(fit.transpose(0, 2, 1, 3)[mask].mean(axis=0))
    row.update({'fit_cosine_' + key: float(value) for key, value in fit_summary.items()})
    return row


def report_group(out, group, etas, runs, masks, blocks, n, effects, diagnostic_rows):
    tags = [identity['tag'] for identity, _ in runs]
    for k, eta in enumerate(etas):
        for identity, data in runs:
            for scope in SCOPES:
                diagnostic_rows.append(dict(tag=identity['tag'], lm=identity['lm'], group=group, eta=eta,
                                            **diagnostics(data[group], k, blocks, n, scope)))
        for subset, keep in masks.items():
            directed = [directed_sums(data[group]['improvement'][:, k], keep) for _, data in runs]
            count = directed[0][1]
            assert all(np.array_equal(count, c) for _, c in directed)
            totals = np.stack([total for total, _ in directed])
            totals = np.concatenate((totals, totals.mean(axis=0, keepdims=True)), axis=0)
            means = np.divide(totals, count[None, :, :, None, None], out=np.full_like(totals, np.nan),
                              where=count[None, :, :, None, None] > 0)
            replicates, denominators = [], []
            identities = [(identity['tag'], identity['lm']) for identity, _ in runs] + [('pooled', 'equal_weight_four')]
            for (tag, lm), total in zip(identities, totals, strict=True):
                row_replicates, row_counts = [], []
                for scope in SCOPES:
                    row, values, retained = block_effect(total, count, scope)
                    effects.append(dict(tag=tag, lm=lm, group=group, eta=eta, subset=subset,
                                        models=len(runs) if tag == 'pooled' else 1, **row))
                    row_replicates.append(values)
                    row_counts.append(retained)
                replicates.append(row_replicates)
                denominators.append(row_counts)
            np.savez_compressed(out / f'{group}_eta{k}_{subset}.npz', eta=eta, tags=(*tags, 'pooled'),
                                scopes=SCOPES, contrast_names=CONTRASTS, keep=keep,
                                retained_by_target_block=keep.sum(1), count=count, gain_sum=totals, gain_mean=means,
                                jackknife=np.asarray(replicates), jackknife_counts=np.asarray(denominators),
                                **{name: value for name, value in decomposition(means).items() if not name.startswith('g') or name.startswith('gain')})


def run(tag, tags):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert len(tags) == len(set(tags)) == 4 and tag not in tags
    assert 'pooled' not in tags
    for name in (tag, *tags):
        lex_triples.check_tag(name)
    root = u.ROOT / 'analysis'
    out = root / tag
    out.mkdir(parents=True, exist_ok=False)
    pair_tag = u.read(root / tags[0] / 'config.json')['pairs']
    lex_triples.check_tag(pair_tag)
    pair_root = root / pair_tag
    pair_path = pair_root / 'manifest.json'
    pair_sha = u.sha(pair_path)
    dclm = u.ROOT / 'inputs/dclm'
    selection = lex_triples.verify(pair_root, dclm)
    pair_manifest = u.read(pair_path)
    assert u.sha(pair_path) == pair_sha
    blocks, n = (pair_manifest['config'][name] for name in ('blocks', 'n'))
    assert blocks == 12
    runs = []
    configs = []
    for name in tags:
        cfg, data, identity = read_run(root / name, pair_root, pair_sha, selection, pair_manifest, dclm, u)
        runs.append((identity, data))
        configs.append({key: value for key, value in cfg.items() if key != 'lm'})
    assert all(cfg == configs[0] for cfg in configs)
    for key in ('lm', 'fingerprint'):
        assert len({identity[key] for identity, _ in runs}) == 4
    masks = dict(all=np.ones((blocks, n), dtype=bool), matched_positions=matched_positions(selection['target'], blocks, n))
    write_csv(out / 'support.csv', [dict(subset=name, target_block=b, target_triples=int(mask[b].sum()),
                                         available_triples=n, retained_documents=KINDS * int(mask[b].sum()))
                                    for name, mask in masks.items() for b in range(blocks)])
    effects, diagnostic_rows = [], []
    shared = configs[0]
    for group in shared['groups']:
        report_group(out, group, shared['etas'], runs, masks, blocks, n, effects, diagnostic_rows)
    write_csv(out / 'effects.csv', effects)
    write_csv(out / 'diagnostics.csv', diagnostic_rows)
    inputs = [identity for identity, _ in runs]
    for identity in inputs:
        assert u.sha(identity['path']) == identity['sha256']
    assert u.sha(pair_path) == pair_sha
    assert u.sha(dclm / 'manifest.json') == pair_manifest['input']['manifest_sha256']
    src = out / 'src'
    src.mkdir()
    sources = {}
    for name in (__file__, lex_report.__file__, lex_triples.__file__, lex_pairs.__file__, sae_predict.__file__, u.__file__):
        path = Path(name).resolve()
        sources[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[path.name]
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, config=shared,
                    kinds=['A unseen', 'B earlier y without x→y', 'C earlier x→y'],
                    orientation='g[source kind,target kind]. Positive gain is before minus after NLL.',
                    pooling='Equal LM weight. Within scope, each allowed source-block × retained target-triple incidence has equal weight per cell.',
                    matching='Target-only mask shared by all models and directions: abs(B distance minus C distance) <=32, triple position range <=24.',
                    empty='Zero-count directed cells are NaN. A zero scope denominator gives blank CSV effects. Any unsupported delete-block replicate gives a blank interval.',
                    interval='95% t delete-one-block jackknife. The same block is removed on both axes in all models.',
                    raw_axes='gain_sum and gain_mean: model, source block, target block, source kind, target kind. Pooled gain_sum averages model sums.',
                    jackknife_axes='model, scope, deleted block, contrast; jackknife_counts omit the contrast axis.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_lexical_triple_report', inputs=inputs, sources=sources,
                     pairs=dict(path=str(pair_path), sha256=pair_sha), dclm=pair_manifest['input'], settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('tags', nargs=4)
    args = cli.parse_args()
    run(args.tag, args.tags)
