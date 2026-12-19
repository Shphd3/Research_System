"""Evaluate prefix-only update policies on held lexical target blocks."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy
from scipy.linalg import solve

import lex_pairs
import lex_report
import lex_triple_report as report
import lex_triples
import sae_predict


BLOCKS, N, KINDS = 12, 24, lex_triples.KINDS
ETAS = (.01, .03, .09)
TASKS = (*(('qk', eta) for eta in ETAS), *((group, .03) for group in ('v', 'ffn', 'router')))
DESIGNS = ('P', 'PH', 'PS', 'PA', 'PR', 'PD', 'PHDS', 'PHDSA', 'PHDSR')
ACTIONS = ('A', 'B', 'C')
POLICIES = (*DESIGNS, *('always_' + action for action in ACTIONS), 'constant', 'type', 'individual')
COMPARISONS = (('PHDSA', 'PHDS'), ('PHDSA', 'PHDSR'),
               *((name, base) for name in DESIGNS for base in ('constant', 'P') if name != base),
               ('type', 'PHDS'))
RIDGE, SEED, DRAWS = 10., 121818, 20_000


def prefix_stats(prefix):
    """NumPy equivalent of the six natural gain statistics at the last query."""
    pos = len(prefix) - 1
    previous = np.flatnonzero(prefix[:-1] == prefix[-1])
    count = len(previous)
    age = np.float32(1) / np.float32(pos - previous[-1]) if count else np.float32(0)
    pairs = np.count_nonzero((prefix[1:-1] == prefix[-1]) & (prefix[:-2] == prefix[-2])) if pos else 0
    agree = count >= 2 and prefix[previous[-1] + 1] == prefix[previous[-2] + 1]
    return np.array((count > 0, np.log1p(np.float32(count)), age, pairs,
                     np.log1p(np.float32(pos)), agree), dtype=np.float32)


def prefix_matrix(train, lines, positions, counts):
    stats = np.stack([prefix_stats(train[line, :pos + 1])
                      for line, pos in zip(lines, positions, strict=True)])
    return np.column_stack((stats, np.log1p(counts.astype(np.float64))))


def verify_target_ids(selection, blocks, n):
    by_block = [set() for _ in range(blocks)]
    for split in lex_triples.SPLITS:
        rows = selection[split]
        shape = (blocks, KINDS, n)
        for key in ('token', 'target'):
            values = rows[key].reshape(shape)
            np.testing.assert_array_equal(values, np.repeat(values[:, :1], KINDS, axis=1))
        for b, targets in enumerate(rows['target'].reshape(shape)[:, 0]):
            by_block[b].update(targets.tolist())
    # The archived assignment is by current x. Verify disjoint y explicitly.
    assert len(set.union(*by_block)) == sum(map(len, by_block)), 'Target token reused across blocks'


def fold_gains(effects, held):
    """Average allowed source blocks separately for each target block and action.

    Input axes are task, source block, action, target block, kind, sample.
    Output axes are target document, task, action.
    """
    blocks = effects.shape[1]
    source = np.arange(blocks)
    allowed = (source[None, :] != source[:, None]) & (source[None, :] != held)
    count = allowed.sum(axis=1)
    gains = []
    for b in range(blocks):
        target_effects = effects[:, :, :, b]
        mean = target_effects[:, allowed[b]].mean(axis=1, dtype=np.float64)
        gains.append(mean.transpose(2, 3, 0, 1))
    return np.concatenate([g.reshape(-1, *g.shape[-2:]) for g in gains]), count


def center_kernel(gram, train, test):
    within = gram[np.ix_(train, train)]
    cross = gram[np.ix_(test, train)]
    center = within.mean(axis=0)
    overall = center.mean()
    within = within - center[:, None] - center + overall
    cross = cross - cross.mean(axis=1, keepdims=True) - center + overall
    scale = within.diagonal().mean()
    assert scale > 0, 'View has no training variance'
    return within / scale, cross / scale, scale


def project(gains):
    return gains - gains.mean(axis=-1, keepdims=True)


def fit_design(kernels, design, labels, intercept):
    within = sum(kernels[view][0] for view in design) / len(design)
    cross = sum(kernels[view][1] for view in design) / len(design)
    within.flat[::len(within) + 1] += RIDGE
    rhs = (labels - intercept).reshape(len(labels), -1)
    weights = solve(within, rhs, assume_a='pos')
    return (cross @ weights).reshape(len(cross), *intercept.shape) + intercept


def policies_oof(views, effects, block, kind):
    """Fit each design once per fold with every task and action as RHS columns."""
    n_tasks = len(effects)
    actual = np.empty((len(block), n_tasks, KINDS))
    pred = np.empty((len(POLICIES), *actual.shape))
    source_counts, intercepts, centers, bases, scales = [], [], [], [], []
    grams = {name: value @ value.T for name, value in views.items()}
    for held in range(effects.shape[1]):
        train = np.flatnonzero(block != held)
        test = np.flatnonzero(block == held)
        gains, counts = fold_gains(effects, held)
        labels = project(gains[train])
        intercept = labels.mean(axis=0)
        np.testing.assert_allclose(intercept, project(gains[train].mean(axis=0)), atol=1e-12, rtol=0)
        center, basis = lex_report.pca16(views['H'][train])
        coords = (views['H'] - center) @ basis
        kernels = {name: center_kernel(gram, train, test)
                   for name, gram in dict(grams, D=coords @ coords.T).items()}
        predictions = [fit_design(kernels, design, labels, intercept) for design in DESIGNS]
        predictions.extend(np.broadcast_to(project(row), gains[test].shape) for row in np.eye(KINDS))
        predictions.append(np.broadcast_to(intercept, gains[test].shape))
        by_type = np.stack([labels[kind[train] == k].mean(axis=0) for k in range(KINDS)])
        predictions.extend((by_type[kind[test]], project(gains[test])))
        pred[:, test] = np.stack(predictions)
        actual[test] = gains[test]
        source_counts.append(counts)
        intercepts.append(intercept)
        centers.append(center)
        bases.append(basis)
        scales.append([kernels[name][2] for name in (*views, 'D')])
    assert np.isfinite(pred).all() and np.isfinite(actual).all()
    choice = pred.argmax(axis=-1)
    gain = np.take_along_axis(actual[None], choice[..., None], axis=-1)[..., 0]
    return dict(actual=actual, pred=pred, choice=choice, gain=gain, source_counts=np.stack(source_counts),
                intercept=np.stack(intercepts), pca_center=np.stack(centers), pca_basis=np.stack(bases),
                scale_views=np.array([*views, 'D']), kernel_scale=np.asarray(scales))


def contrast_columns(values):
    return {f'{right}_minus_{left}': float(values[j] - values[i])
            for i, j in ((0, 1), (0, 2), (1, 2)) for left, right in [(ACTIONS[i], ACTIONS[j])]}


def raw_rows(identity, target, result, matched):
    constant = result['gain'][POLICIES.index('constant')]
    for j, (group, eta) in enumerate(TASKS):
        for i, name in enumerate(POLICIES):
            for d, (block, kind, sample) in enumerate(zip(target['block'], target['kind'], target['sample'], strict=True)):
                actual, pred = result['actual'][d, j], result['pred'][i, d, j]
                gain = result['gain'][i, d, j]
                yield dict(**identity, group=group, eta=eta, target_block=int(block), kind=ACTIONS[kind],
                           triple=int(sample), line=int(target['line'][d]), pos=int(target['pos'][d]),
                           x=int(target['token'][d]), y=int(target['target'][d]), matched=bool(matched[block, sample]),
                           source_blocks=int(result['source_counts'][block, block]), policy=name,
                           choice=ACTIONS[result['choice'][i, d, j]], gain=float(gain),
                           gain_minus_constant=float(gain - constant[d, j]),
                           **{f'actual_{a}': float(v) for a, v in zip(ACTIONS, actual, strict=True)},
                           **{f'pred_{a}': float(v) for a, v in zip(ACTIONS, pred, strict=True)},
                           **{'actual_' + key: value for key, value in contrast_columns(actual).items()},
                           **{'pred_' + key: value for key, value in contrast_columns(pred).items()})


def mean_or_blank(total, count):
    return float(total / count) if count else None


def score_blocks(result, keep):
    """Return sufficient statistics by policy, task and held block."""
    blocks, n = keep.shape
    pred = result['pred'].reshape(len(POLICIES), blocks, KINDS, n, len(TASKS), KINDS)
    actual = result['actual'].reshape(blocks, KINDS, n, len(TASKS), KINDS)
    choice = result['choice'].reshape(pred.shape[:-1])
    gain = result['gain'].reshape(choice.shape)
    gap = pred[..., 2] - pred[..., 0]
    rank = (gap[:, :, 2] > gap[:, :, 0]) + .5 * (gap[:, :, 2] == gap[:, :, 0])
    mask = keep[:, None, :, None]
    return dict(n=KINDS * keep.sum(1), triples=keep.sum(1),
                actual=np.where(mask[..., None], actual, 0).sum(axis=(1, 2)),
                pred=np.where(mask[..., None], pred, 0).sum(axis=(2, 3)),
                choices=np.stack([((choice == k) & mask).sum(axis=(2, 3)) for k in range(KINDS)], axis=-1),
                gain=np.where(mask, gain, 0).sum(axis=(2, 3)),
                rank=np.where(keep[..., None], rank, 0).sum(axis=2))


def summary_rows(identity, stats, subset, folds):
    blocks = len(stats['n'])
    selections = [(b, slice(b, b + 1)) for b in range(blocks)] if folds else [('all', slice(None))]
    const = POLICIES.index('constant')
    for b, use in selections:
        n, triples = (int(stats[key][use].sum()) for key in ('n', 'triples'))
        for j, (group, eta) in enumerate(TASKS):
            actual = stats['actual'][use, j].sum(axis=0)
            for i, policy in enumerate(POLICIES):
                pred = stats['pred'][i, use, j].sum(axis=0)
                gain = stats['gain'][i, use, j].sum()
                counts = stats['choices'][i, use, j].sum(axis=0)
                yield dict(**identity, subset=subset, target_block=b, group=group, eta=eta, policy=policy,
                           n=n, triples=triples, gain=mean_or_blank(gain, n),
                           gain_minus_constant=mean_or_blank(gain - stats['gain'][const, use, j].sum(), n),
                           rank_C_over_A=mean_or_blank(stats['rank'][i, use, j].sum(), triples),
                           **{f'choice_{a}': float(v) for a, v in zip(ACTIONS, counts, strict=True)},
                           **{f'actual_{a}': mean_or_blank(v, n) for a, v in zip(ACTIONS, actual, strict=True)},
                           **{f'pred_{a}': mean_or_blank(v, n) for a, v in zip(ACTIONS, pred, strict=True)},
                           **{'actual_' + key: mean_or_blank(v, n) for key, v in contrast_columns(actual).items()},
                           **{'pred_' + key: mean_or_blank(v, n) for key, v in contrast_columns(pred).items()})


def paired_interval(block_sums, counts, draws):
    support = counts[draws].sum(axis=1)
    valid = support > 0
    samples = block_sums[draws[valid]].sum(axis=1) / support[valid]
    lo, hi = np.percentile(samples, (2.5, 97.5)) if len(samples) else (None, None)
    return lo, hi, int(valid.sum())


def paired_rows(by_model, counts, subset, draws):
    n = int(counts.sum())
    tags = tuple(by_model)
    for j, (group, eta) in enumerate(TASKS):
        for name, base in COMPARISONS:
            i, k = POLICIES.index(name), POLICIES.index(base)
            delta = np.stack([item['gain'][i, :, j] - item['gain'][k, :, j] for item in by_model.values()])
            model_means = [mean_or_blank(value, n) for value in delta.sum(axis=1)]
            pooled = delta.mean(axis=0)
            lo, hi, supported = paired_interval(pooled, counts, draws)
            yield dict(subset=subset, group=group, eta=eta, policy=name, base_policy=base, n=n,
                       blocks=len(counts), supported_blocks=int(np.count_nonzero(counts)),
                       gain_difference=mean_or_blank(pooled.sum(), n), lower=lo, upper=hi,
                       bootstrap_seed=SEED, bootstrap_draws=len(draws), supported_draws=supported,
                       positive_models=sum(value is not None and value > 0 for value in model_means),
                       negative_models=sum(value is not None and value < 0 for value in model_means),
                       tied_models=sum(value == 0 for value in model_means),
                       **{f'delta_{tag}': value for tag, value in zip(tags, model_means, strict=True)})


def source_rows(identity, counts):
    blocks = len(counts)
    for fold, b in np.ndindex(blocks, blocks):
        sources = [s for s in range(blocks) if s not in (fold, b)]
        assert len(sources) == counts[fold, b]
        yield dict(**identity, fold=fold, target_block=b, split='test' if b == fold else 'train',
                   source_blocks=len(sources), source_directions=KINDS * len(sources),
                   included_blocks=' '.join(map(str, sources)))


def run(destination, tags):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert len(tags) == len(set(tags)) == 4 and 'pooled' not in tags and destination not in tags
    for name in (destination, *tags):
        lex_triples.check_tag(name)
    root, dclm = u.ROOT / 'analysis', u.ROOT / 'inputs/dclm'
    out = root / destination
    out.mkdir(exist_ok=False)
    pair_tag = u.read(root / tags[0] / 'config.json')['pairs']
    lex_triples.check_tag(pair_tag)
    pair_root = root / pair_tag
    pair_path = pair_root / 'manifest.json'
    pair_sha = u.sha(pair_path)
    selection = lex_triples.verify(pair_root, dclm)
    pair_manifest = u.read(pair_path)
    assert u.sha(pair_path) == pair_sha
    pair_cfg = pair_manifest['config']
    assert (pair_cfg['blocks'], pair_cfg['n']) == (BLOCKS, N)
    verify_target_ids(selection, BLOCKS, N)
    train = np.load(dclm / 'train.npy', mmap_mode='r', allow_pickle=False)
    target = selection['target']
    matched = report.matched_positions(target, BLOCKS, N)
    masks = dict(all=np.ones_like(matched), matched_positions=matched)
    prefix = prefix_matrix(train, target['line'], target['pos'], target['token_count'])
    inputs, configs, folds, summaries, sources_table = [], [], [], [], []
    by_subset = {name: {} for name in masks}
    for tag in tags:
        run_root = root / tag
        cfg, data, origin = report.read_run(run_root, pair_root, pair_sha, selection, pair_manifest, dclm, u)
        assert cfg['hook'] == 'G' and tuple(cfg['etas']) == ETAS and set(cfg['groups']) == set(lex_report.GROUP_PREFIX)
        configs.append({key: val for key, val in cfg.items() if key != 'lm'})
        assert configs[-1] == configs[0]
        assert all(origin[key] not in {item[key] for item in inputs} for key in ('lm', 'fingerprint'))
        inputs.append(origin)
        manifest = u.read(Path(origin['path']))
        target_path = run_root / 'target.npz'
        assert u.sha(target_path) == manifest['files']['target.npz']
        rows = sae_predict.load_arrays(target_path)
        for key, values in target.items():
            np.testing.assert_array_equal(rows[key], values)
        size = BLOCKS * KINDS * N
        assert rows['G'].shape == (size, 256) and rows['scores'].shape == (size, 4)
        for name in ('sae', 'random'):
            idx, val = rows[name + '_idx'], rows[name + '_values']
            assert idx.shape == val.shape == (size, 16) and idx.dtype.kind in 'iu'
            assert ((0 <= idx) & (idx < lex_report.WIDTH)).all() and (val >= 0).all()
            assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
        views = dict(P=prefix, H=rows['G'].astype(np.float64), S=lex_report.row_center(rows['scores']),
                     A=lex_report.dense_code(rows, 'sae'), R=lex_report.dense_code(rows, 'random'))
        effects = np.stack([data[group]['improvement'][:, ETAS.index(eta)].reshape(BLOCKS, KINDS, BLOCKS, KINDS, N)
                            for group, eta in TASKS])
        result = policies_oof(views, effects, target['block'], target['kind'])
        identity = dict(tag=tag, lm=cfg['lm'])
        dest = out / tag
        dest.mkdir()
        lex_report.write_csv(dest / 'predictions.csv', raw_rows(identity, target, result, matched))
        np.savez_compressed(dest / 'predictions.npz', **result, policy=POLICIES, action=ACTIONS,
                            group=[group for group, _ in TASKS], eta=[eta for _, eta in TASKS],
                            matched=matched, prefix=prefix, **{key: target[key] for key in
                            ('line', 'index', 'block', 'kind', 'sample', 'pos', 'token', 'target')})
        sources_table.extend(source_rows(identity, result['source_counts']))
        for subset, keep in masks.items():
            stats = score_blocks(result, keep)
            by_subset[subset][tag] = stats
            folds.extend(summary_rows(identity, stats, subset, folds=True))
            summaries.extend(summary_rows(identity, stats, subset, folds=False))
    draws = np.random.default_rng(SEED).integers(BLOCKS, size=(DRAWS, BLOCKS))
    paired = []
    for subset, models in by_subset.items():
        members = list(models.values())
        counts = members[0]['n']
        pooled = {key: np.mean([m[key] for m in members], axis=0) for key in members[0]}
        identity = dict(tag='pooled', lm='equal_weight_four')
        folds.extend(summary_rows(identity, pooled, subset, folds=True))
        summaries.extend(summary_rows(identity, pooled, subset, folds=False))
        paired.extend(paired_rows(models, counts, subset, draws))
    for name, table in (('source_counts', sources_table), ('folds', folds), ('summary', summaries), ('paired', paired)):
        lex_report.write_csv(out / (name + '.csv'), table)
    np.save(out / 'bootstrap_blocks.npy', draws)
    src = out / 'src'
    src.mkdir()
    paths = [Path(name).resolve() for name in (__file__, report.__file__, lex_report.__file__, lex_triples.__file__,
                                              lex_pairs.__file__, sae_predict.__file__, u.__file__)]
    # Archive the prefix definition used by the parity test without importing model code.
    paths.append(Path(__file__).resolve().with_name('nat_gain.py'))
    sources = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(path) == u.sha(src / path.name) == sources[path.name]
    for item in inputs:
        manifest_path = Path(item['path'])
        manifest = u.read(manifest_path)
        assert u.sha(manifest_path) == item['sha256']
        u.check_files(manifest_path.parent, manifest['files'])
        assert u.sha(manifest_path) == item['sha256']
    assert u.sha(pair_path) == pair_sha
    u.check_files(pair_root, pair_manifest['files'])
    assert lex_pairs._input_identity(dclm, u) == pair_manifest['input']
    exclusion = pair_manifest['exclusion']
    assert u.sha(root / exclusion['tag'] / 'manifest.json') == exclusion['manifest_sha256']
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, scipy=scipy.__version__,
                    config=configs[0], tasks=TASKS, primary=['qk', .03], designs=DESIGNS,
                    ridge=RIDGE, seed=SEED, draws=DRAWS, actions=ACTIONS,
                    gain='Before minus after NLL averaged over source blocks excluding the target block and held fold.',
                    target='Center each training document across actions. Fit the train mean as an unpenalized intercept.',
                    features='P uses six causal prefix statistics and log1p current-token frequency. H is G. S centers raw router scores across experts. A and R are frozen Top16 codes. D is train PCA16 of G.',
                    kernel='Center each view using training rows and divide by the centered training Gram mean diagonal. Average normalized Grams and add 10 to the training diagonal.',
                    benchmarks='Type and individual are privileged. Fixed-action scores are centered one-hot vectors for choice and rank. Argmax ties choose the first action.',
                    rank='Within each target triple compare predicted C-minus-A on C versus A. Ties count as half.',
                    matched='Identical target-only mask for all policies and models. The mask changes evaluation only.',
                    intervals='95% paired held-block percentile intervals conditional on the fitted fold policies. Equal model weight and retained document weighting. Zero-support draws are omitted.',
                    axes='actual is document, task, action. pred adds leading policy. source_counts is held fold, target block.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_lexical_policy', settings=settings, sources=sources, inputs=inputs,
                     pairs=dict(path=str(pair_path), sha256=pair_sha), exclusion=exclusion, dclm=pair_manifest['input']))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination')
    parser.add_argument('tags', nargs=4)
    args = parser.parse_args()
    run(args.destination, args.tags)
