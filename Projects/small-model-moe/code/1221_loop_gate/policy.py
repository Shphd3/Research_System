"""Fit frozen L8 action teachers and evaluate fixed-budget policies."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


ACTIONS = ('123', '12', '1', '13', '14', '124', 'reuse')
EXPERT_ACTIONS = ACTIONS[:6]
SIZES = {'train': 3072, 'select': 256, 'long': 512}
POSITIONS = 16
PREFIX = 128
TARGET_START = 129
WIDTH = 145
HIDDEN = 384
RIDGE = .1
PROJECTION_SEED = 168
PROJECTION_DIM = 8
BOOT_SEED = 168005
BOOT_DRAWS = 5000
COMMON_COUNT = 100
CHEAP = ('s1', 's2', 's3', 's4', 'b1', 'b2', 'b3', 'b4', 'w1', 'w2', 'w3',
         'entropy', 'shared_gate', 'margin_b34')
EXTRA = ('w2^2', 'w3^2', 'b1-b2', 'b2-b3', 's2-s3', 's3-s4',
         '(b1-b2)^2', '(b2-b3)^2', 'margin_b34^2')
GROUPS = ('cheap', 'history', 'common')
BUCKETS = ('common', 'rare_first', 'rare_seen')
OPTIONS = {'A': (0, 5), 'B': (1, 3, 4)}
C_PLANS = np.array(((1, 1), (2, 0), (0, 2)))
NATIVE = {'A': 0, 'B': 1, 'C': 1, 'read': 0}
CANDIDATES = ('HC_ce', 'HC_kl')
STRONG = ('native', 'simple', 'simple_squared', 'C_ce', 'C_kl', 'X_ce', 'X_kl',
          'R_ce', 'R_kl', 'H_ce', 'H_kl')
ROUTED_COUNTS = np.array([len(action) for action in EXPERT_ACTIONS] + [3])


def load_panel(src, split):
    with np.load(src / f'{split}.npz', allow_pickle=False) as archive:
        panel = {name: archive[name] for name in archive.files}
    count = SIZES[split]
    shape = (count, POSITIONS)
    assert panel['actions'].dtype.kind in 'US' and tuple(panel['actions'].astype(str)) == ACTIONS
    assert panel['ids'].shape == (count, WIDTH) and panel['ids'].dtype.kind in 'iu'
    assert panel['rank'].shape == (*shape, 4) and panel['rank'].dtype.kind in 'iu'
    assert panel['nll'].shape == panel['kl'].shape == (*shape, len(ACTIONS))
    assert panel['hidden'].shape == (*shape, HIDDEN)
    for group in GROUPS:
        names = panel[f'{group}_names']
        assert names.ndim == 1 and names.dtype.kind in 'US'
        assert panel[group].shape == (*shape, len(names))
        assert len(set(names.tolist())) == len(names)
    assert panel['common'].shape[-1] == 8
    return panel


def check_disjoint(seen, split, ids):
    prefixes = {tuple(row) for row in ids[:, :PREFIX].tolist()}
    for previous, other in seen.items():
        if prefixes & other:
            raise ValueError(f'Shared {PREFIX}-token prefix between {previous} and {split}')
    seen[split] = prefixes


def column(panel, group, name):
    index = panel[f'{group}_names'].astype(str).tolist().index(name)
    return panel[group][..., index].astype(np.float64)


def feature_sets(panel, projection):
    base = {name: column(panel, 'cheap', name) for name in CHEAP}
    b12, b23 = base['b1'] - base['b2'], base['b2'] - base['b3']
    extra = (base['w2'] ** 2, base['w3'] ** 2, b12, b23, base['s2'] - base['s3'],
             base['s3'] - base['s4'], b12 ** 2, b23 ** 2, base['margin_b34'] ** 2)
    cheap = np.stack((*base.values(), *extra), axis=-1)
    history = np.concatenate((cheap, panel['history']), axis=-1)
    hidden = panel['hidden'].astype(np.float64)
    names_c = CHEAP + EXTRA
    names_h = names_c + tuple(f'history.{name}' for name in panel['history_names'].astype(str))
    return {
        'C': (cheap, names_c),
        'H': (history, names_h),
        'HC': (np.concatenate((history, panel['common']), axis=-1),
               names_h + tuple(f'common.{name}' for name in panel['common_names'].astype(str))),
        'X': (np.concatenate((cheap, hidden), axis=-1), names_c + tuple(f'hidden.{i}' for i in range(HIDDEN))),
        'R': (np.concatenate((history, hidden @ projection), axis=-1),
              names_h + tuple(f'projection.{i}' for i in range(PROJECTION_DIM))),
    }


def action_delta(loss):
    loss = loss.astype(np.float64)
    return loss[..., :len(EXPERT_ACTIONS)] - loss[..., :1]


def targets(panel):
    ce = action_delta(panel['nll'])
    return {'ce': ce, 'kl': action_delta(panel['kl']), 'sign': np.sign(ce)}


def ridge(features, response, device):
    x = np.asarray(features, dtype=np.float64).reshape(-1, features.shape[-1])
    y = np.asarray(response, dtype=np.float64).reshape(len(x), response.shape[-1])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1.e-9] = 1.
    intercept = y.mean(axis=0)
    standardized = torch.as_tensor((x - mean) / scale, device=device, dtype=torch.float64)
    centered = torch.as_tensor(y - intercept, device=device, dtype=torch.float64)
    gram = (standardized.T @ standardized) / len(x)
    gram.diagonal().add_(RIDGE)
    rhs = (standardized.T @ centered) / len(x)
    coef = torch.linalg.solve(gram, rhs).cpu().numpy()
    return dict(mean=mean, scale=scale, intercept=intercept, coef=coef)


def fit(panel, projection, device):
    response = targets(panel)
    models = {}
    for family, (x, names) in feature_sets(panel, projection).items():
        objectives = ('ce', 'kl', 'sign') if family == 'HC' else ('ce', 'kl')
        joint = ridge(x, np.concatenate([response[key] for key in objectives], axis=-1), device)
        for i, objective in enumerate(objectives):
            columns = slice(i * len(EXPERT_ACTIONS), (i + 1) * len(EXPERT_ACTIONS))
            models[f'{family}_{objective}'] = dict(
                mean=joint['mean'], scale=joint['scale'], intercept=joint['intercept'][columns],
                coef=joint['coef'][:, columns], names=np.asarray(names),
                **{'lambda': RIDGE}, n_train=x.shape[0] * x.shape[1])
    return models


def predict(models, features):
    predicted = {}
    for method, model in models.items():
        x, names = features[method.split('_', 1)[0]]
        np.testing.assert_array_equal(names, model['names'])
        predicted[method] = ((x - model['mean']) / model['scale']) @ model['coef'] + model['intercept']
    return predicted


def decide(task, cost):
    """Return action indices from label-free costs in original document order."""
    if task in OPTIONS:
        options = np.asarray(OPTIONS[task])
        return options[np.take(cost, options, axis=-1).argmin(axis=-1)]
    assert task == 'C'
    pairs = cost.reshape(-1, 2, *cost.shape[1:])
    left = np.take(pairs[:, 0], C_PLANS[:, 0], axis=-1)
    right = np.take(pairs[:, 1], C_PLANS[:, 1], axis=-1)
    plan = C_PLANS[(left + right).argmin(axis=-1)]
    return plan.swapaxes(1, 2).reshape(cost.shape[:2])


def read_decision(qangle):
    paired = qangle.reshape(-1, 2, qangle.shape[1])
    first = paired[:, 0] >= paired[:, 1]
    return np.stack((np.where(first, 0, 6), np.where(first, 6, 0)), axis=1).reshape(qangle.shape)


def low_costs(panel, task):
    if task in OPTIONS:
        raw = [column(panel, 'cheap', f's{i}') for i in range(1, 5)]
        return {'simple': -np.stack([sum(raw[int(digit) - 1] for digit in action)
                                     for action in EXPERT_ACTIONS], axis=-1)}
    w2, w3 = (column(panel, 'cheap', name) for name in ('w2', 'w3'))

    def costs(second, third):
        out = np.zeros((*second.shape, len(EXPERT_ACTIONS)), dtype=np.float64)
        out[..., 1] = third
        out[..., 2] = second + third
        return out

    return {'simple': costs(w2, w3), 'simple_squared': costs(w2 ** 2, w3 ** 2)}


def actual_actions(panel, predictions):
    shape = panel['cheap'].shape[:2]
    policies = {}
    for task in ('A', 'B', 'C'):
        methods = dict(native=np.full(shape, NATIVE[task], dtype=np.int8))
        methods.update({key: decide(task, value) for key, value in low_costs(panel, task).items()})
        methods.update({key: decide(task, value) for key, value in predictions.items()})
        policies[task] = methods
    policies['read'] = dict(all_read=np.full(shape, 0, dtype=np.int8),
                            all_reuse=np.full(shape, 6, dtype=np.int8),
                            qangle=read_decision(column(panel, 'history', 'qangle')))
    return policies


def replay(nll, action_index):
    """Replay saved fixed actions against the E167 NLL table."""
    return np.take_along_axis(nll, action_index[..., None], axis=-1)[..., 0].astype(np.float64)


def random_expectation(task, nll):
    if task in OPTIONS:
        return np.take(nll, OPTIONS[task], axis=-1).mean(axis=-1, dtype=np.float64)
    if task == 'read':
        return np.take(nll, (0, 6), axis=-1).mean(axis=-1, dtype=np.float64)
    assert task == 'C'
    pairs = nll.reshape(-1, 2, *nll.shape[1:])
    left = np.take(pairs[:, 0], C_PLANS[:, 0], axis=-1).mean(axis=-1, dtype=np.float64)
    right = np.take(pairs[:, 1], C_PLANS[:, 1], axis=-1).mean(axis=-1, dtype=np.float64)
    return np.stack((left, right), axis=1).reshape(nll.shape[:2])


def bucket_masks(train_ids, ids):
    gold = ids[:, TARGET_START:WIDTH]
    counts = np.bincount(train_ids.astype(np.int64).ravel(), minlength=int(gold.max()) + 1)
    common = counts[gold] >= COMMON_COUNT
    visible = np.arange(WIDTH)[None, :] < np.arange(TARGET_START, WIDTH)[:, None]
    seen = ((gold[..., None] == ids[:, None, :]) & visible).any(axis=-1)
    return dict(common=common, rare_first=~common & ~seen, rare_seen=~common & seen)


def bootstrap_weights(docs):
    pairs = docs // 2
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(pairs, np.full(pairs, 1. / pairs), size=BOOT_DRAWS) / pairs


def paired_intervals(values, weights):
    pair_means = values.reshape(-1, 2, values.shape[1], values.shape[2]).mean(axis=(1, 2))
    return np.quantile(weights @ pair_means, (.025, .975), axis=0)


def measure(task, split, nll, actual, buckets, chosen=None, weights=None):
    actions = dict(actual)
    if task != 'read':
        actions['oracle_nll'] = decide(task, nll)
    losses = {method: replay(nll, index) for method, index in actions.items()}
    losses['random_expected'] = random_expectation(task, nll)
    native = nll[..., NATIVE[task]].astype(np.float64)
    full = nll[..., 0].astype(np.float64)
    strong = losses[chosen['strong']] if chosen is not None else None
    names = tuple(losses)
    native_ci = strong_ci = None
    if weights is not None:
        delta_native = np.stack([loss - native for loss in losses.values()], axis=-1)
        native_ci = paired_intervals(delta_native, weights)
        if strong is not None:
            delta_strong = np.stack([loss - strong for loss in losses.values()], axis=-1)
            strong_ci = paired_intervals(delta_strong, weights)

    rows = []
    for i, method in enumerate(names):
        loss = losses[method]
        labels = []
        if chosen is not None:
            labels = [label for label, name in chosen.items() if name == method]
        row = dict(task=task, split=split, method=method, selected_as='+'.join(labels),
                   kind=('expectation' if method == 'random_expected' else
                         'oracle_unavailable_at_inference' if method == 'oracle_nll' else 'fixed'),
                   docs=loss.shape[0], tokens=loss.size, ce=loss.mean(),
                   delta_native=(loss - native).mean(), delta_123=(loss - full).mean())
        if strong is not None:
            row['delta_strong'] = (loss - strong).mean()
        if native_ci is not None:
            row['native_lo'], row['native_hi'] = native_ci[:, i]
        if strong_ci is not None:
            row['strong_lo'], row['strong_hi'] = strong_ci[:, i]
        if method in actions:
            index = actions[method]
            row['routed_experts'] = ROUTED_COUNTS[index].mean()
            row['experts_including_shared'] = row['routed_experts'] + 1.
            row['switch_rate'] = (index != NATIVE[task]).mean()
            if task in ('C', 'read'):
                paired = index.reshape(-1, 2, index.shape[1])
                row['pair_switch_rate'] = (paired != NATIVE[task]).any(axis=1).mean()
            if task == 'read':
                row['read_rate'] = (index == 0).mean()
            counts = np.bincount(index.ravel(), minlength=len(ACTIONS))
            row.update({f'action_{action}_n': n for action, n in zip(ACTIONS, counts, strict=True)})
        for bucket, mask in buckets.items():
            n = int(mask.sum())
            total = loss[mask].sum()
            delta = (loss[mask] - native[mask]).sum()
            row.update({f'{bucket}_n': n, f'{bucket}_ce_sum': total, f'{bucket}_delta_native_sum': delta,
                        f'{bucket}_ce': total / n if n else None,
                        f'{bucket}_delta_native': delta / n if n else None})
        rows.append(row)
    return rows


def select_methods(rows):
    means = {(row['task'], row['method']): row['ce'] for row in rows}
    selected = {}
    for task in ('A', 'B', 'C'):
        reference = tuple(method for method in STRONG if method != 'simple_squared' or task == 'C')
        selected[task] = dict(candidate=min(CANDIDATES, key=lambda method: means[task, method]),
                              strong=min(reference, key=lambda method: means[task, method]))
    return selected


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def save_npz(path, arrays):
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def save_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_actions(path, ids, policies, nll):
    docs = np.arange(len(ids))
    arrays = dict(ids=ids, document_index=docs, article_pairs=docs.reshape(-1, 2),
                  target_columns=np.arange(TARGET_START, WIDTH), actions=np.asarray(ACTIONS))
    arrays.update({f'{task}_{method}': index for task, methods in policies.items() for method, index in methods.items()})
    arrays.update({f'{task}_oracle_nll': decide(task, nll) for task in ('A', 'B', 'C')})
    save_npz(path, arrays)


def settings(args):
    return dict(src=str(args.src.resolve()), panel=str(args.panel.resolve()), panels=SIZES, positions=POSITIONS,
                action_order=ACTIONS, target_columns=[TARGET_START, WIDTH], prefix_tokens=PREFIX,
                streams='Original row order, adjacent document pairs, matched columns', cheap_columns=CHEAP,
                extra_columns=EXTRA, feature_families=dict(C='cheap', H='C+history', HC='H+common',
                                                        X='C+hidden', R='H+projected hidden'),
                projection=dict(seed=PROJECTION_SEED, width=PROJECTION_DIM, scale='1/sqrt(hidden width)'),
                hidden_width=HIDDEN, std_floor=1.e-9, ridge_lambda=RIDGE, fit_dtype='torch.float64 CUDA',
                target_delta='action minus 123, with an additional CE sign target for HC',
                baseline_indices=NATIVE, option_indices=OPTIONS, c_plan_indices=C_PLANS.tolist(),
                simple='A/B maximize summed raw sigmoid; C minimizes dropped original Top3 weight',
                simple_squared='C minimizes dropped squared original Top3 weight',
                random='Uniform over the feasible actions or pair plans',
                attention_rule='Higher pre-read qangle reads again, ties favor first document',
                tie='First action or plan in declared order', candidate_order=CANDIDATES, strong_order=STRONG,
                selection='Lowest observed mean NLL on select', common_count=COMMON_COUNT,
                bootstrap=dict(seed=BOOT_SEED, draws=BOOT_DRAWS, unit='adjacent article pair',
                               quantiles=[.025, .975], panel='long'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / 'settings.json', settings(args))

    seen = {}
    train = load_panel(args.src, 'train')
    check_disjoint(seen, 'train', train['ids'])
    corpus = np.load(args.panel / 'train_384.npy', mmap_mode='r', allow_pickle=False)[:SIZES['train'], :WIDTH]
    np.testing.assert_array_equal(corpus, train['ids'])
    save_npz(args.out / 'train_stream.npz', dict(ids=train['ids'], document_index=np.arange(SIZES['train']),
                                               target_columns=np.arange(TARGET_START, WIDTH)))
    projection = np.random.default_rng(PROJECTION_SEED).normal(size=(HIDDEN, PROJECTION_DIM)) / np.sqrt(HIDDEN)
    torch.cuda.reset_peak_memory_stats()
    fit_started = perf_counter()
    models = fit(train, projection, 'cuda')
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - fit_started
    peak = torch.cuda.max_memory_allocated()
    params = {key: value['coef'].size + value['intercept'].size for key, value in models.items()}
    save_npz(args.out / 'fit.npz', dict(projection=projection, actions=np.asarray(EXPERT_ACTIONS),
                                      **{f'{key}__{field}': value for key, model in models.items()
                                         for field, value in model.items()}))
    del train

    def prepare(split):
        panel = load_panel(args.src, split)
        check_disjoint(seen, split, panel['ids'])
        predictions = predict(models, feature_sets(panel, projection))
        policies = actual_actions(panel, predictions)
        save_actions(args.out / f'{split}_actions.npz', panel['ids'], policies, panel['nll'])
        return panel['nll'], policies, bucket_masks(corpus, panel['ids'])

    select_nll, select_actions, select_buckets = prepare('select')
    preselection = [row for task in ('A', 'B', 'C')
                    for row in measure(task, 'select', select_nll, select_actions[task], select_buckets)]
    save_csv(args.out / 'select_before_choice.csv', preselection)
    selected = select_methods(preselection)
    select_seconds = perf_counter() - started
    save_json(args.out / 'selection.json', dict(panel='select', choices=selected))

    long_nll, long_actions, long_buckets = prepare('long')
    weights = bootstrap_weights(len(long_nll))
    rows, read_rows = [], []
    for split, nll, actions, buckets, boot in (
            ('select', select_nll, select_actions, select_buckets, None),
            ('long', long_nll, long_actions, long_buckets, weights)):
        for task in ('A', 'B', 'C'):
            rows.extend(measure(task, split, nll, actions[task], buckets, selected[task], boot))
        read_rows.extend(measure('read', split, nll, actions['read'], buckets, weights=boot))
    save_csv(args.out / 'metrics.csv', rows)
    save_csv(args.out / 'read_metrics.csv', read_rows)
    elapsed = perf_counter() - started
    save_json(args.out / 'receipt.json', dict(model_source=str(args.src.resolve()), parameters=params,
                                             total_parameters=sum(params.values()), peak_gpu_bytes=peak,
                                             fit_seconds=fit_seconds, seconds_through_selection=select_seconds,
                                             total_seconds=elapsed))
    by_method = {(row['task'], row['split'], row['method']): row['ce'] for row in rows}
    print(f'model_source={args.src.resolve()} peak_gpu_bytes={peak} parameters={sum(params.values())} '
          f'fit_seconds={fit_seconds:.3f} total_seconds={elapsed:.3f}', flush=True)
    print('task candidate strong select_ce(candidate,strong) long_ce(candidate,strong)', flush=True)
    for task, choice in selected.items():
        candidate, strong = choice['candidate'], choice['strong']
        means = [by_method[task, split, name] for split in ('select', 'long') for name in (candidate, strong)]
        print(f'{task} {candidate} {strong} ' + ' '.join(f'{ce:.6f}' for ce in means), flush=True)


if __name__ == '__main__':
    main()
