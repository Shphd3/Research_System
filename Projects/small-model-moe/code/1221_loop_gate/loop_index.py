"""E168L teacher replay for choosing the second routed expert from prior-loop state."""

import argparse
import os
from pathlib import Path
import sys
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import observe
import policy


BATCH = 32
WIDTH = 16
EXPERTS = 224
PENALTY = 128.
ACTIONS = policy.OPTIONS['B']
TEACHERS = ('ce', 'kl')
SOURCES = ('x7', 'x8', 'c7', 'c8')
TRUE = ('c7_ce', 'c7_kl')
EVAL_SWAP = 'c7_eval_swap'
VARIANTS = {'c7': ('c7', 'identity', False), 'x7': ('x7', 'identity', False),
            'x8': ('x8', 'identity', False), 'c8': ('c8', 'identity', False),
            'c7_rank': ('c7', 'rank', False), 'c7_train_eval_swap': ('c7', 'identity', True)}


def capture_with_snapshot(net, forward, tokens):
    """Capture original shared outputs and return the same forward's snapshot."""
    ffn = net.ffn
    stage = net.shared_stage_map[7]
    assert net.shared_stage_map[8] == stage
    captured = {7: {}, 8: {}}
    active = None
    xf = None
    shape = tokens.shape

    def begin(_module, args):
        nonlocal active, xf
        active = None
        xf = args[0]

    def routed(t):
        def hook(_module, _args, output):
            nonlocal active
            active = t
            captured[t]['x'] = xf[:, observe.P:]
            captured[t]['scores'] = output.reshape(*shape, ffn.E)[:, observe.P:].float().sigmoid()
        return hook

    def shared_gate(t):
        def hook(_module, _args, output):
            captured[t]['gate'] = output.reshape(*shape)[:, observe.P:].sigmoid()
        return hook

    def shared_down(_module, _args, output):
        if active is not None:
            captured[active]['projected'] = output.reshape(*shape, output.size(-1))[:, observe.P:]

    with ExitStack() as hooks:
        hooks.enter_context(ffn.register_forward_pre_hook(begin))
        hooks.enter_context(ffn.sh_w2_list[stage].register_forward_hook(shared_down))
        for t in (7, 8):
            hooks.enter_context(ffn.gates[t].register_forward_hook(routed(t)))
            hooks.enter_context(ffn.sh_gate[t].register_forward_hook(shared_gate(t)))
        snapshot = forward(net, tokens)
    for entry in captured.values():
        entry['c'] = entry.pop('projected') * entry['gate'].unsqueeze(-1)
    return captured, snapshot


def capture(net, forward, tokens):
    """Capture original projected shared outputs and the scalars actually applied to them."""
    captured, _ = capture_with_snapshot(net, forward, tokens)
    return captured


def x8_diagnostics(native, suffix, teacher_half):
    assert np.isfinite(native).all(), 'Non-finite native L8 FFN input'
    assert np.isfinite(suffix).all(), 'Non-finite suffix-replayed L8 FFN input'
    native_mismatch = int(np.count_nonzero(native.astype(np.float16) != teacher_half))
    suffix_fp64 = suffix.astype(np.float64)
    delta = native.astype(np.float64) - suffix_fp64
    return dict(x8_half_exact=bool(np.array_equal(suffix.astype(np.float16), teacher_half)),
                native_x8_half_exact=native_mismatch == 0,
                native_x8_half_mismatch_count=native_mismatch, native_x8_half_total=native.size,
                x8_native_vs_suffix_max_abs=float(np.max(np.abs(delta))),
                x8_native_vs_suffix_mean_abs=float(np.mean(np.abs(delta))),
                x8_native_vs_suffix_relative_rms=float(np.sqrt(np.mean(delta ** 2) / np.mean(suffix_fp64 ** 2))))


def collect(net, forward, panel):
    device = net.ffn.expert_bias.device
    bias = net.ffn.expert_bias.clone()
    ema = net.ffn.usage_ema.clone()
    parts = {key: [] for key in (*SOURCES, 'gate7', 'rank7', 'rank8', 'gate8', 'scores8')}
    suffix_parts = []
    started = perf_counter()
    for start in range(0, len(panel['ids']), BATCH):
        ids = panel['ids'][start:start + BATCH, :-1]
        x = torch.tensor(ids, device=device, dtype=torch.long)
        result, snapshot = capture_with_snapshot(net, forward, x)
        z, history, _k, _v, _r7, r8, _ref8, _ref9 = snapshot
        xn = observe.attention_input(net, z, history, 8)
        _, suffix_x8, _ = observe.ffn_input_from_read(net, z, history, 8, xn, r8)
        suffix_parts.append(suffix_x8.cpu().numpy())
        p7, p8 = result[7], result[8]
        rank7 = (p7['scores'] + bias).topk(3, dim=-1).indices
        rank8, _ = observe.ranked_candidates(p8['scores'], bias)
        batch = dict(x7=p7['x'], x8=p8['x'], c7=p7['c'], c8=p8['c'], gate7=p7['gate'],
                     rank7=rank7, rank8=rank8, gate8=p8['gate'], scores8=p8['scores'].gather(-1, rank8))
        for key, value in batch.items():
            parts[key].append(value.cpu().numpy())
    sources = {key: np.concatenate(values) for key, values in parts.items()}
    stats = dict(top3_exact=bool(np.array_equal(sources['rank8'][..., :3], panel['rank'][..., :3])),
                 fourth_exact=bool(np.array_equal(sources['rank8'][..., 3], panel['rank'][..., 3])),
                 scores_max_abs=float(np.max(np.abs(sources['scores8'] - np.stack([
                     policy.column(panel, 'cheap', f's{i}') for i in range(1, 5)], axis=-1)))),
                 gate_max_abs=float(np.max(np.abs(sources['gate8'] - policy.column(panel, 'cheap', 'shared_gate')))),
                 buffers_exact=bool(torch.equal(net.ffn.expert_bias, bias) and torch.equal(net.ffn.usage_ema, ema)
                                    and all(not module.training for module in net.modules())),
                 **x8_diagnostics(sources['x8'], np.concatenate(suffix_parts), panel['hidden']))
    stats['seconds'] = perf_counter() - started
    return sources, stats


def check_capture(stats):
    assert stats['top3_exact'] and stats['fourth_exact'] and stats['x8_half_exact'], stats
    assert stats['x8_native_vs_suffix_max_abs'] < 1.e-4, stats
    assert stats['x8_native_vs_suffix_relative_rms'] < 1.e-5, stats
    assert stats['buffers_exact'] and stats['scores_max_abs'] < 1.e-5 and stats['gate_max_abs'] < 1.e-5, stats


def baseline_features(panel, source, experts):
    c = {name: policy.column(panel, 'cheap', name) for name in policy.CHEAP}
    b12, b23 = c['b1'] - c['b2'], c['b2'] - c['b3']
    extra = (c['w2'] ** 2, c['w3'] ** 2, b12, b23, c['s2'] - c['s3'], c['s3'] - c['s4'],
             b12 ** 2, b23 ** 2, c['margin_b34'] ** 2)
    names = (policy.CHEAP + policy.EXTRA +
             tuple(f'history.{name}' for name in panel['history_names'].astype(str)))
    blocks = [np.stack((*c.values(), *extra), axis=-1).astype(np.float32), panel['history'].astype(np.float32)]
    for key in ('x7', 'x8'):
        blocks.append(source[key])
        names += tuple(f'{key}.{i}' for i in range(source[key].shape[-1]))
    blocks.append(source['gate7'][..., None])
    names += ('shared_gate7',)
    for key in ('rank7', 'rank8'):
        ranks = source[key]
        one_hot = ranks[..., None] == np.arange(experts)
        blocks.append(one_hot.reshape(*ranks.shape[:2], -1))
        names += tuple(f'{key}.{slot}.{expert}' for slot in range(1, ranks.shape[-1] + 1)
                       for expert in range(experts))
    return np.concatenate(blocks, axis=-1), np.asarray(names)


def teacher_costs(panel):
    channels = []
    for key in ('nll', 'kl'):
        selected = np.take(panel[key], ACTIONS, axis=-1).astype(np.float64)
        channels.append(selected - selected.mean(axis=-1, keepdims=True))
    return np.stack(channels, axis=-1)


def unit_rows(source):
    value = source.astype(np.float64)
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def fit_pca(source, width):
    x = unit_rows(source).reshape(-1, source.shape[-1])
    center = x.mean(axis=0)
    x -= center
    eigen, basis = np.linalg.eigh(x.T @ x / len(x))
    variance = eigen[-width:][::-1]
    assert (variance > 0.).all(), variance
    transform = basis[:, -width:][:, ::-1] / np.sqrt(variance)
    return center, transform


def project(source, pca):
    center, transform = pca
    return (unit_rows(source) - center) @ transform


def swap_pairs(z):
    """Exchange the gate input only, within adjacent document pairs at each column."""
    return z.reshape(-1, 2, *z.shape[1:])[:, ::-1].reshape(z.shape)


def group_ids(ranks, mode):
    candidates = ranks[..., 1:4]
    if mode == 'rank':
        return np.broadcast_to(np.arange(3), candidates.shape)
    return candidates


def fit_groups(z, ids, residual, groups):
    """Fit uncentered per-group shrinkage with each candidate occurrence as one row."""
    flat_ids = ids.reshape(-1)
    order = flat_ids.argsort(kind='stable')
    counts = np.bincount(flat_ids, minlength=groups)
    position = order // len(ACTIONS)
    z = z.reshape(-1, z.shape[-1])[position]
    y = residual.reshape(-1, residual.shape[-1])[order]
    reg = PENALTY * np.eye(z.shape[-1])
    table = np.empty((groups, z.shape[-1], y.shape[-1]), dtype=np.float64)
    offset = 0
    for expert, count in enumerate(counts):
        stop = offset + count
        block = z[offset:stop]
        table[expert] = np.linalg.solve(block.T @ block + reg, block.T @ y[offset:stop])
        offset = stop
    return table, counts


def fit_all(panel, source, experts, device):
    x, names = baseline_features(panel, source, experts)
    y = teacher_costs(panel)
    g = policy.ridge(x, y.reshape(*y.shape[:2], -1), device)
    g['names'] = names
    residual = y - predict_g(x, g, device)
    del x
    pcas = {key: fit_pca(source[key], WIDTH) for key in SOURCES}
    projected = {key: project(source[key], pcas[key]) for key in SOURCES}
    tables = {}
    for name, (key, mode, swapped) in VARIANTS.items():
        z = swap_pairs(projected[key]) if swapped else projected[key]
        ids = group_ids(source['rank8'], mode)
        tables[name] = fit_groups(z, ids, residual, 3 if mode == 'rank' else experts)
    return g, pcas, tables


def predict_g(x, g, device):
    # Fold standardization once and transfer document batches instead of a second full G matrix.
    coef = g['coef'] / g['scale'][:, None]
    intercept = g['intercept'] - g['mean'] @ coef
    w = torch.as_tensor(coef, device=device, dtype=torch.float64)
    b = torch.as_tensor(intercept, device=device, dtype=torch.float64)
    parts = []
    for start in range(0, len(x), BATCH):
        batch = torch.as_tensor(x[start:start + BATCH], device=device, dtype=torch.float64)
        parts.append((batch @ w + b).cpu().numpy())
    return np.concatenate(parts).reshape(*x.shape[:2], len(ACTIONS), len(TEACHERS))


def action_indices(cost):
    return np.asarray(ACTIONS)[cost.argmin(axis=-1)]


def correction(z, ids, table):
    return np.einsum('...d,...kdt->...kt', z, table[ids])


def evaluate_actions(panel, source, fitted, experts, device, locked=None):
    g, pcas, tables = fitted
    features, names = baseline_features(panel, source, experts)
    np.testing.assert_array_equal(names, g['names'])
    base = predict_g(features, g, device)
    del features
    result = {f'G_{name}': action_indices(base[..., i]) for i, name in enumerate(TEACHERS)}
    projected = {key: project(source[key], pcas[key]) for key in SOURCES}
    for name, (key, mode, swapped) in VARIANTS.items():
        z = swap_pairs(projected[key]) if swapped else projected[key]
        ids = group_ids(source['rank8'], mode)
        costs = base + correction(z, ids, tables[name][0])
        result.update({f'{name}_{teacher}': action_indices(costs[..., i]) for i, teacher in enumerate(TEACHERS)})
    if locked is not None:
        i = TEACHERS.index(locked.split('_')[-1])
        ids = group_ids(source['rank8'], 'identity')
        shuffled = correction(swap_pairs(projected['c7']), ids, tables['c7'][0])
        result[EVAL_SWAP] = action_indices((base + shuffled)[..., i])
    return result


def prior_actions(prior, split, ids):
    with np.load(prior / f'{split}_actions.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        np.testing.assert_array_equal(archive['actions'], observe.ACTIONS)
        result = {f'E168_{key[2:]}': archive[key] for key in archive.files
                  if key.startswith('B_') and key not in ('B_oracle_nll', 'B_random_expected')}
    for name, action in result.items():
        assert action.shape == (len(ids), observe.POSITIONS) and action.dtype.kind in 'iu', name
        assert np.isin(action, ACTIONS).all(), name
    return result


def choose(rows, legal):
    means = {row['method']: row['ce'] for row in rows}
    excluded = (*TRUE, EVAL_SWAP, 'oracle_nll', 'random_expected')
    controls = [name for name in legal if name not in excluded]
    return dict(candidate=min(TRUE, key=means.__getitem__), strong=min(controls, key=means.__getitem__))


def save_fit(path, fitted, n):
    g, pcas, tables = fitted
    arrays = {f'G__{key}': value for key, value in g.items()}
    arrays.update(actions=np.asarray(ACTIONS), teachers=np.asarray(TEACHERS), n_train=n,
                  g_lambda=policy.RIDGE, penalty=PENALTY)
    for key, (center, transform) in pcas.items():
        arrays[f'{key}__pca_mean'] = center
        arrays[f'{key}__pca_transform'] = transform
    for key, (table, counts) in tables.items():
        arrays[f'{key}__w'] = table
        arrays[f'{key}__counts'] = counts
    policy.save_npz(path, arrays)


def verdict(nll, actions, buckets, selected, boot, case):
    candidate = policy.replay(nll, actions[selected['candidate']])
    strong = policy.replay(nll, actions[selected['strong']])
    labels = ('strong', 'fixed12', 'native123', 'eval_swap')
    references = (strong, nll[..., 1].astype(np.float64), nll[..., 0].astype(np.float64),
                  policy.replay(nll, actions[EVAL_SWAP]))
    gaps = np.stack([candidate - value for value in references], axis=-1)
    interval = policy.paired_intervals(gaps, boot)
    contrasts = {name: dict(mean=float(gaps[..., i].mean()), lo=float(interval[0, i]), hi=float(interval[1, i]))
                 for i, name in enumerate(labels)}
    bucket_gaps = {}
    for name, mask in buckets.items():
        count = int(mask.sum())
        bucket_gaps[name] = dict(n=count, delta_vs_strong=float(gaps[..., 0][mask].mean()) if count else None)
    common = bucket_gaps['common']['delta_vs_strong']
    first = bucket_gaps['rare_first']['delta_vs_strong']
    checks = dict(strong_effect=contrasts['strong']['mean'] <= -.001,
                  strong_interval=contrasts['strong']['hi'] < 0., fixed12_improves=contrasts['fixed12']['mean'] < 0.,
                  common=common is not None and common <= .001,
                  rare_first=first is not None and first <= 0., eval_swap_interval=contrasts['eval_swap']['hi'] < 0.)
    return dict(case=case, docs=len(nll), targets=candidate.size, contrasts=contrasts, buckets=bucket_gaps,
                checks=checks, v7_pass=all(checks.values()) if case == 'base' else None,
                direction_vs_strong=int(np.sign(contrasts['strong']['mean'])),
                deployment_fixed_weights='pending')


def save_actions(path, ids, actions):
    docs = np.arange(len(ids))
    policy.save_npz(path, dict(ids=ids, document_index=docs, article_pairs=docs.reshape(-1, 2),
                              actions=np.asarray(observe.ACTIONS), **actions))


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('base', 'full30'))
    for name in ('root', 'src', 'prior', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.prior / 'selection.json').open(encoding='utf-8') as stream:
        prior_choice = policy.json.load(stream)['choices']['B']
    policy.save_json(args.out / 'settings.json', dict(case=args.case, src=str(args.src.resolve()),
                     prior=str(args.prior.resolve()), prior_frozen_B=prior_choice, dims=WIDTH, experts=EXPERTS,
                     projection_shape=[384, WIDTH], identity_table_shape=[EXPERTS, WIDTH],
                     stored_parameter_sets_per_table=TEACHERS, ridge_lambda=policy.RIDGE, residual_penalty=PENALTY,
                     sizes=policy.SIZES, batch=BATCH, action_indices=ACTIONS, teachers=TEACHERS,
                     true_order=TRUE, variants=VARIANTS, bootstrap_draws=policy.BOOT_DRAWS,
                     bootstrap_seed=policy.BOOT_SEED))
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(observe.SEED)
    with patch.object(sys, 'argv', [sys.argv[0], str(args.out)]):
        import probe
    probe.R = args.root
    assert probe.P == observe.P
    net, forward = probe.load(args.case)
    net.float().eval()
    assert net.stride == 1 and net.n_loops == 10 and net.ffn.E == EXPERTS and net.ffn.k == 3
    device = net.ffn.expert_bias.device
    torch.cuda.reset_peak_memory_stats(device)
    seen = {}
    captures = {}

    def load(split):
        panel = policy.load_panel(args.src, split)
        policy.check_disjoint(seen, split, panel['ids'])
        source, stats = collect(net, forward, panel)
        captures[split] = stats
        stored = {key: value.astype(np.float16) if key in SOURCES else value for key, value in source.items()}
        policy.save_npz(args.out / f'{split}_sources.npz', dict(ids=panel['ids'], **stored))
        policy.save_json(args.out / f'{split}_capture.json', stats)
        check_capture(stats)
        print(f'{args.case} {split} capture {stats}', flush=True)
        return panel, source

    with torch.autocast('cuda', enabled=False):
        train, train_source = load('train')
        train_ids = train['ids']
        fit_started = perf_counter()
        fitted = fit_all(train, train_source, EXPERTS, device)
        fit_seconds = perf_counter() - fit_started
        save_fit(args.out / 'fit.npz', fitted, len(train_ids) * observe.POSITIONS)
        del train, train_source

        def prepare(split, locked=None):
            panel, source = load(split)
            actions = evaluate_actions(panel, source, fitted, EXPERTS, device, locked)
            actions.update(prior_actions(args.prior, split, panel['ids']))
            actions['native'] = np.full(panel['nll'].shape[:2], 1, dtype=np.int8)
            save_actions(args.out / f'{split}_actions.npz', panel['ids'], actions)
            buckets = policy.bucket_masks(train_ids, panel['ids'])
            return panel['nll'], actions, buckets

        select_nll, select_actions, select_buckets = prepare('select')
        before = policy.measure('B', 'select', select_nll, select_actions, select_buckets)
        policy.save_csv(args.out / 'select_before_choice.csv', before)
        selected = choose(before, select_actions)
        policy.save_json(args.out / 'selection.json', dict(panel='select', choices=dict(B=selected),
                         strong_order=[name for name in select_actions if name not in TRUE]))
        long_nll, long_actions, long_buckets = prepare('long', selected['candidate'])

    boot = policy.bootstrap_weights(len(long_nll))
    rows = policy.measure('B', 'select', select_nll, select_actions, select_buckets, selected)
    rows += policy.measure('B', 'long', long_nll, long_actions, long_buckets, selected, boot)
    policy.save_csv(args.out / 'metrics.csv', rows)
    decision = verdict(long_nll, long_actions, long_buckets, selected, boot, args.case)
    policy.save_json(args.out / 'receipt.json', dict(selection=selected, capture=captures, verdict=decision,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated(device), fit_seconds=fit_seconds,
                     total_seconds=perf_counter() - started))
    print(f'{args.case} {selected} {decision}', flush=True)


if __name__ == '__main__':
    main()
