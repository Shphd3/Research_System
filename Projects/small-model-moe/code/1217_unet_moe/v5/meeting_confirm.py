"""Plot held-out Q58 learning and cost, and F07 FFN evidence."""
import argparse
from io import BytesIO
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

import meeting_figures as mf
import meeting_validation as m
import qk_report as qr
from meeting_evidence import BUCKETS, SealedInputs
from meeting_feedback import export_one


WORLDS = tuple(range(174201, 174361))
SEED, DRAWS = 121853, 20_000
METHODS = {
    ('q58a', 'shared', 'native'): ('Shared QK', mf.DARK, 's'),
    ('q58a', 'tiedEqual', 'native'): ('Separate Adam', mf.SLATE, 's'),
    ('q58a', 'afree', 'native'): ('Four reads', mf.TEAL, 's'),
    ('q58a', 'safe', 'native'): ('Protected four', mf.TEAL, 'D'),
    ('q58base', 'kblend', 'channels'): ('One read', mf.BLUE, 'o'),
    ('q58recent', 'kblend', 'channels'): ('Recent errors', mf.ORANGE, 'D'),
    ('q58recent_late', 'kblend', 'channels'): ('Late start', mf.BLUE, 'o'),
    ('q58rescue', 'kblend', 'channels'): ('All past errors', mf.BLUE, 'o'),
    ('q58posterior', 'kblend', 'channels'): ('Prior-weighted', mf.BLUE, 'o'),
    ('q58recent', 'kblend', 'hard'): ('Recent, top 1', mf.ORANGE, '^'),
}
RECENT = ('q58recent', 'kblend', 'channels')
HARD = ('q58recent', 'kblend', 'hard')
HIGHLIGHT = {RECENT, ('q58a', 'shared', 'native'), ('q58a', 'safe', 'native')}
KEYS = ['run', 'arm', 'policy']
IDENTITY = ['stream', 'warm_sha256', 'data_sha256']
FRONTIER = {
    'total_supervision_events_at_k': ('Supervision (k)', 1_000, '.1f'),
    'train_matmul_mac_at_k': ('Train MACs (M)', 1_000_000, '.0f'),
    'seconds_at_k': ('CPU seconds', 1, '.2f'),
    'strict': ('Strict successes', 1, '.0f'),
}
CONTRASTS = ('restricted_k', *FRONTIER)
DIRECTION = {
    'peer_RX': 'Direct regression', 'split_RX': 'Two predictions', 'actual_split': 'Observed label',
    'exact_C': 'Supply exact cost', 'exact_H': 'Supply direction', 'peer_direct': 'Peer choice',
}
DIAGNOSTICS = ('exact_C', 'exact_H', 'peer_direct')
DIRECTION_PANELS = {'all': 'All tokens', 'common': 'Common tokens', 'tail': 'Tail tokens'}


def learning_tables(frame):
    assert tuple(sorted(frame['world'].unique())) == WORLDS, 'Q58 learning worlds'
    keys = ['policy', 'step', 'tokens', 'updates']
    metrics = ['common_risk', 'rare_risk', 'rare_accuracy_pct']
    chunks = [m.learning_tables(frame.loc[frame['world'].isin(WORLDS[i:i + 40])])
              for i in range(0, len(WORLDS), 40)]
    tables = {name: pd.concat([block[name] for block in chunks], ignore_index=True)
              for name in ('source', 'world_steps', 'outcomes')}
    grouped = tables['world_steps'].groupby(keys, sort=False)
    worlds = grouped.size().rename('worlds')
    assert worlds.eq(len(WORLDS)).all(), 'Evaluation steps differ between Q58 chunks'
    tables['points'] = grouped[metrics].mean().join(worlds).reset_index()
    confirmed = (pd.concat([block['confirmed'] for block in chunks], ignore_index=True)
                 .groupby(['policy', 'updates', 'step'], sort=False, as_index=False)[['worlds', 'confirmed']].sum())
    assert confirmed['worlds'].eq(len(WORLDS)).all()
    tables['confirmed'] = confirmed.assign(confirmed_pct=100 * confirmed['confirmed'] / confirmed['worlds'])
    return tables


def load_learning(inputs):
    blocks = []
    for policy, tag, mode in (('single', 'q58base', 'none'), ('feedback', 'q58recent', 'recent')):
        manifest = inputs.manifest(tag, 'v5_qk_aggregate')
        cfg = manifest['config']
        assert (cfg['name'], cfg['source'], cfg['label'], cfg['operation'], cfg['init'], cfg['write'], cfg['lr']) == (
            tag, 'q58a', 'afree', 'train', 'identity', 'guard', .08)
        assert cfg['arms'] == ['kblend'] and tuple(sorted(cfg['worlds'])) == tuple(sorted(manifest['worlds'])) == WORLDS
        assert ('feedback' not in cfg if mode == 'none' else cfg['feedback'] == mode)
        assert manifest['settings']['one_sided_readout']['arms']['kblend']['primary_read'] == 'channels'
        curves = inputs.csv(tag, manifest, 'curves.csv')
        keep = curves['arm'].eq('kblend') & curves['inference'].eq('channels') & curves['panel'].eq('old_seen')
        blocks.append(curves.loc[keep, ['world', *m.LEARNING_FIELDS]].assign(
            policy=policy, source=f'analysis/{tag}/curves.csv'))
    run = Path('v5/q58a')
    manifest = json.loads(inputs.read(run / 'manifest.json', 'manifest'))
    assert manifest['kind'] == 'v5_qk_run'
    for policy in ('shared', 'tiedEqual', 'safe'):
        for world in WORLDS:
            member = f'train/w{world}_{policy}/metrics.csv'
            path = run / member
            rows = pd.read_csv(BytesIO(inputs.read(path, 'member', manifest['files'][member])),
                               usecols=m.LEARNING_FIELDS, float_precision='round_trip')
            blocks.append(rows.loc[rows['panel'].eq('old_seen')].assign(
                world=world, policy=policy, source=path.as_posix()))
    return learning_tables(pd.concat(blocks, ignore_index=True))


def plot_learning(tables):
    fig = m.plot_learning_validation(tables['points'], tables['confirmed'], 'q58', 46)
    subtitle, = [artist for artist in fig.texts if '40 paired synthetic worlds' in artist.get_text()]
    subtitle.set_text(subtitle.get_text().replace('40 paired synthetic worlds', f'{len(WORLDS)} paired synthetic worlds'))
    return fig


def matched_worlds(frame):
    selected = frame.loc[pd.MultiIndex.from_frame(frame[KEYS]).isin(METHODS)]
    indexed = selected.set_index([*KEYS, 'world'], verify_integrity=True)
    grid = pd.MultiIndex.from_tuples([(*method, world) for method in METHODS for world in WORLDS], names=indexed.index.names)
    assert indexed.index.sort_values().equals(grid.sort_values()), 'Incomplete Q58 cost worlds'
    rows = indexed.loc[grid].reset_index()
    blocks = {key: block.reset_index(drop=True) for key, block in rows.groupby(KEYS, sort=False)}
    reference = blocks[RECENT]
    for block in blocks.values():
        assert block[IDENTITY].notna().all().all()
        pd.testing.assert_frame_equal(block[['world', *IDENTITY]], reference[['world', *IDENTITY]], check_exact=True)
    for flag in ('hit', 'strict', 'warm_ok'):
        assert rows[flag].isin((True, False)).all(), flag
    hit = rows['hit'].eq(True)
    assert rows['confirm_k'].notna().eq(hit).all()
    assert rows['restricted_k'].eq(rows['confirm_k'].where(hit, qr.JOINT - qr.WARM)).all()
    assert not (rows['strict'].eq(True) & ~hit).any()
    same_training = ['fork_sha256', 'prior_sha256', 'feedback', 'aux_targets', 'total_supervision_events_full',
                     'forward_mac_full', 'train_matmul_mac_full', 'seconds_full', 'probes_full', 'feedback_credits_full']
    pd.testing.assert_frame_equal(blocks[HARD][same_training], reference[same_training], check_exact=True)
    labels = {key: value[0] for key, value in METHODS.items()}
    return rows.assign(method=[labels[key] for key in rows[KEYS].itertuples(index=False, name=None)]), blocks


def resampled_means(values, draws):
    """Draw worlds once and apply each set of multiplicities to all columns."""
    n, width = values.shape
    rng = np.random.default_rng(SEED)
    result = np.empty((draws, width))
    for start in range(0, draws, 256):
        batch = min(256, draws - start)
        index = rng.integers(n, size=(batch, n))
        counts = np.zeros((batch, n), dtype=np.int64)
        np.add.at(counts, (np.arange(batch)[:, None], index), 1)
        result[start:start + batch] = (counts @ values) / n
    return result


def mcnemar(recent_only, other_only):
    n = recent_only + other_only
    tail = sum(comb(n, k) for k in range(min(recent_only, other_only) + 1))
    return min(1., 2 * tail / (2 ** n))


def frontier_tables(frame, *, draws=DRAWS):
    rows, blocks = matched_worlds(frame)
    n = len(WORLDS)
    keys = list(METHODS)
    values = np.stack([blocks[key][list(CONTRASTS)].to_numpy(dtype=float) for key in keys], axis=1)
    assert np.isfinite(values).all()
    samples = resampled_means(values.reshape(n, -1), draws).reshape(draws, len(keys), len(CONTRASTS))
    reference = keys.index(RECENT)
    mean_rows, paired = [], []
    metadata = dict(n=n, bootstrap_seed=SEED, bootstrap_draws=draws)
    # The sealed cost table has a common numeric ledger. Optional confirmation is row-level only.
    numeric = rows.drop(columns=['world', 'confirm_k', 'hit', 'strict', 'warm_ok']).select_dtypes(include='number').columns
    for i, key in enumerate(keys):
        block = blocks[key]
        names = dict(zip(KEYS, key, strict=True), method=METHODS[key][0])
        levels = {f'{column}_mean': float(np.mean(block[column].to_numpy())) for column in numeric}
        summary = dict(**names, **metadata, **levels, hit_n=int(block['hit'].sum()), strict_n=int(block['strict'].sum()),
                       warm_ok_n=int(block['warm_ok'].sum()))
        for j, metric in enumerate(CONTRASTS):
            scale = n if metric == 'strict' else 1
            lower, upper = np.percentile(samples[:, i, j], (2.5, 97.5)) * scale
            summary.update({f'{metric}_lower': lower, f'{metric}_upper': upper})
        mean_rows.append(summary)
        if key == RECENT:
            continue
        recent, other = blocks[RECENT]['strict'].eq(True), block['strict'].eq(True)
        recent_only, other_only = int((recent & ~other).sum()), int((~recent & other).sum())
        for j, metric in enumerate(CONTRASTS):
            scale = n if metric == 'strict' else 1
            delta = (values[:, reference, j] - values[:, i, j]).mean() * scale
            lower, upper = np.percentile(samples[:, reference, j] - samples[:, i, j], (2.5, 97.5)) * scale
            extra = dict(recent_only=recent_only, other_only=other_only, mcnemar_p=mcnemar(recent_only, other_only)) if metric == 'strict' else {}
            paired.append(dict(**names, **metadata, contrast='Recent errors minus method', metric=metric,
                               unit='worlds' if metric == 'strict' else 'per_world', point=delta,
                               lower=lower, upper=upper, **extra))
    return dict(worlds=rows, means=pd.DataFrame(mean_rows), paired=pd.DataFrame(paired))


def title(fig, headline, subtitle):
    fig.text(.06, .955, headline, fontsize=22, weight='bold', va='top', color=mf.DARK)
    fig.text(.06, .903, subtitle, fontsize=16, va='top', color=mf.DARK)


def footnote(fig, text):
    fig.text(.06, .035, text, fontsize=16, color=mf.SLATE, va='bottom')


def plot_frontier(means):
    fig, axes = mf.plt.subplots(1, 4, figsize=(15.5, 8.3), sharey=True)
    fig.subplots_adjust(left=.188, right=.982, bottom=.19, top=.78, wspace=.13)
    title(fig, '47   What does confirmed rare learning cost?',
          'Q58  /  160 paired worlds  /  Costs through confirmation or the mixed-phase cutoff')
    positions = np.arange(len(METHODS))
    for i, (ax, (metric, (label, divisor, fmt))) in enumerate(zip(axes, FRONTIER.items(), strict=True)):
        strict = metric == 'strict'
        points = means['strict_n' if strict else f'{metric}_mean'] / divisor
        lower, upper = (means[f'{metric}_{side}'] / divisor for side in ('lower', 'upper'))
        left = 0 if strict else min(points.min(), lower.min())
        right = len(WORLDS) if strict else max(points.max(), upper.max())
        # Keep a dedicated text column to the right of each displayed scale.
        span = right - left if right > left else max(abs(right) * .1, 1.)
        axis_left, axis_right = left - .06 * span, right + .62 * span
        ticks = mf.MaxNLocator(3).tick_values(axis_left, right)
        ax.set(yticks=positions, ylim=(len(positions) - .5, -.5), xlim=(axis_left, axis_right),
               xticks=ticks[(ticks >= axis_left) & (ticks <= right)])
        for y, (key, point, lo, hi) in enumerate(zip(METHODS, points, lower, upper, strict=True)):
            _, color, marker = METHODS[key]
            if key in HIGHLIGHT:
                ax.axhspan(y - .45, y + .45, color=mf.PALE, zorder=0)
            mf.whisker(ax, y, point, lo, hi, color, marker)
            ax.text(.98, y, f'{point:{fmt}}', transform=ax.get_yaxis_transform(), ha='right', va='center',
                    fontsize=16, color=color, weight='bold' if key in HIGHLIGHT else 'normal')
        ax.set_title(label, fontsize=16, weight='bold', pad=12, loc='left')
        mf.style_axis(ax)
        ax.spines['bottom'].set_bounds(axis_left, right)
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        ax.tick_params(labelsize=16, labelleft=i == 0)
    axes[0].set_yticklabels([value[0] for value in METHODS.values()])
    for artist, key in zip(axes[0].get_yticklabels(), METHODS, strict=True):
        if key in HIGHLIGHT:
            artist.set_weight('bold')
    footnote(fig, f'Misses are charged {qr.JOINT - qr.WARM} mixed updates. Strict successes include retention after review.\n'
                  'Bars show 95% paired world bootstrap intervals. Top-1 reuses the same trained weights.')
    return fig


def direction_estimates(frame):
    fields = ['scope', 'reference', 'policy', 'bucket', 'point', 'lower', 'upper', 'n', 'n_models_negative']
    keep = frame['scope'].eq('anchor') & frame['reference'].eq('native') & frame['policy'].isin(DIRECTION)
    keys = ['policy', 'bucket']
    rows = frame.loc[keep, fields].set_index(keys, verify_integrity=True)
    grid = pd.MultiIndex.from_product((DIRECTION, BUCKETS), names=keys)
    assert rows.index.sort_values().equals(grid.sort_values()), 'Incomplete F07 policy or bucket grid'
    rows = rows.loc[grid].reset_index()
    counts = rows.pivot(index='policy', columns='bucket', values='n')
    n = counts.iloc[0]
    assert counts.eq(n).all().all() and n.mod(1).eq(0).all() and n.ge(0).all()
    assert n['all'] == 512 * 256 == n['common'] + n['tail']
    assert n['tail'] == n['tail_first'] + n['tail_seen'] and n['tail_seen'] == n['tail_linked'] + n['tail_separate']
    assert n[list(DIRECTION_PANELS)].gt(0).all()
    present = rows['n'].gt(0)
    assert np.isfinite(rows.loc[present, ['point', 'lower', 'upper']]).all().all()
    assert rows.loc[present, 'lower'].le(rows.loc[present, 'upper']).all()
    negative = rows.loc[present, 'n_models_negative']
    assert negative.isin(range(5)).all()
    return rows.assign(method=rows['policy'].map(DIRECTION), diagnostic=rows['policy'].isin(DIAGNOSTICS),
                       plotted=rows['bucket'].isin(DIRECTION_PANELS),
                       **{f'{key}_millinats': 1_000 * rows[key] for key in ('point', 'lower', 'upper')})


def plot_direction(estimates):
    fig, axes = mf.plt.subplots(1, 3, figsize=(15.5, 8.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.23, right=.96, bottom=.25, top=.75, wspace=.25)
    title(fig, '48   Can separate direction and cost improve FFN choices?',
          'F07  /  512 held-out development segments  /  Four frozen models')
    plotted = estimates.loc[estimates['plotted']]
    low = min(0, plotted[['point_millinats', 'lower_millinats']].min().min())
    high = max(0, plotted[['point_millinats', 'upper_millinats']].max().max())
    pad = .09 * (high - low) if high > low else 1.
    positions = (0, 1, 2, 3.65, 4.65, 5.65)
    for i, (ax, (bucket, label)) in enumerate(zip(axes, DIRECTION_PANELS.items(), strict=True)):
        panel = plotted.loc[plotted['bucket'].eq(bucket)].set_index('policy')
        ax.axhspan(3.15, 6.15, color=mf.PALE, zorder=0)
        ax.axvline(0, color=mf.SLATE, lw=1)
        for y, policy in zip(positions, DIRECTION, strict=True):
            row = panel.loc[policy]
            color, marker = (mf.SLATE, '^') if row.diagnostic else (mf.BLUE, 'o')
            if policy == 'split_RX':
                color, marker = mf.ORANGE, 'D'
            mf.whisker(ax, y, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
        ax.set(yticks=positions, ylim=(6.25, -.65), xlim=(low - pad, high + pad))
        ax.xaxis.set_major_locator(mf.MaxNLocator(4))
        ax.set_title(label, fontsize=18, weight='bold', loc='left', pad=12)
        mf.style_axis(ax)
        ax.tick_params(labelsize=16, labelleft=i == 0)
    axes[0].set_yticklabels(list(DIRECTION.values()))
    fig.supxlabel('Loss vs. native (millinats)  ·  Lower is better', x=.59, y=.155, fontsize=17)
    footnote(fig, 'Direction comes from peer models. Bars show paired 95% document intervals.\n'
                  'Shaded audits need extra reads or other models at evaluation.')
    return fig


def render(root, out, only):
    root, out = root.resolve(), out.resolve()
    assert out.is_dir() and not out.is_relative_to(root), '--out must be an existing directory outside the execution root'
    inputs = SealedInputs(root)
    for source in (__file__, m.__file__, qr.__file__):
        inputs.read(Path(source).resolve(), 'plot_source')
    if only == 'learning':
        tables = load_learning(inputs)
        stem, fig = '46_learning', plot_learning(tables)
    elif only == 'frontier':
        manifest = inputs.manifest('q58cost', 'v5_qk_feedback_cost')
        assert tuple(manifest['settings']['worlds']) == WORLDS
        tables = frontier_tables(inputs.csv('q58cost', manifest, 'runs.csv'))
        stem, fig = '47_frontier', plot_frontier(tables['means'])
    else:
        manifest = inputs.manifest('f07dev', 'v5_ffn_direction')
        assert manifest['settings']['scope'] == 'anchor' and len(manifest['sources']) == 4
        lo, hi = manifest['settings']['split_ranges']['test']
        assert hi - lo == 512
        tables = dict(estimates=direction_estimates(inputs.csv('f07dev', manifest, 'paired.csv')))
        stem, fig = '48_direction', plot_direction(tables['estimates'])
    export_one(inputs, out, stem, fig, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=('learning', 'frontier', 'direction'), required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
