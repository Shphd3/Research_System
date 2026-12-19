"""Render sealed learning, review, and development contrasts for a meeting."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil

import meeting_figures as mf
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ARCHITECTURES = {
    'standard': ('Standard', mf.SLATE, '-', 'o'),
    'continuous': ('Continuous', mf.TEAL, '--', 's'),
    'split': ('Expert', mf.BLUE, '-.', 'D'),
}
BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')
REVIEW_BUCKETS = {'all': 'All targets', 'common': 'Common', 'tail_first': 'Tail first mention',
                  'tail_seen': 'Tail repeated'}
STAGES = ('mix', 'old_final', 'new_final')
METRICS = ('nll', 'group_nll', 'within_nll')
METRIC_LABELS = ('Full-vocabulary NLL', 'Group NLL', 'Within-group NLL')
CONTRASTS = ('old_final_minus_mix', 'new_final_minus_mix', 'new_final_minus_old_final')
REVIEW_RUNS = ('e5pv2', 'e5pv3', 'e5pv4', 'e5pv5')
SEED, DRAWS = 121819, 4096
DEVELOPMENT = {
    'original': ('e1d5st', 'e4ck', 'e4sk'),
    'within_tail': ('e5ist', 'e5ico', 'e5isp'),
    'raw_tail': ('e5rst', 'e5rco', 'e5rsp'),
}


class Sources:
    def __init__(self, root):
        self.root = root
        self.index = {}

    def read(self, relative):
        path = self.root / relative
        manifest = path.with_name('manifest.json')
        record = manifest.read_bytes()
        expected = json.loads(record)['files'][path.name]
        payload = path.read_bytes()
        assert sha256(payload).hexdigest() == expected, relative
        self.index[relative] = dict(sha256=expected, manifest=str(manifest.relative_to(self.root)),
                                    manifest_sha256=sha256(record).hexdigest())
        return BytesIO(payload)

    def csv(self, relative):
        return pd.read_csv(self.read(relative))


def learning_values(frame, stop):
    keep = frame['bucket'].eq('tail_first') & frame['step'].between(0, stop)
    rows = frame.loc[keep, ['run', 'lm', 'mode', 'step', 'answers', 'nll', 'delta_from_start']].copy()
    starts = [name for name in rows['lm'].unique() if name != 'pooled']
    assert sorted(name[:4] for name in starts) == ['2842', '2843', '2844', '2845']
    assert set(rows['mode']) == set(ARCHITECTURES)
    steps = sorted(rows['step'].unique())
    assert steps[0] == 0 and steps[-1] == stop
    keys = pd.MultiIndex.from_product([['pooled', *sorted(starts)], ARCHITECTURES, steps],
                                      names=['lm', 'mode', 'step'])
    by_key = rows.set_index(keys.names, verify_integrity=True).loc[keys]
    assert np.isfinite(by_key[['answers', 'nll', 'delta_from_start']].to_numpy()).all()
    baseline = by_key.xs('standard', level='mode').reindex(by_key.index.droplevel('mode'))
    np.testing.assert_array_equal(by_key['answers'], baseline['answers'])
    initial = by_key['nll'].xs(0, level='step').reindex(by_key.index.droplevel('step'))
    np.testing.assert_allclose(by_key['delta_from_start'], by_key['nll'].to_numpy() - initial.to_numpy(), atol=1e-10)
    return by_key.assign(targets_million=by_key['answers'] / 1e6,
                         change_mnat=1000 * by_key['delta_from_start'],
                         vs_standard_mnat=1000 * (by_key['nll'].to_numpy() - baseline['nll'].to_numpy())).reset_index()


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=mf.GRID, linewidth=.9)
    ax.axhline(0, color=mf.SLATE, lw=1, zorder=1)


def learning(sources, out):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex='col')
    fig.subplots_adjust(left=.11, right=.95, bottom=.12, top=.73, wspace=.32, hspace=.23)
    mf.heading(fig, 'First-mention learning during mixed training',
               'Each panel uses its own evaluation set. Compare curves within panels.')
    handles = [Line2D([], [], color=color, linestyle=line, marker=marker, label=label)
               for label, color, line, marker in ARCHITECTURES.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51, .846), ncol=3, frameon=False)
    tables = []
    for column, (run, title, stop) in enumerate((('l1val', 'Four predictions', 512), ('e6val', 'Rank-four keys', 416))):
        source = f'analysis/{run}/learning.csv'
        rows = learning_values(sources.csv(source), stop).assign(source=source)
        tables.append(rows)
        top, zoom = axes[:, column]
        top.set_title(title, fontsize=16, weight='bold', pad=12)
        for mode, (_, color, line, marker) in ARCHITECTURES.items():
            series = rows.loc[rows['mode'].eq(mode)]
            pooled = series.loc[series['lm'].eq('pooled')]
            for _, one in series.loc[~series['lm'].eq('pooled')].groupby('lm', sort=False):
                zoom.plot(one['targets_million'], one['vs_standard_mnat'], color=color, ls=line, lw=1., alpha=.30)
            top.plot(pooled['targets_million'], pooled['change_mnat'], color=color, ls=line,
                     marker=marker, markersize=5, lw=2.4)
            zoom.plot(pooled['targets_million'], pooled['vs_standard_mnat'], color=color, ls=line,
                      marker=marker, markersize=5, lw=2.4)
        axis(top)
        axis(zoom)
        top.set_ylabel('Change from start (mnat)')
        zoom.set_ylabel('Difference vs Standard (mnat)')
        zoom.set_xlabel('Effective targets (millions)')
    fig.text(.11, .034, 'Lower is better. Thin lines show individual starts. Bold lines show the pooled results.',
             color=mf.SLATE)
    mf.export(fig, out, '01_learning', values=pd.concat(tables, ignore_index=True))


def check_review(archive, levels):
    for key, expected in (('stages', STAGES), ('metrics', (*METRICS, 'common_mass')), ('buckets', BUCKETS)):
        np.testing.assert_array_equal(archive[key], expected, err_msg=key)
    counts, sums = archive['counts'], archive['sums']
    assert counts.shape == (len(archive['line']), len(BUCKETS))
    assert archive['index'].shape[0] == len(counts)
    assert sums.shape == (len(STAGES), len(METRICS) + 1, *counts.shape)
    assert np.isfinite(sums).all() and (counts >= 0).all() and not sums[:, :, counts == 0].any()
    matches = np.isclose(sums[:, 0], sums[:, 1] + sums[:, 2], atol=2e-5 * counts[None], rtol=2e-6)
    assert matches.all(), 'Review NLL decomposition exceeds the document-level tolerance'
    keys = pd.MultiIndex.from_product([STAGES, BUCKETS], names=['stage', 'bucket'])
    ledger = levels.set_index(keys.names, verify_integrity=True).loc[keys]
    assert len(ledger) == len(levels)
    total = counts.sum(0)
    np.testing.assert_array_equal(ledger['n'], np.tile(total, len(STAGES)))
    np.testing.assert_array_equal(ledger['step'], np.repeat(archive['steps'], len(BUCKETS)))
    for i, metric in enumerate(archive['metrics']):
        expected = sums[:, i].sum(1).ravel()
        np.testing.assert_allclose(ledger[f'{metric}_sum'], expected, atol=1e-10, rtol=1e-12)
        n = ledger['n'].to_numpy()
        mean = np.divide(expected, n, out=np.full_like(expected, np.nan), where=n != 0)
        np.testing.assert_allclose(ledger[metric], mean, atol=1e-10, rtol=1e-12)
    return sums[:, :len(METRICS)], counts


def review_differences(panel):
    mix, old, new = panel
    return np.stack((old - mix, new - mix, new - old))


def review_estimates(panels, counts, buckets, *, draws=DRAWS, seed=SEED):
    """Average fixed models, then reuse each document draw across all contrasts."""
    assert panels.ndim == 5 and panels.shape[1:] == (3, len(METRICS), *counts.shape)
    assert counts.shape[1] == len(buckets)
    per_model = np.stack([review_differences(panel) for panel in panels])
    combined = per_model.mean(0)
    docs = len(counts)
    matrix = np.ascontiguousarray(combined.transpose(2, 0, 1, 3).reshape(docs, -1))
    generator = np.random.default_rng(seed)
    sampled = np.empty((draws, len(CONTRASTS), len(METRICS), len(buckets)), dtype=np.float64)
    for start in range(0, draws, 32):
        end = min(start + 32, draws)
        selected = generator.integers(docs, size=(end - start, docs))
        weight = np.stack([np.bincount(row, minlength=docs) for row in selected]).astype(np.float64)
        n = (weight @ counts)[:, None, None, :]
        numerator = (weight @ matrix).reshape(sampled[start:end].shape)
        sampled[start:end] = np.divide(numerator, n, out=np.full_like(numerator, np.nan), where=n > 0)
    totals = combined.sum(2)
    per_start = per_model.sum(3)
    rows, starts = [], []
    for c, contrast in enumerate(CONTRASTS):
        for m, metric in enumerate(METRICS):
            for b, (bucket, n) in enumerate(zip(buckets, counts.sum(0).tolist(), strict=True)):
                values = sampled[:, c, m, b]
                valid = values[np.isfinite(values)]
                lower, upper = np.percentile(valid, (2.5, 97.5)).tolist() if len(valid) else (None, None)
                key = dict(contrast=contrast, metric=metric, bucket=bucket, n=n)
                delta = float(totals[c, m, b])
                rows.append(dict(**key, delta_sum=delta, point=delta / n if n else None, lower=lower, upper=upper,
                                 n_models=len(panels), draws=draws, valid_draws=len(valid), seed=seed))
                for i, value in enumerate(per_start[:, c, m, b].tolist()):
                    starts.append(dict(**key, start=i, delta_sum=value, point=value / n if n else None))
    return pd.DataFrame(rows), pd.DataFrame(starts)


def review(sources, out):
    panels, source_levels = [], []
    coordinates = ('line', 'index', 'counts')
    for run in REVIEW_RUNS:
        prefix = f'analysis/{run}'
        levels = sources.csv(f'{prefix}/levels.csv')
        with np.load(sources.read(f'{prefix}/document_sums.npz'), allow_pickle=False) as archive:
            sums, counts = check_review(archive, levels)
            assert len(counts) == 2048
            if not panels:
                support = {key: archive[key] for key in coordinates}
            else:
                for key in coordinates:
                    np.testing.assert_array_equal(archive[key], support[key], err_msg=f'{run} {key}')
            panels.append(sums)
        source_levels.append(levels.assign(run=run))
    columns = [BUCKETS.index(name) for name in REVIEW_BUCKETS]
    estimates, starts = review_estimates(np.stack(panels)[..., columns], support['counts'][:, columns], REVIEW_BUCKETS)
    starts['run'] = starts.pop('start').map(dict(enumerate(REVIEW_RUNS)))
    check = estimates.set_index(['contrast', 'metric', 'bucket'])
    np.testing.assert_allclose([check.loc[(name, 'nll', 'tail_first'), 'point'] for name in CONTRASTS[:2]],
                               [.63965, .029889], atol=1e-5, rtol=0.)

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.subplots_adjust(left=.10, right=.96, bottom=.20, top=.72, wspace=.27)
    mf.heading(fig, 'Loss changes after common-token review',
               'Four matched starts on 2,048 documents. Lower is better.')
    styles = [('Full vocabulary', mf.ORANGE, 's'), ('Within common', mf.TEAL, 'o')]
    fig.legend(handles=[Line2D([], [], color=color, marker=marker, label=label)
                        for label, color, marker in styles], loc='upper center', bbox_to_anchor=(.52, .842),
               ncol=2, frameon=False)
    shown = tuple(REVIEW_BUCKETS)[1:]
    for ax, metric, title in zip(axes, ('nll', 'within_nll'), (METRIC_LABELS[0], METRIC_LABELS[2]), strict=True):
        ax.set_title(title, fontsize=16, weight='bold', pad=14)
        for i, bucket in enumerate(shown):
            for (contrast, (_, color, marker)), offset in zip(zip(CONTRASTS[:2], styles, strict=True), (-.26, .26), strict=True):
                row = check.loc[(contrast, metric, bucket)]
                value, lower, upper = 1000 * row[['point', 'lower', 'upper']].to_numpy(dtype=float)
                ax.vlines(i + offset, lower, upper, color=color, lw=2)
                ax.plot(i + offset, value, marker=marker, color=color, ms=8)
                ax.annotate(f'{value:+.3f}', (i + offset, upper), xytext=(0, 9), textcoords='offset points',
                            ha='center', va='bottom', fontsize=13, color=color, weight='bold')
        ax.set(xticks=range(len(shown)), xticklabels=['Common', 'Tail first\nmention', 'Tail\nrepeated'],
               xlim=(-.58, 2.58), ylabel='Change from mix (mnat)')
        ax.margins(y=.19)
        axis(ax)
    fig.text(.11, .055, 'Whiskers show paired 95% document bootstrap intervals.', color=mf.SLATE)
    mf.export(fig, out, '02_review', paired=estimates, starts=starts,
              source_levels=pd.concat(source_levels, ignore_index=True))


def development_values(frame):
    selected = frame.loc[frame['stage'].eq('mix') & frame['bucket'].eq('tail_first')].set_index('run', verify_integrity=True)
    rows = []
    for mode, original in zip(ARCHITECTURES, DEVELOPMENT['original'], strict=True):
        index = list(ARCHITECTURES).index(mode)
        baseline = selected.loc[original]
        for condition, tags in DEVELOPMENT.items():
            run = tags[index]
            row = selected.loc[run]
            assert row['mode'] == baseline['mode'] == mode
            assert row['lm'] == baseline['lm'] and row['step'] == baseline['step'] and row['n'] == baseline['n']
            values = row[list(METRICS)].to_numpy(dtype=float)
            origin = baseline[list(METRICS)].to_numpy(dtype=float)
            np.testing.assert_allclose([values[0], origin[0]], [sum(values[1:]), sum(origin[1:])], atol=2e-5, rtol=2e-6)
            delta = 1000 * (values - origin)
            rows.append(dict(run=run, reference=original, mode=mode, condition=condition, lm=row['lm'],
                             step=row['step'], n=row['n'], **dict(zip(METRICS, values, strict=True)),
                             **{f'{key}_mnat': value for key, value in zip(METRICS, delta, strict=True)},
                             group_share=delta[1] / delta[0] if delta[0] else None))
    return pd.DataFrame(rows)


def development(sources, out):
    source = 'analysis/e5decomp/levels.csv'
    rows = development_values(sources.csv(source)).assign(source=source)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.subplots_adjust(left=.10, right=.95, bottom=.28, top=.72, wspace=.32)
    mf.heading(fig, 'Extra tail supervision at the mix endpoint',
               'First mentions at one starting model. Each architecture is centered on its own original run.')
    styles = [(mf.DARK, 'o'), (mf.ORANGE, 's'), (mf.TEAL, 'D')]
    fig.legend(handles=[Line2D([], [], color=color, marker=marker, linestyle='none', label=label)
                        for label, (color, marker) in zip(METRIC_LABELS, styles, strict=True)],
               loc='upper center', bbox_to_anchor=(.52, .844), ncol=3, frameon=False)
    for ax, condition, title in zip(axes, ('within_tail', 'raw_tail'),
                                    ('Extra within-tail supervision', 'Extra full-vocabulary supervision'), strict=True):
        subset = rows.loc[rows['condition'].eq(condition)]
        ax.set_title(title, fontsize=16, weight='bold', pad=13)
        for (metric, (color, marker)), offset in zip(zip(METRICS, styles, strict=True), (-.23, 0., .23), strict=True):
            values = subset[f'{metric}_mnat'].to_numpy()
            positions = np.arange(len(subset)) + offset
            ax.vlines(positions, 0, values, color=color, lw=2)
            ax.plot(positions, values, linestyle='none', color=color, marker=marker, ms=9)
        ax.set(xticks=range(len(ARCHITECTURES)), xticklabels=[style[0] for style in ARCHITECTURES.values()],
               xlim=(-.55, 2.55), ylabel='Difference from original (mnat)')
        ax.margins(y=.15)
        axis(ax)
        standard, = subset.loc[subset['mode'].eq('standard')].itertuples(index=False)
        ax.text(.5, -.17, 'Standard differences (mnat)', transform=ax.transAxes, ha='center', weight='bold')
        for x, label, metric, (color, _) in zip((.18, .50, .82), ('Full', 'Group', 'Within'), METRICS, styles, strict=True):
            value = getattr(standard, f'{metric}_mnat')
            ax.text(x, -.26, f'{label} {value:+.3f}', transform=ax.transAxes, ha='center', fontsize=13, color=color)
    raw = rows.loc[rows['condition'].eq('raw_tail')]
    shares = '   ·   '.join(f'{ARCHITECTURES[row.mode][0]} {row.group_share:.0%}'
                            for row in raw.itertuples(index=False) if pd.notna(row.group_share))
    fig.text(.10, .057, f'Group share of the full-vocabulary contrast   {shares}', color=mf.SLATE)
    mf.export(fig, out, '03_development', values=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root / 'analysis'):
        parser.error('--out must be outside the sealed analysis tree')
    out.mkdir(parents=True, exist_ok=False)
    sources = Sources(root)
    for render in (learning, review, development):
        render(sources, out)
    for script in (Path(__file__), Path(mf.__file__)):
        shutil.copyfile(script, out / script.name)
    (out / 'source_hashes.json').write_text(json.dumps(sources.index, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
