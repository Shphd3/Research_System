"""Recount sealed FFN pair contrasts and draw the meeting figures."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import e6_figures
import meeting_figures as mf
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


STARTS = (2842, 2843, 2844, 2845)
STEPS = (0, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 272, 288, 320)
BUCKETS = e6_figures.BUCKETS
DOCS = 2048
MIX, FINAL = 256, 320
LAST_THREE = (192, 224, 256)
SEED, DRAWS = 121829, 4096
ENDPOINTS = ('last_three_mix', 'mix', 'review_change')
ARMS = {
    'st': ('standard', None),
    'co': ('continuous', None),
    'sp': ('split', None),
    'mco': ('continuous', 'members'),
    'msp': ('split', 'members'),
    'pco': ('continuous', 'pair'),
    'psp': ('split', 'pair'),
}
CONTRASTS = (('pco', 'mco'), ('pco', 'co'), ('psp', 'msp'), ('psp', 'sp'), ('psp', 'pco'),
             *((arm, 'st') for arm in ARMS if arm != 'st'))
SUPERVISION = ['answers', 'inputs', 'tails']
PREFIXES = ('07_pair', '08_curve')
STYLES = (('Original input', mf.SLATE, '--', 'o'), ('Members', mf.TEAL, '-.', 's'),
          ('Pair', mf.BLUE, '-', 'D'))


def run_tag(start, arm):
    return f'e11v{start - 2840}{arm}'


def check_config(cfg, start, arm):
    mode, context = ARMS[arm]
    expected = dict(lm=f'{start}_base_01_rg_native', mode=mode, train_start=249698, test_start=291682,
                    test_rows=DOCS, mix=MIX, review=FINAL - MIX, adapter_lr=0. if arm == 'st' else .0024,
                    lr=.00004)
    if arm != 'st':
        expected['residual_rank'] = 4
    else:
        assert 'residual_rank' not in cfg
    if context is None:
        assert 'ffn_context' not in cfg
    else:
        expected['ffn_context'] = context
    assert {key: cfg[key] for key in expected} == expected, run_tag(start, arm)


def position_mean(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64),
                     where=denominator > 0)


def check_curve(frame, sums, counts, steps, buckets):
    keys = pd.MultiIndex.from_product([steps, buckets], names=['step', 'bucket'])
    rows = frame.set_index(['step', 'bucket'], verify_integrity=True)
    pd.testing.assert_index_equal(rows.index, keys)
    totals = sums.sum(axis=1).ravel()
    n = np.tile(counts.sum(axis=0), len(steps))
    mean = position_mean(totals, n)
    np.testing.assert_array_equal(rows['n'], n)
    np.testing.assert_allclose(rows['nll_sum'], totals, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(rows['nll'], mean, atol=1e-10, rtol=1e-12)
    exposure = rows[SUPERVISION].to_numpy().reshape(len(steps), len(buckets), len(SUPERVISION))
    np.testing.assert_array_equal(exposure, np.broadcast_to(exposure[:, :1, :], exposure.shape))
    return rows.assign(n=n, nll_sum=totals, nll=mean)


def load_runs(sources):
    panels, tables = {}, []
    support, exposure = None, None
    for start in STARTS:
        for arm in ARMS:
            run = run_tag(start, arm)
            path = f'analysis/{run}'
            check_config(json.load(sources.read(f'{path}/config.json')), start, arm)
            with np.load(sources.read(f'{path}/document_sums.npz'), allow_pickle=False) as data:
                sums = data['sums']
                counts, line, index = (data[key] for key in ('counts', 'line', 'index'))
                np.testing.assert_array_equal(data['steps'], STEPS)
                np.testing.assert_array_equal(data['buckets'], BUCKETS)
            assert sums.shape == (len(STEPS), DOCS, len(BUCKETS)) and sums.dtype == np.float64
            assert counts.shape == sums.shape[1:] and counts.dtype == np.int64
            assert line.shape == index.shape == (DOCS,) and line.dtype == np.int64 and index.dtype.names
            assert np.isfinite(sums).all() and (sums >= 0).all() and (counts >= 0).all()
            assert not sums[:, counts == 0].any()
            if support is None:
                support = counts, line, index
            else:
                for key, actual, expected in zip(('counts', 'line', 'index'), (counts, line, index), support, strict=True):
                    assert actual.dtype == expected.dtype, (run, key)
                    np.testing.assert_array_equal(actual, expected, err_msg=f'{run} {key}')
            if arm != 'st':
                np.testing.assert_array_equal(sums[0], panels[start, 'st'][0], err_msg=f'{run} initialization')
            panels[start, arm] = sums
            curve_source = f'{path}/curves.csv'
            rows = check_curve(sources.csv(curve_source), sums, counts, STEPS, BUCKETS)
            if exposure is None:
                exposure = rows[SUPERVISION]
            else:
                pd.testing.assert_frame_equal(rows[SUPERVISION], exposure, obj=f'{run} supervision')
            mode, context = ARMS[arm]
            tables.append(rows.reset_index().assign(start=start, arm=arm, run=run, mode=mode,
                                                   ffn_context=context, source=curve_source))
    return panels, support[0], pd.concat(tables, ignore_index=True)


def endpoint_losses(sums):
    last_three = [STEPS.index(step) for step in LAST_THREE]
    mixed = sums[STEPS.index(MIX)]
    return np.stack((sums[last_three].mean(axis=0), mixed, sums[STEPS.index(FINAL)] - mixed))


def bootstrap_positions(numerators, counts, draws, seed):
    """Reuse a document draw across every endpoint, contrast, and bucket."""
    docs, buckets = counts.shape
    matrix = np.ascontiguousarray(np.moveaxis(numerators, -2, 0).reshape(docs, -1))
    samples = np.empty((draws, *numerators.shape[:-2], buckets))
    rng = np.random.default_rng(seed)
    for first in range(0, draws, 32):
        block = samples[first:first + 32]
        indices = rng.integers(docs, size=(len(block), docs))
        weights = np.stack([np.bincount(row, minlength=docs) for row in indices]).astype(np.float64)
        totals = (weights @ matrix).reshape(block.shape)
        denominator = (weights @ counts).reshape((len(block),) + (1,) * (numerators.ndim - 2) + (buckets,))
        block[:] = position_mean(totals, denominator)
    return samples


def paired_values(panels, counts, *, draws=DRAWS, seed=SEED):
    endpoints = {key: endpoint_losses(sums) for key, sums in panels.items()}
    # Axes are fixed start, contrast, endpoint, document, and bucket.
    differences = np.stack([np.stack([endpoints[start, left] - endpoints[start, right]
                                      for left, right in CONTRASTS]) for start in STARTS])
    fixed = differences.mean(axis=0)
    sampled = bootstrap_positions(fixed, counts, draws, seed)
    n = counts.sum(axis=0)
    totals = fixed.sum(axis=-2)
    point = position_mean(totals, n)
    start_totals = differences.sum(axis=-2)
    start_points = position_mean(start_totals, n)
    estimates, starts = [], []
    for c, (left, right) in enumerate(CONTRASTS):
        for e, endpoint in enumerate(ENDPOINTS):
            for b, bucket in enumerate(BUCKETS):
                values = sampled[:, c, e, b]
                valid = values[np.isfinite(values)]
                lower, upper = np.percentile(valid, (2.5, 97.5)) if len(valid) else (np.nan, np.nan)
                individual = start_points[:, c, e, b]
                key = dict(left=left, right=right, endpoint=endpoint, bucket=bucket, n=n[b])
                estimates.append(dict(**key, delta_sum=totals[c, e, b], point=point[c, e, b], lower=lower,
                                      upper=upper, n_starts=len(STARTS), n_documents=len(counts), draws=draws,
                                      valid_draws=len(valid), n_negative=int((individual < 0).sum()),
                                      n_negative_draws=int((valid < 0).sum()), seed=seed))
                for i, start in enumerate(STARTS):
                    starts.append(dict(**key, start=start, left_run=run_tag(start, left),
                                       right_run=run_tag(start, right), delta_sum=start_totals[i, c, e, b],
                                       point=individual[i]))
    return pd.DataFrame(estimates), pd.DataFrame(starts)


def curve_values(curves):
    keys = ['start', 'step', 'bucket']
    reference = curves.loc[curves['arm'].eq('st')].set_index(keys, verify_integrity=True)
    rows = curves.set_index(keys)
    baseline = reference.loc[rows.index]
    detailed = rows.assign(reference_run=baseline['run'].to_numpy(), reference_nll=baseline['nll'].to_numpy(),
                           answers_millions=rows['answers'] / 1e6,
                           vs_standard_mnat=1000 * (rows['nll'].to_numpy() - baseline['nll'].to_numpy())).reset_index()
    selected = detailed.loc[detailed['bucket'].eq('tail_first') & detailed['step'].le(MIX)
                            & detailed['arm'].ne('st')]
    pooled = selected.groupby(['arm', 'step', 'answers', 'answers_millions', 'n'], as_index=False).agg(
        vs_standard_mnat=('vs_standard_mnat', 'mean'), n_starts=('start', 'size'))
    assert pooled['n_starts'].eq(len(STARTS)).all()
    return detailed, pooled


def heading(fig, title, subtitle):
    mf.heading(fig, title, subtitle)
    fig.texts[-2].set_fontsize(22)
    fig.texts[-1].set_fontsize(14)


def pair_figure(out, estimates, starts):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharex=True)
    fig.subplots_adjust(left=.19, right=.96, top=.70, bottom=.18, wspace=.70)
    heading(fig, 'How much do expert pairs help?',
            'First-mention loss averaged at mix steps 192, 224 and 256 across four fixed starts')
    color = mf.BLUE
    fig.legend(handles=[Line2D([], [], label='Mean and 95% document interval', color=color, marker='D', lw=2),
                        Line2D([], [], label='Individual fixed start', color=mf.SLATE, marker='o',
                               markerfacecolor='none', ls='none')],
               loc='upper center', bbox_to_anchor=(.53, .838), ncol=2, frameon=False)
    panels = (
        ('pco', 'Continuous with pair', (('mco', 'Members'), ('co', 'Original input'), ('st', 'Standard'))),
        ('psp', 'Top-1 with pair', (('msp', 'Members'), ('sp', 'Original input'), ('st', 'Standard'),
                                   ('pco', 'Continuous\nwith pair'))),
    )
    subset = estimates.query("endpoint == 'last_three_mix' and bucket == 'tail_first'").set_index(['left', 'right'])
    dots = starts.query("endpoint == 'last_three_mix' and bucket == 'tail_first'").set_index(['left', 'right'])
    limits = [0.]
    for ax, (arm, title, references) in zip(axes, panels, strict=True):
        ax.set_title(title, fontsize=16, weight='bold', pad=14)
        for i, (reference, _) in enumerate(references):
            row = subset.loc[(arm, reference), :]
            point, lower, upper = 1000 * row[['point', 'lower', 'upper']].to_numpy(dtype=float)
            values = 1000 * dots.loc[[(arm, reference)], 'point'].to_numpy()
            mf.whisker(ax, i - .21, point, lower, upper, color, 'D')
            offsets = np.linspace(.03, .39, len(STARTS))
            ax.scatter(values, i + offsets, s=42, facecolors='none', edgecolors=mf.SLATE, linewidths=1.4, zorder=4)
            limits.extend((lower, upper, *values))
        ax.set(yticks=range(len(references)), yticklabels=[label for _, label in references],
               ylim=(len(references) - .45, -.52), xlabel='ΔNLL (mnat)')
        ax.axvline(0, color=mf.SLATE, lw=1)
        mf.style_axis(ax)
    low, high = min(limits), max(limits)
    pad = .10 * (high - low) if high > low else 1.
    axes[0].set_xlim(low - pad, high + pad)
    axes[0].xaxis.set_major_locator(MaxNLocator(5))
    fig.text(.06, .056, 'Negative favors the pair model. Intervals resample matched documents and keep all four starts fixed.',
             color=mf.SLATE)
    mf.export(fig, out, PREFIXES[0], estimates=estimates, starts=starts)


def curve_figure(out, curves):
    detailed, pooled = curve_values(curves)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.96, top=.71, bottom=.15, wspace=.24)
    heading(fig, 'First-mention learning with expert pairs',
            'Four fixed starts on the same held-out documents')
    fig.legend(handles=[Line2D([], [], label=label, color=color, ls=line, marker=marker, lw=2, ms=7)
                        for label, color, line, marker in STYLES],
               loc='upper center', bbox_to_anchor=(.52, .836), ncol=3, frameon=False)
    for ax, suffix, title in zip(axes, ('co', 'sp'), ('Continuous', 'Top-1'), strict=True):
        ax.set_title(title, fontsize=16, weight='bold', pad=12)
        e6_figures.axis(ax)
        for prefix, (_, color, line, marker) in zip(('', 'm', 'p'), STYLES, strict=True):
            rows = pooled.loc[pooled['arm'].eq(prefix + suffix)].sort_values('step')
            ax.plot(rows['answers_millions'], rows['vs_standard_mnat'], color=color, ls=line, marker=marker,
                    lw=2.2, ms=6)
        ax.set_xlabel('Mixed training targets (millions)')
    axes[0].set_ylabel('First-mention NLL vs standard (mnat)')
    axes[0].xaxis.set_major_locator(MaxNLocator(5))
    mf.export(fig, out, PREFIXES[1], full=detailed, plotted=pooled)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if not out.is_dir() or out.is_relative_to(root / 'analysis'):
        parser.error('--out must be an existing directory outside the sealed analysis tree')
    receipt, code_dir = 'e11_source_hashes.json', 'e11_figure_sources'
    for entry in out.iterdir():
        if entry.name.startswith(PREFIXES) or entry.name in (receipt, code_dir):
            parser.error(f'output already exists at {entry}')

    sources = e6_figures.Sources(root)
    with TemporaryDirectory(dir=out) as staging, mpl.rc_context({
        'font.size': 14, 'axes.labelsize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14,
    }):
        stage = Path(staging)
        panels, counts, curves = load_runs(sources)
        pair_figure(stage, *paired_values(panels, counts))
        curve_figure(stage, curves)
        (stage / receipt).write_text(json.dumps(sources.index, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        scripts = stage / code_dir
        scripts.mkdir()
        for script in map(Path, (__file__, e6_figures.__file__, mf.__file__)):
            shutil.copyfile(script, scripts / script.name)
        (out / code_dir).mkdir()
        for script in scripts.iterdir():
            (out / code_dir / script.name).hardlink_to(script)
        for entry in sorted(stage.iterdir()):
            if entry != scripts:
                (out / entry.name).hardlink_to(entry)


if __name__ == '__main__':
    main()
