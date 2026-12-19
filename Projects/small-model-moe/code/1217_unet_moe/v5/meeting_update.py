"""Plot audited Q69 and Q72 held-world timing, stability and test loss."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import meeting_figures as mf
import qk_certify as cert
import qk_report as report


METHODS = {
    'ck059/slow': 'Direct K',
    'cq122/slow': 'Direct Q',
    'single20/slow': 'One read',
    'prevfour/event': 'Four QK',
    'oldkguard/live': 'Four K unit',
    'oldknear/live': 'Four K near zero',
    'recent26/slow': '+ Feedback',
}
Q72_METHODS = {**METHODS, 'oldzsingle/live': 'One K near zero', 'oldknear/slow': 'Four K smoothed'}
DESIGNS = {
    'q69cert': (range(174601, 174761), METHODS, 'prevfour/event', ('58_q69', '59_q69_loss')),
    'q72cert': (range(174801, 174961), Q72_METHODS, 'oldzsingle/live', ('60_q72', '61_q72_loss')),
}
LOSS_ARMS = ('ck059/slow', 'single20/slow', 'oldknear/live')
TIMING = ('restricted_k', 'terminal_review_k')
COUNTS = ('strict', 'stable_first')
LIMIT = report.JOINT - report.WARM


def audit_worlds(frame, archived, arms, worlds):
    keys = ['arm', 'world']
    grid = pd.MultiIndex.from_product((arms, worlds), names=keys)
    indexed = frame.set_index(keys, verify_integrity=True)
    assert indexed.index.sort_values().equals(grid.sort_values()), 'Incomplete held-world cohort'
    rows = indexed.loc[grid].reset_index()
    assert rows['arm'].eq(rows['label'] + '/' + rows['policy']).all()
    assert rows['inference'].eq('hard').all()
    identity = rows[list(cert.IDENTITY)]
    assert identity.notna().all().all() and identity.ne('').all().all()
    assert rows.groupby('world')[list(cert.IDENTITY)].nunique().eq(1).all().all(), 'Unpaired worlds'
    for flag in ('hit', 'terminal_review', *COUNTS):
        assert rows[flag].isin((True, False)).all(), flag
    assert (~rows['strict'] | rows['hit']).all()
    assert (~rows['stable_first'] | rows['strict']).all()
    hit, terminal = rows['hit'], rows['terminal_review']
    assert rows['confirm_k'].notna().eq(hit).all()
    assert rows['restricted_k'].eq(rows['confirm_k'].where(hit, LIMIT)).all()
    assert rows['terminal_review_k'].eq(rows['terminal_mix_k'].where(terminal, LIMIT)).all()
    for key in TIMING:
        assert rows[key].isin(report.MIX_GRID[report.STREAK - 1:]).all(), key
    columns = ['worlds', *(f'{key}_mean' for key in TIMING), *(f'{key}_count' for key in COUNTS)]
    summary = cert.arm_table(rows).set_index('arm')[columns]
    saved = archived.set_index('arm', verify_integrity=True)
    assert set(saved.index) == set(arms)
    saved = saved.loc[list(arms)]
    assert saved['worlds'].eq(len(worlds)).all()
    for metric in (*TIMING, *COUNTS):
        assert saved[f'{metric}_n'].eq(len(worlds)).all(), metric
    for key in COUNTS:
        np.testing.assert_array_equal(saved[f'{key}_count'], summary[f'{key}_count'])
        np.testing.assert_allclose(saved[f'{key}_mean'], summary[f'{key}_count'] / len(worlds), rtol=0, atol=1e-12)
    np.testing.assert_allclose(saved[columns[1:3]], summary[columns[1:3]], rtol=0, atol=1e-12)
    return rows, summary.reset_index()


def audit_learning(frame, world_rows, arms, n_worlds):
    keys = ['arm', 'step', 'panel', 'e']
    wanted = pd.MultiIndex.from_tuples([
        (arm, step, panel, e) for arm in arms for step in report.OLD_STEPS
        for panel in (cert.PANELS if step in report.BOUNDARIES else ('old_seen',)) for e in range(4)
    ], names=keys)
    rows = frame.set_index(keys, verify_integrity=True)
    assert rows.index.sort_values().equals(wanted.sort_values()), 'Incomplete scheduled loss grid'
    rows = rows.loc[wanted].reset_index()
    assert rows['worlds'].eq(n_worlds).all()
    assert rows['eval_examples_per_world'].eq(report.EVAL_ROWS).all()
    assert rows['elapsed_examples'].eq(rows['step'] * report.BATCH).all()
    assert np.isfinite(rows['nll']).all() and rows['nll'].ge(0).all()
    old_seen = rows.loc[rows['panel'].eq('old_seen')]
    rare = old_seen.loc[old_seen['e'].ne(0)]
    world_means = world_rows.groupby('arm')
    for name, mask in (('joint', rare['step'].eq(report.JOINT)),
                       ('post', rare['step'].eq(report.END)),
                       ('review_grid', rare['step'].isin(report.REVIEW_GRID))):
        pooled = rare.loc[mask].groupby('arm')['nll'].mean().loc[list(arms)]
        expected = world_means[f'old_seen_tail_{name}_mean_nll'].mean().loc[list(arms)]
        np.testing.assert_allclose(pooled, expected, rtol=0, atol=1e-12, err_msg=name)
    return old_seen


def loss_points(rows, methods):
    selected = rows.loc[rows['arm'].isin(methods)].copy()
    selected['function'] = np.where(selected['e'].eq(0), 'Common function', 'Rare functions')
    keys = ['arm', 'function', 'step', 'worlds', 'eval_examples_per_world']
    points = selected.groupby(keys, sort=False, as_index=False)['nll'].mean()
    return points.assign(updates=points['step'] - report.WARM,
                         phase=np.where(points['step'].gt(report.JOINT), 'Common-only review', 'Mixed training'))


def load(inputs, tag):
    worlds, methods, fourth, _ = DESIGNS[tag]
    manifest = inputs.manifest(tag, 'v5_qk_certify')
    settings = manifest['settings']
    spec = json.loads(inputs.member(tag, manifest, 'src/spec.json'))
    assert manifest['files']['src/spec.json'] == manifest['spec_sha256'] and spec == settings['spec']
    cert.cohort(spec['worlds'], worlds)
    arms = spec['arms']
    assert set(methods) <= set(arms)
    rows, summary = audit_worlds(inputs.csv(tag, manifest, 'world.csv'),
                                 inputs.csv(tag, manifest, 'arms.csv'), arms, worlds)
    assert set(rows['archive']) <= set(settings['input_tags'])
    parents = {entry['file']: entry['sha256'] for entry in manifest['inputs'] if entry['kind'] == 'manifest'}
    for archive, block in rows.groupby('archive', sort=False):
        path = Path('analysis') / archive / 'manifest.json'
        parent = inputs.document(path, 'input_manifest', parents[path.as_posix()])
        assert parent['kind'] in cert.KINDS
        cert.cohort(parent['settings']['options']['worlds'], worlds)
        origins = cert.Origins(inputs, parent)
        for row in block.to_dict('records'):
            origins.check(row)
    losses = audit_learning(inputs.csv(tag, manifest, 'learning.csv'), rows, arms, len(worlds))
    curves = (*LOSS_ARMS, fourth)
    selected = losses.loc[losses['arm'].isin(curves)]
    return (rows.loc[rows['arm'].isin(methods)], summary.set_index('arm').loc[list(methods)].reset_index(),
            selected, loss_points(selected, curves))


def plot_stability(summary, methods, tag):
    n, = summary['worlds'].unique()
    fig, axes = mf.plt.subplots(1, 2, figsize=(14, 7.6), sharey=True)
    fig.subplots_adjust(left=.20, right=.97, bottom=.17, top=.73, wspace=.23)
    mf.heading(fig, 'Learning speed and stability', f'{tag[:3].upper()}  ·  {n} paired held-out worlds  ·  Hard inference')
    panels = (
        ('Updates to confirmation', 'Mean mixed updates', LIMIT, np.arange(0, LIMIT + 1, 96),
         ('restricted_k_mean', 'terminal_review_k_mean'), ('First confirmation', 'Retained through review')),
        ('Worlds passing', f'Worlds out of {n}', n, np.linspace(0, n, 5),
         ('strict_count', 'stable_first_count'), ('Strict', 'Stable from confirmation')),
    )
    styles = ((mf.BLUE, 'o'), (mf.TEAL, 'D'))
    handles = []
    y = np.arange(len(methods))
    for ax, (title, xlabel, limit, ticks, fields, labels) in zip(axes, panels, strict=True):
        for field, label, (color, marker), offset in zip(fields, labels, styles, (-.19, .19), strict=True):
            values = summary[field]
            handles.append(ax.scatter(values, y + offset, color=color, marker=marker, s=37, label=label, zorder=3))
            for value, level in zip(values, y + offset, strict=True):
                text = f'{value:.5f}'.rstrip('0').rstrip('.') if field.endswith('_mean') else str(int(value))
                ax.annotate(text, (value, level), xytext=(7, 0), textcoords='offset points',
                            color=color, va='center', fontsize=11)
        ax.set(title=title, xlabel=xlabel, xlim=(-.03 * limit, 1.24 * limit), xticks=ticks,
               ylim=(len(y) - .5, -.5))
        mf.style_axis(ax)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.054, .839), ncol=4,
               frameon=False, fontsize=11)
    axes[0].set_yticks(y, list(methods.values()))
    mf.caption(fig, f'Misses contribute {LIMIT} updates to each timing mean. Stable worlds pass Strict and every rare-function check\n'
                    'from first confirmation through review.')
    return fig


def plot_loss(points, methods, fourth, tag):
    n, = points['worlds'].unique()
    fig, axes = mf.plt.subplots(2, 2, figsize=(13, 8.4), sharex='col')
    fig.subplots_adjust(left=.09, right=.97, top=.76, bottom=.15, wspace=.27, hspace=.34)
    mf.heading(fig, 'Test loss during mixed training and review',
               f'{tag[:3].upper()}  ·  Old-seen test set  ·  {n} worlds')
    styles = ((mf.BLUE, '-'), (mf.SLATE, '--'), (mf.TEAL, '-'), (mf.ORANGE, '-.'))
    lines = tuple(zip((*LOSS_ARMS, fourth), styles, strict=True))
    handles = [mf.Line2D([], [], color=color, ls=style, lw=2.2, label=methods[arm])
               for arm, (color, style) in lines]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.052, .842), ncol=4, frameon=False)
    end = report.END - report.WARM
    late_start = LIMIT - 96
    for i, function in enumerate(('Common function', 'Rare functions')):
        panel = points.loc[points['function'].eq(function)]
        for j, start in enumerate((0, late_start)):
            ax = axes[i, j]
            ax.axvspan(LIMIT, end, color=mf.PALE, linewidth=0)
            ax.axvline(LIMIT, color=mf.SLATE, lw=.9)
            for arm, (color, style) in lines:
                line = panel.loc[panel['arm'].eq(arm) & panel['updates'].ge(start)].sort_values('updates')
                ax.plot(line['updates'], line['nll'], color=color, ls=style, lw=2.1)
            ax.set_title(function if j == 0 else f'{function}, late zoom', loc='left', weight='bold')
            ax.set_xlim(start, end)
            ax.yaxis.set_major_locator(mf.MaxNLocator(4))
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color=mf.GRID)
            ax.tick_params(length=0, pad=5, labelsize=11)
            ax.margins(y=.12)
        axes[i, 0].set_ylabel('Mean NLL (nats)')
    axes[1, 0].set_xticks((0, 96, 192, 288, LIMIT, end))
    axes[1, 1].set_xticks((late_start, LIMIT, LIMIT + 64, end))
    fig.supxlabel('Updates since warm-up', y=.088)
    mf.caption(fig, 'Shading marks common-only review. The rare curve gives equal weight to functions e1–e3 and to each world.')
    return fig


def render(root, out, tag):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the execution root'
    inputs = cert.AuditInputs(root)
    snapshot = inputs.read(Path(__file__).resolve(), 'plot_source')
    for path in (mf.__file__, cert.__file__, report.__file__, Path(__file__).with_name('meeting_evidence.py')):
        inputs.read(Path(path).resolve(), 'plot_source')
    rows, summary, losses, points = load(inputs, tag)
    _, methods, fourth, (stability, learning) = DESIGNS[tag]
    hashes = pd.DataFrame(inputs.hashes)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        mf.export(plot_stability(summary, methods, tag), stage, stability, world=rows, summary=summary, hashes=hashes)
        mf.export(plot_loss(points, methods, fourth, tag), stage, learning, learning=losses, points=points, hashes=hashes)
        for stem in (stability, learning):
            (stage / f'{stem}_source.py').write_bytes(snapshot)
        files = sorted(stage.iterdir())
        for path in files:
            target = out / path.name
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
        for path in files:
            (out / path.name).hardlink_to(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tag', choices=DESIGNS, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out, args.tag)


if __name__ == '__main__':
    main()
