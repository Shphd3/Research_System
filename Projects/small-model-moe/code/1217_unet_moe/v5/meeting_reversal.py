"""Audit sealed Q51 and F04 results and render three meeting figures."""
import argparse
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import meeting_figures as mf
from meeting_evidence import SealedInputs, close


WORLDS = tuple(range(173901, 173941))
PANEL_N = 384
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
DOSES = tuple(product((2, 4, 8, 16, 32, 64, 128), (2, 6, 14, 16)))
SHOWN_DOSES = ((2, 2), (2, 16), (8, 16), (16, 16), (64, 16), (128, 16), (128, 2))
STATUSES = {'both': 'Both change', 'primary': 'Only A', 'witness': 'Only B', 'none': 'Neither'}
PANELS = (*product(('taught', 'witness', 'test'), (0, 1)),
          ('stable', 0), ('old_tail', 1), ('old_tail', 2), ('old_tail', 3))
REVERSAL_ARMS = {'uncapped': 'Count every use', 'rare_neighbor': 'Prefer rare cues', 'rare_prior': 'Rare + old gate',
                 'unit_vote': 'One vote per cue', 'learned': 'Learned transfer', 'learned_no_hidden': 'Without similarity',
                 'learned_no_role': 'Without gate overlap', 'learned_permuted': 'Shuffled features'}
EXPOSURE_ARMS = {'learned': ('Learned transfer', mf.BLUE, 'o'), 'capped': ('Capped transfer', mf.TEAL, 's'),
                 'unit_vote': ('One vote per cue', mf.ORANGE, '^')}
PAIR_ARMS = {'RX': 'Direct pair score', 'ID': 'By expert', 'rank': 'By rank', 'noise': 'Random identity',
             'ID_displaced': 'By expert, shifted', 'ID_R': 'By expert, router only'}
BUCKETS = {'all': 'Overall', 'common': 'Common', 'tail': 'Tail'}
SEED, DRAWS = 121858, 20_000
OUTPUTS = {
    'reversal': ('33_reversal', ('worlds', 'summary', 'strict', 'hashes')),
    'exposure': ('36_exposure', ('worlds', 'summary', 'hashes')),
    'pair': ('37_pair', ('estimates', 'hashes')),
}


def member(inputs, run, manifest, name):
    return inputs.read(Path('analysis') / run / name, 'member', manifest['files'][name])


def cue_archive(inputs, run, kind, axis):
    manifest = inputs.manifest(run, kind)
    settings = json.loads(member(inputs, run, manifest, 'settings.json'))
    assert settings == manifest['settings']
    assert tuple(sorted(settings['worlds'])) == WORLDS
    assert settings['panels'] == [list(panel) for panel in PANELS]
    conditions = [tuple(row) for row in settings['condition']]
    assert len(conditions) == 32 and set(conditions) == set(product((False, True), STATUSES, STATUSES))
    assert all(type(same) is bool for same, _, _ in conditions)
    arms = settings['arms']
    assert len(arms) == len(set(arms)) == 19
    coordinates = list(MARKS) if axis == 'mark' else [list(dose) for dose in DOSES]
    assert settings['marks' if axis == 'mark' else 'doses'] == coordinates
    shape = (len(arms), len(conditions), len(coordinates), len(PANELS))
    for key in ('correct', 'nll_sum'):
        assert settings['axes'][key] == ['arm', 'condition', axis, 'panel']
    assert settings['axes']['n'] == ['panel']
    counts, losses = [], []
    for world in WORLDS:
        raw = member(inputs, run, manifest, f'w{world}.npz')
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            hits, nll, n = (archive[key] for key in ('correct', 'nll_sum', 'n'))
            if axis == 'dose':
                np.testing.assert_array_equal(archive['doses'], coordinates)
        assert hits.shape == nll.shape == shape
        np.testing.assert_array_equal(n, np.full(len(PANELS), PANEL_N))
        assert ((hits >= 0) & (hits <= n) & (hits == np.floor(hits))).all()
        assert np.isfinite(nll).all()
        counts.append(hits.astype(np.int64))
        losses.append(nll)
    return manifest, settings, np.stack(counts), np.stack(losses)


def cell_mask(conditions, slots, status, panels=PANELS):
    return np.array([[p in slots and (status == 'overall' or condition[group + 1] == status)
                      for p, (_, group) in enumerate(panels)] for condition in conditions])


def cell_totals(values, mask, n):
    """Reduce [world, arm, condition, coordinate, panel] over matched cells."""
    return values.swapaxes(2, 3)[..., mask].sum(-1), int(np.broadcast_to(n, mask.shape)[mask].sum())


def strict_metrics(correct, n):
    accuracy = correct / n
    passed = accuracy >= .95
    return dict(min_accuracy=accuracy.min(axis=(2, 4)),
                conditions_passing=passed.all(axis=-1).sum(axis=2), cells_passing=passed.sum(axis=(2, 4)),
                strict=passed.all(axis=(2, 4)))


def audit_summary(archived, settings, correct, losses, *, exposure):
    axes = ['A', 'B'] if exposure else ['mark']
    coords = DOSES if exposure else tuple((mark,) for mark in MARKS)
    keys = ['arm', *axes, 'panel' if exposure else 'panel_slot', 'status']
    index = archived.set_index(keys, verify_integrity=True)
    panels = {name: [i for i, (label, _) in enumerate(PANELS) if label == name]
              for name, _ in PANELS} if exposure else {i: [i] for i in range(len(PANELS))}
    # Reduce across worlds once, while preserving the archive's slot or panel grouping.
    hits, nll = (value.sum(axis=0, keepdims=True) for value in (correct, losses))
    n = np.full(len(PANELS), len(WORLDS) * PANEL_N)
    for panel, slots in panels.items():
        statuses = STATUSES if PANELS[slots[0]][0] in ('taught', 'witness', 'test') else ('overall',)
        for status in statuses:
            mask = cell_mask(settings['condition'], slots, status)
            expected, denom = cell_totals(hits, mask, n)
            expected_loss, _ = cell_totals(nll, mask, n)
            wanted = [(arm, *coord, panel, status) for arm in settings['arms'] for coord in coords]
            rows = index.loc[wanted]
            assert rows['worlds'].eq(len(WORLDS)).all() and rows['n'].eq(denom).all()
            np.testing.assert_array_equal(rows['correct'], expected.ravel())
            close(rows['accuracy'], expected.ravel() / denom, name='Archived clean accuracy')
            close(rows['nll'], expected_loss.ravel() / denom, name='Archived expected NLL')


def audit_strict(archived, settings, metrics):
    keys = ['world', 'arm', 'A', 'B']
    index = archived.assign(world=archived['world'].astype(str)).set_index(keys, verify_integrity=True)
    axis = [(arm, *dose) for arm in settings['arms'] for dose in DOSES]
    wanted = [(str(world), *key) for world in WORLDS for key in axis]
    rows = index.loc[wanted]
    for key in ('conditions_passing', 'cells_passing'):
        np.testing.assert_array_equal(rows[key], metrics[key].ravel())
    np.testing.assert_array_equal(rows['worlds_passing'], metrics['strict'].ravel())
    close(rows['min_accuracy'], metrics['min_accuracy'].ravel(), name='Archived world minimum')
    pooled = index.loc[[("pooled", *key) for key in axis]]
    assert pooled['worlds'].eq(len(WORLDS)).all()
    np.testing.assert_array_equal(pooled['worlds_passing'], metrics['strict'].sum(0).ravel())


def reversal_tables(settings, correct):
    arms, conditions = settings['arms'], settings['condition']
    n = np.full(len(PANELS), PANEL_N)
    endpoint = correct[:, :, :, -1:, :]
    metrics = strict_metrics(correct, n)
    strict = pd.DataFrame([
        dict(arm=arm, mark=mark, worlds=len(WORLDS), passes=int(metrics['strict'][:, a, m].sum()))
        for a, arm in enumerate(arms) for m, mark in enumerate(MARKS)])
    rows = []
    for status in (*STATUSES, 'old_tail'):
        mask = (cell_mask(conditions, (7, 8, 9), 'overall') if status == 'old_tail'
                else cell_mask(conditions, (4, 5), status))
        hits, denom = cell_totals(endpoint, mask, n)
        assert mask.sum() == (96 if status == 'old_tail' else 16)
        for arm, method in REVERSAL_ARMS.items():
            a = arms.index(arm)
            for w, world in enumerate(WORLDS):
                count = int(hits[w, a, 0])
                rows.append(dict(world=world, arm=arm, method=method, group=status, mark=128, correct=count, n=denom,
                                 accuracy_pct=100 * count / denom, strict=bool(metrics['strict'][w, a, -1])))
    worlds = pd.DataFrame(rows)
    summary = worlds.groupby(['arm', 'method', 'group', 'mark'], sort=False, as_index=False).agg(
        correct=('correct', 'sum'), n=('n', 'sum'), worlds=('world', 'size'))
    summary['accuracy_pct'] = 100 * summary['correct'] / summary['n']
    return dict(worlds=worlds, summary=summary, strict=strict)


def exposure_tables(settings, correct, metrics):
    hits, denom = cell_totals(correct, cell_mask(settings['condition'], (4, 5), 'overall'),
                             np.full(len(PANELS), PANEL_N))
    assert denom == 64 * PANEL_N
    draws = np.random.default_rng(SEED).integers(len(WORLDS), size=(DRAWS, len(WORLDS)))
    worlds, summary = [], []
    for arm, (label, _, _) in EXPOSURE_ARMS.items():
        ai = settings['arms'].index(arm)
        for position, (a, b) in enumerate(SHOWN_DOSES):
            di = DOSES.index((a, b))
            count = hits[:, ai, di]
            accuracy = 100 * count / denom
            lower, upper = np.percentile(accuracy[draws].mean(axis=1), (2.5, 97.5))
            passes = metrics['strict'][:, ai, di]
            shared = dict(arm=arm, method=label, A=a, B=b, position=position)
            for i, world in enumerate(WORLDS):
                worlds.append(dict(**shared, world=world, correct=int(count[i]), n=denom, accuracy_pct=accuracy[i],
                                   min_accuracy=float(metrics['min_accuracy'][i, ai, di]), strict=bool(passes[i])))
            summary.append(dict(**shared, worlds=len(WORLDS), correct=int(count.sum()), n=denom * len(WORLDS),
                                accuracy_pct=accuracy.mean(), lower_pct=lower, upper_pct=upper,
                                strict_passes=int(passes.sum()), bootstrap_seed=SEED, bootstrap_draws=DRAWS))
    return dict(worlds=pd.DataFrame(worlds), summary=pd.DataFrame(summary))


def pair_estimates(pooled, paired, *, models=4):
    keys = ['policy', 'bucket']
    requested = [*product(PAIR_ARMS, BUCKETS), ('oracle', 'all'), ('oracle', 'tail')]
    aggregate = pooled.loc[pooled['scope'].eq('anchor')].set_index(keys, verify_integrity=True)
    comparisons = paired.loc[paired['scope'].eq('anchor') & paired['reference_scope'].eq('anchor')
                             & paired['reference'].eq('native')].set_index(keys, verify_integrity=True)
    rows = comparisons.loc[requested].copy()
    values = aggregate.loc[requested]
    native = aggregate.loc['native'].loc[rows.index.get_level_values('bucket')]
    for block in (rows, values, native):
        assert block['n_models'].eq(models).all()
        np.testing.assert_array_equal(block['n'], rows['n'])
    denom = rows['n'].to_numpy() * models
    assert (denom > 0).all()
    np.testing.assert_array_equal(values['model_token_count'], denom)
    np.testing.assert_array_equal(native['model_token_count'], denom)
    close(values['nll'], values['nll_sum'].to_numpy() / denom, name='Policy NLL')
    delta = (values['nll_sum'].to_numpy() - native['nll_sum'].to_numpy()) / denom
    close(values['delta_vs_native'], delta, name='Pooled policy minus native')
    close(rows['point'], delta, name='Paired policy minus native')
    assert rows['draws'].eq(4096).all() and rows['valid_draws'].eq(rows['draws']).all()
    assert np.isfinite(rows[['point', 'lower', 'upper']]).all().all() and rows['lower'].le(rows['upper']).all()
    rows['model_token_count'] = denom
    rows['delta_vs_native'] = values['delta_vs_native']
    for key in ('nll_sum', 'nll', 'switched', 'switch_fraction', 'nondeployable'):
        rows[key] = values[key]
    rows = rows.reset_index()
    rows['plotted'] = rows['policy'].ne('oracle')
    rows['method'] = rows['policy'].map(dict(PAIR_ARMS, oracle='Answer-aware oracle'))
    return mf.intervals_in_millinats(rows)


def plot_reversal(summary, strict):
    from matplotlib.colors import LinearSegmentedColormap

    fig = mf.plt.figure(figsize=(15.5, 8))
    mf.heading(fig, '33   Which examples should change a new prediction?',
               '40 new worlds   /   A appeared 128 times, B appeared 16 times, and C was unseen')
    ax = fig.add_axes([.245, .215, .715, .535])
    groups = (*STATUSES, 'old_tail')
    values = summary.pivot(index='arm', columns='group', values='accuracy_pct').loc[list(REVERSAL_ARMS), list(groups)]
    passes = strict.loc[strict['mark'].eq(128)].set_index('arm')['passes'].loc[list(REVERSAL_ARMS)]
    cmap = LinearSegmentedColormap.from_list('accuracy', ['#A24A16', '#F7EDDE', '#244899'])
    for row, arm in enumerate(REVERSAL_ARMS):
        for col, group in enumerate(groups):
            value = values.loc[arm, group]
            color = cmap(value / 100)
            red, green, blue = color[:3]
            rgb = np.array([red, green, blue])
            luminance = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4) @ [.2126, .7152, .0722]
            ax.add_patch(mf.Rectangle((col - .48, row - .47), .96, .94, color=color, lw=0))
            ax.text(col, row, f'{value:.2f}', ha='center', va='center', weight='bold',
                    color='#11151B' if luminance > .18 else 'white')
        ax.add_patch(mf.Rectangle((4.88, row - .47), 1.04, .94, color=mf.PALE, lw=0))
        ax.text(5.4, row, f'{passes[arm]}', ha='center', va='center', weight='bold')
    ax.set(xlim=(-.5, 6), ylim=(7.5, -.5), yticks=range(len(REVERSAL_ARMS)),
           yticklabels=list(REVERSAL_ARMS.values()), xticks=[0, 1, 2, 3, 4, 5.4],
           xticklabels=[*STATUSES.values(), 'Old tail', 'Pass / 40'])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=10, labelsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(1.5, 1.095, 'Unseen cue C accuracy (%)', transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', weight='bold')
    ax.text(4, 1.095, 'Accuracy (%)', transform=ax.get_xaxis_transform(), ha='center', va='bottom', weight='bold')
    mf.caption(fig, 'C should change only when both A and B change. The accuracy columns pool repeated evaluation tables across 32 arrangements.\n'
                    'A world passes only if accuracy is at least 95% in each of the ten panels under every arrangement.')
    return fig


def plot_exposure(summary):
    fig, (left, right) = mf.plt.subplots(1, 2, figsize=(15.5, 8))
    fig.subplots_adjust(left=.08, right=.97, bottom=.225, top=.735, wspace=.30)
    mf.heading(fig, '36   Too little evidence can mislead the gate',
               '40 worlds   /   Earlier support subsets from the same stream   /   Frozen routing parameters')
    x = np.arange(len(SHOWN_DOSES))
    labels = [f'{a} / {b}' for a, b in SHOWN_DOSES]
    handles = []
    for (arm, (label, color, marker)), offset in zip(EXPOSURE_ARMS.items(), (-.19, 0., .19), strict=True):
        rows = summary.loc[summary['arm'].eq(arm)].sort_values('position')
        positions = x + offset
        left.vlines(positions, rows['lower_pct'], rows['upper_pct'], color=color, lw=1.5, zorder=2)
        for ax, key in ((left, 'accuracy_pct'), (right, 'strict_passes')):
            ax.plot(positions, rows[key], marker=marker, color=color, ls='none', ms=7,
                    markeredgecolor='white', markeredgewidth=.6, zorder=3)
        handles.append(mf.Line2D([], [], color=color, marker=marker, ls='none', label=label))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.05, .84), ncol=3, frameon=False)
    for ax in (left, right):
        ax.set(xticks=x, xticklabels=labels, xlim=(-.5, len(x) - .5), xlabel='Examples retained per cue (A / B)')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=mf.GRID)
        ax.tick_params(length=0, pad=7, labelsize=11)
    left.set(ylim=(91.5, 100.5), yticks=[92, 94, 96, 98, 100])
    right.set(ylim=(-1, 41), yticks=[0, 10, 20, 30, 40])
    left.set_title('Unseen cue C accuracy (%) · expanded scale', loc='left', weight='bold', pad=10)
    right.set_title('Worlds passing all criteria (out of 40)', loc='left', weight='bold', pad=10)
    mf.caption(fig, 'Support counts use the first A and B examples at each dose with no retraining. Left whiskers show 95% world bootstrap intervals.\n'
                    'Passes require at least 95% accuracy in every panel under all 32 arrangements.')
    return fig


def plot_pair(estimates):
    fig, axes = mf.plt.subplots(1, 3, figsize=(15.5, 8))
    fig.subplots_adjust(left=.225, right=.965, bottom=.21, top=.685, wspace=.28)
    mf.heading(fig, '37   Can a gate predict which expert to replace?',
               'The highest-ranked expert stays in the pair   /   Four models evaluated on the same documents')
    oracle = estimates.loc[~estimates['plotted']].set_index('bucket')['point_millinats']
    strip = f'Answer-aware oracle loss reduction   ·   Overall {-oracle["all"]:.2f}   ·   Tail {-oracle["tail"]:.2f} millinats'
    fig.text(.06, .803, strip, va='center', color=mf.SLATE, fontsize=12,
             bbox=dict(boxstyle='square,pad=.5', facecolor=mf.PALE, edgecolor='none'))
    styles = ((mf.SLATE, 's'), (mf.BLUE, 'o'), (mf.TEAL, '^'), (mf.ORANGE, 'D'), (mf.SLATE, 'v'), (mf.BLUE, 'P'))
    for i, (ax, (bucket, title)) in enumerate(zip(axes, BUCKETS.items(), strict=True)):
        rows = estimates.loc[estimates['plotted'] & estimates['bucket'].eq(bucket)].set_index('policy')
        for y, (policy, (color, marker)) in enumerate(zip(PAIR_ARMS, styles, strict=True)):
            row = rows.loc[policy]
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, facecolor=mf.PALE, zorder=0)
            mf.whisker(ax, y, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
        mf.axis_range(ax, rows, ticks=4)
        ax.set(yticks=range(len(PAIR_ARMS)), yticklabels=list(PAIR_ARMS.values()) if i == 0 else [''] * len(PAIR_ARMS),
               ylim=(len(PAIR_ARMS) - .5, -.5))
        ax.set_title(title, loc='left', weight='bold', pad=12)
        ax.tick_params(labelsize=11)
    fig.supxlabel('Loss difference vs. native pair (millinats)', x=.595, y=.125, fontsize=13)
    mf.caption(fig, 'Negative values indicate lower loss. Whiskers show paired 95% document bootstrap intervals.\n'
                    'Panels use separate scales. The shifted control takes decisions from a different document.')
    return fig


def hash_table(inputs):
    for name in (__file__, mf.__file__, SealedInputs.manifest.__code__.co_filename):
        inputs.read(Path(name).resolve(), 'plot_source')
    return pd.DataFrame(inputs.hashes).drop_duplicates()


def render(root, out, only):
    root, out = root.resolve(), out.resolve()
    assert out.is_dir() and not out.is_relative_to(root), '--out must be an existing directory outside the execution root'
    assert len(only) == len(set(only))
    targets = [f'{stem}{suffix}' for key in only for stem, tables in (OUTPUTS[key],)
               for suffix in ('.svg', '.pdf', '.png', *(f'_{table}.csv' for table in tables))]
    for name in targets:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        if 'reversal' in only or 'exposure' in only:
            inputs = SealedInputs(root)
            run = 'q51eval'
            manifest, settings, correct, loss = cue_archive(inputs, run, 'v5_qk_cue_router_eval', 'mark')
            audit_summary(inputs.csv(run, manifest, 'summary.csv'), settings, correct, loss, exposure=False)
            del loss
        if 'reversal' in only:
            tables = reversal_tables(settings, correct)
            mf.export(plot_reversal(tables['summary'], tables['strict']), stage, OUTPUTS['reversal'][0],
                      **tables, hashes=hash_table(inputs))
        if 'exposure' in only:
            run = 'q51exposure'
            exposure, design, hits, loss = cue_archive(inputs, run, 'v5_qk_cue_exposure', 'dose')
            reference = exposure['inputs']['reference']
            manifest_file = 'analysis/q51eval/manifest.json'
            source_hash, = (row['sha256'] for row in inputs.hashes if row['file'] == manifest_file)
            assert reference['sha256'] == source_hash
            assert exposure['inputs']['cache'] == manifest['inputs']['cache']
            assert exposure['inputs']['fitted'] == manifest['inputs']['fitted']
            assert all(design[key] == settings[key] for key in ('worlds', 'condition', 'panels', 'arms'))
            assert design['full_dose'] == [128, 16] and design['reference_mark'] == 128 and design['strict_threshold'] == .95
            np.testing.assert_array_equal(hits[:, :, :, DOSES.index((128, 16))], correct[:, :, :, -1])
            audit_summary(inputs.csv(run, exposure, 'summary.csv'), design, hits, loss, exposure=True)
            metrics = strict_metrics(hits, np.full(len(PANELS), PANEL_N))
            audit_strict(inputs.csv(run, exposure, 'strict.csv'), design, metrics)
            tables = exposure_tables(design, hits, metrics)
            mf.export(plot_exposure(tables['summary']), stage, OUTPUTS['exposure'][0], **tables, hashes=hash_table(inputs))
        if 'pair' in only:
            inputs = SealedInputs(root)
            run = 'f04dev'
            manifest = inputs.manifest(run, 'v5_ffn_allocation')
            assert manifest['settings']['scopes']['anchor'] == 3 and len(manifest['sources']) == 4
            pooled, paired = (inputs.csv(run, manifest, name) for name in ('pooled.csv', 'paired.csv'))
            estimates = pair_estimates(pooled, paired)
            mf.export(plot_pair(estimates), stage, OUTPUTS['pair'][0], estimates=estimates, hashes=hash_table(inputs))
        for name in targets:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=tuple(OUTPUTS), nargs='+', default=tuple(OUTPUTS))
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
