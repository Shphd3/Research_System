"""Render sealed evidence for routing repair, cue timing and training cost."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import meeting_core as mc
import meeting_transfer as mt
import meeting_validation as mv
from meeting_figures import (BLUE, DARK, GRID, ORANGE, SLATE, TEAL, Line2D, MaxNLocator,
                             caption, export, heading, np, pd, plt, style_axis, whisker)


WORLDS = mv.KEEP_WORLDS
MARKS, RULES = mt.MARKS, mt.RULES
REPAIR_STYLES = {
    'gate_ce': ('One read', ORANGE, 's', '-.'),
    'local_replay': ('Replay', SLATE, 'v', ':'),
    'repair_ab': ('Single batch', TEAL, '^', '--'),
    'recur_ab': ('Two batches', BLUE, 'o', '-'),
    'recur_free': ('Two batches, no replay', '#793F82', 'D', '--'),
}
WRITE_ARMS = ('repair_ab', 'recur_ab')
TIMING_STYLES = {
    'gate_ce': ('Direct CE', ORANGE, 's', '-.'),
    'size_ab': ('Random eligible, same count', SLATE, 'v', ':'),
    'any_ab': ('Same expert only', TEAL, '^', '--'),
    'recur_ab': ('Similar features + same expert', BLUE, 'o', '-'),
    'exact_ab': ('Exact pair + same expert', '#793F82', 'D', '--'),
}
SCHEDULES = {'regular': 'Regular', 'shuffle': 'Shuffled', 'gapped': 'No adjacent repeat'}
TIMING_CONTROLS = ('exact_ab', 'any_ab', 'cosine_ab', 'size_ab', 'anysize_ab')
TIMING_ARMS = ('freeze', 'gate_ce', 'repair_ab', 'recur_ab', *TIMING_CONTROLS)
COST_ARMS = {
    'shared': 'Shared QK', 'tiedEqual': 'Tied QK, equal rates', 'safe': 'Protected QK gains',
    'qonly': 'Lightweight Q gains', 'kinit': 'Single selected K gain', 'kblend': 'Blended K gains',
}
COST_BUNDLE = 'analysis/q30cost'
PARAMETERS = ('trainable_params', 'logical_params', 'stored_params', 'nominal_active_params')
COST_AXES = (
    ('Rare examples', 'Rare examples to confirmation or cap', (('rare_examples_at_k', 1),)),
    ('Training matrix compute', 'Training matrix MACs (millions)',
     (('train_matmul_mac_at_k', 1e-6), ('train_matmul_mac_full', 1e-6))),
    ('Update time', 'Update time (seconds)', (('seconds_at_k', 1), ('seconds_full', 1))),
)


def accuracy_tables(rules, worlds, arms, seed):
    grid = mc.grid(mv.world_accuracy(rules), world=worlds, arm=arms, update=MARKS, panel=RULES)
    initial = rules.loc[rules['update'].eq(0)].pivot(index=['world', 'panel', 'rule'], columns='arm', values='accuracy')
    np.testing.assert_array_equal(initial.to_numpy(), np.broadcast_to(initial[['freeze']].to_numpy(), initial.shape))
    cells = grid.pivot(index=['world', 'arm', 'update'], columns='panel', values='accuracy').reset_index()
    retained = ('held_common', 'old_rare', 'old_common')
    baseline = (cells.loc[cells['arm'].eq('freeze') & cells['update'].eq(0), ['world', *retained]]
                .rename(columns={panel: f'{panel}_frozen' for panel in retained}))
    cells = cells.merge(baseline, on='world', validate='many_to_one')
    checks = ['new_rare_pass']
    cells[checks[0]] = cells['new_rare'].ge(.95)
    for panel in retained:
        flag = f'{panel}_pass'
        cells[flag] = cells[panel].ge(cells[f'{panel}_frozen'] - .01)
        checks.append(flag)
    cells['strict'] = cells[checks].all(axis=1)
    cells = cells.sort_values(['world', 'arm', 'update'])
    # Reverse cumulative AND marks checkpoints whose pass persists through 128.
    reverse = cells.iloc[::-1]
    sustained = reverse.groupby(['world', 'arm'])['strict'].cummin()
    cells['continued_pass'] = sustained
    onset = (cells['update'].where(cells['continued_pass']).groupby([cells['world'], cells['arm']])
             .transform('min'))
    endpoints = cells.assign(continued_pass_onset=onset).loc[lambda rows: rows['update'].eq(MARKS[-1])]
    estimate = mc.intervals(seed, worlds)
    summary, strict_ci = mc.summarize(endpoints.assign(strict_count=endpoints['strict'].astype(int)),
                                     ('arm',), ('strict_count',), ('strict',), estimate)
    summary = summary.rename(columns={'strict_sum': 'strict_passes', 'strict_count_mean': 'strict_fraction'})
    return dict(rules=rules, curve_worlds=grid,
                curve_estimates=mv.estimates(grid, ['panel', 'arm', 'update'], worlds, seed),
                checkpoints=cells, endpoints=endpoints, strict_summary=summary, strict_intervals=strict_ci)


def write_counts(updates, replacements, worlds):
    steps = range(1, MARKS[-1] + 1)
    writes = mc.grid(updates.loc[updates['arm'].isin(WRITE_ARMS)], world=worlds, arm=WRITE_ARMS, update=steps)
    rows = replacements.set_index(['world', 'update', 'slot'], verify_integrity=True).reset_index()
    assert rows['slot'].isin(range(64)).all()
    assigned = rows.groupby(['world', 'update'], as_index=False).size()
    assert mc.grid(assigned, world=worlds, update=steps)['size'].eq(6).all()
    selected = []
    for row in writes.itertuples(index=False):
        positions = json.loads(row.admitted_positions)
        assert len(positions) == len(set(positions)) == row.admitted
        assert all(type(slot) is int and 0 <= slot < 64 for slot in positions)
        selected.extend((row.world, row.arm, row.update, slot) for slot in positions)
    slots = pd.DataFrame(selected, columns=['world', 'arm', 'update', 'slot'])
    slots = slots.merge(rows[['world', 'update', 'slot']], on=['world', 'update', 'slot'],
                        how='left', validate='many_to_one', indicator=True)
    slots['is_new'] = slots.pop('_merge').eq('both')
    new = slots.groupby(['world', 'arm', 'update'], as_index=False)['is_new'].sum()
    counts = writes.merge(new, on=['world', 'arm', 'update'], how='left', validate='one_to_one')
    has_admitted = counts['admitted'].ne(0)
    assert counts['is_new'].isna().eq(~has_admitted).all()
    counts['new_writes'] = counts.pop('is_new').where(has_admitted, 0).astype(int)
    counts['old_writes'] = counts['admitted'] - counts['new_writes']
    assert counts['new_writes'].between(0, 6).all() and counts['old_writes'].between(0, 58).all()
    return counts.groupby(['world', 'arm'], as_index=False)[['new_writes', 'old_writes']].sum(), slots


def plot_curve(ax, estimates, styles, title, xlabel, *, hollow_exact=False):
    mv.line_axis(ax, title)
    x = np.arange(len(MARKS))
    for arm, (_, color, marker, linestyle) in styles.items():
        rows = estimates.loc[estimates['arm'].eq(arm)].sort_values('update')
        if hollow_exact and arm == 'exact_ab':
            ax.plot(x, rows['point'], color=color, ls='none', marker=marker, ms=7, markevery=(0, 2),
                    markerfacecolor='none', markeredgewidth=1.5, zorder=5)
        else:
            ax.plot(x, rows['point'], color=color, ls=linestyle, marker=marker, ms=4.5, lw=1.8, zorder=3)
    ax.set(xticks=x, xticklabels=MARKS, xlabel=xlabel, ylabel='Accuracy (%)')
    ax.margins(y=.10)


def repair(inputs):
    rules = pd.concat([mv.channel_rows(inputs, tag, WORLDS, arms) for tag, arms in (
        ('q33a', ('freeze', 'gate_ce')), ('q36p', ('local_replay',)),
        ('q36a', (*WRITE_ARMS, 'recur_free')))], ignore_index=True)
    tables = accuracy_tables(rules, WORLDS, ('freeze', *REPAIR_STYLES), 121836)
    bundle = 'analysis/q36a'
    writes, slots = write_counts(inputs.read(bundle, 'updates.csv'), inputs.read(bundle, 'replacements.csv'), WORLDS)
    totals = writes.groupby('arm')[['new_writes', 'old_writes']].sum().loc[list(WRITE_ARMS)]
    np.testing.assert_array_equal(totals.to_numpy(), [[28268, 5495], [25159, 80]])
    _, write_ci = mc.summarize(writes, ('arm',), ('new_writes', 'old_writes'), (), mc.intervals(121836, WORLDS))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.4))
    fig.subplots_adjust(left=.095, right=.96, bottom=.16, top=.75, wspace=.30, hspace=.58)
    heading(fig, '21   Learning new exceptions and preserving existing rules',
            'Q36 confirmation · 40 worlds · blended-key inference')
    mv.line_legend(fig, REPAIR_STYLES, 5)
    estimates = tables['curve_estimates']
    for ax, panel in zip(axes.flat[:3], ('new_rare', 'held_common', 'old_rare'), strict=True):
        plot_curve(ax, estimates.loc[estimates['panel'].eq(panel)], REPAIR_STYLES,
                   mv.PANELS[panel], 'Examples per new pair')
    ax = axes[1, 1]
    ax.set_title('Examples selected for routing updates', loc='left', weight='bold', pad=10)
    write_index = write_ci.set_index(['arm', 'metric'], verify_integrity=True)
    positions, labels = [], []
    for method_index, arm in enumerate(WRITE_ARMS):
        for offset, metric, name in ((0, 'new_writes', 'New'), (1, 'old_writes', 'Old')):
            position = 2.5 * method_index + offset
            row = write_index.loc[arm, metric]
            whisker(ax, position, row['point'], row['lower'], row['upper'], REPAIR_STYLES[arm][1],
                    'o' if offset == 0 else 's')
            positions.append(position)
            labels.append(f'{REPAIR_STYLES[arm][0]} · {name}')
    ax.set(yticks=positions, yticklabels=labels, ylim=(4.05, -.55), xlabel='Mean selected examples per world')
    ax.set_xlim(left=0)
    style_axis(ax)
    caption(fig, 'Write counts cover all 128 updates. Whiskers show 95% world bootstrap intervals.\n'
                 'Strict passes require at least 95% on new exceptions and each retention panel within one point of its frozen baseline or higher.')
    return fig, dict(**tables, write_worlds=writes, write_estimates=write_ci, admitted_slots=slots)


def timing_sources(inputs):
    first, rest = mc.DEV[:1], mc.DEV[1:]
    regular = [('q37r', mc.DEV, TIMING_CONTROLS)]
    for suffix, worlds in (('a', first), ('b', rest)):
        regular.extend(((f'q35{suffix}', worlds, ('repair_ab', 'recur_ab')),
                        (f'q31{suffix}', worlds, ('freeze', 'gate_ce'))))
    sources = {'regular': regular,
               'shuffle': [('q37s0', first, TIMING_ARMS), ('q37s1', rest, TIMING_ARMS)],
               'gapped': [('q37g', mc.DEV, TIMING_ARMS)]}
    for schedule, specs in sources.items():
        parts = []
        for tag, worlds, arms in specs:
            rows = mv.channel_rows(inputs, tag, worlds, arms)
            if tag.startswith('q37'):
                settings = inputs.manifest('analysis/' + tag)['settings']
                assert (settings['study'], settings['timing']) == ('timing', schedule)
            parts.append(rows)
        yield schedule, pd.concat(parts, ignore_index=True)


def timing(inputs):
    by_schedule = []
    for schedule, rows in timing_sources(inputs):
        baseline = rows.loc[rows['arm'].eq('freeze') & rows['update'].eq(0)]
        baseline = baseline.set_index(['world', 'panel', 'rule'])['accuracy'].sort_index()
        if schedule == 'regular':
            regular_baseline = baseline
        else:
            pd.testing.assert_series_equal(baseline, regular_baseline, check_exact=True)
        tables = accuracy_tables(rows, mc.DEV, TIMING_ARMS, 121837)
        by_schedule.append({key: frame.assign(schedule=schedule, schedule_label=SCHEDULES[schedule])
                            for key, frame in tables.items()})
    combined = {key: pd.concat([tables[key] for tables in by_schedule], ignore_index=True) for key in by_schedule[0]}
    fig, axes = plt.subplots(2, 3, figsize=(17.7, 9.5), gridspec_kw={'height_ratios': (1.25, 1)})
    fig.subplots_adjust(left=.18, right=.967, bottom=.16, top=.75, wspace=.34, hspace=.62)
    heading(fig, '22   Learning under three exception schedules',
            'Q37 timing comparison · 40 matched worlds per schedule · 768 inserted examples per world')
    mv.line_legend(fig, TIMING_STYLES, 5)
    for col, (schedule, title) in enumerate(SCHEDULES.items()):
        levels = combined['curve_estimates']
        group = levels.loc[levels['schedule'].eq(schedule) & levels['panel'].eq('new_rare')]
        plot_curve(axes[0, col], group, TIMING_STYLES, title, 'Updates', hollow_exact=True)
        axes[0, col].set(ylim=(-2, 103), yticks=(0, 25, 50, 75, 100))
        summary = combined['strict_summary'].loc[lambda rows: rows['schedule'].eq(schedule)].set_index('arm')
        ax = axes[1, col]
        style_axis(ax)
        for y, (arm, (_, color, marker, _)) in enumerate(TIMING_STYLES.items()):
            count = int(summary.loc[arm, 'strict_passes'])
            ax.plot(count, y, color=color, marker=marker, ls='none', ms=7,
                    markerfacecolor='none' if arm == 'exact_ab' else color)
        ax.set(xlim=(-2, 42), xticks=(0, 10, 20, 30, 40), ylim=(len(TIMING_STYLES) - .5, -.5),
               yticks=range(len(TIMING_STYLES)), xlabel='Strict passes out of 40')
        ax.set_yticklabels([name for name, *_ in TIMING_STYLES.values()] if col == 0 else [])
        ax.tick_params(axis='y', labelsize=10)
    caption(fig, 'Strict passes require at least 95% on new exceptions and each retention panel within one point of its frozen baseline or higher.\n'
                 'Hollow diamonds mark the exact-pair control, including where it overlaps the feature-based curve.')
    return fig, combined


def cost_tables(frame, worlds):
    rows = mc.grid(frame.loc[frame['arm'].isin(COST_ARMS)], world=worlds, arm=COST_ARMS)
    metrics = ('restricted_k', 'examples_with_warm_at_k', 'aux_targets', *PARAMETERS,
               *(metric for _, _, fields in COST_AXES for metric, _ in fields))
    mc.validate_metrics(rows, metrics, ())
    assert rows[list(metrics)].ge(0).all().all()
    assert rows['examples_with_warm_at_k'].ge(rows['rare_examples_at_k']).all()
    for at_k, full in (('train_matmul_mac_at_k', 'train_matmul_mac_full'), ('seconds_at_k', 'seconds_full')):
        assert rows[full].ge(rows[at_k]).all()
    summary, estimates = mc.summarize(rows, ('arm',), metrics, ('strict', 'hit'), mc.intervals(121830, worlds))
    return dict(worlds=rows, summary=summary, estimates=estimates)


def cost(inputs):
    tables = cost_tables(inputs.read(COST_BUNDLE, 'world.csv'), WORLDS)
    summary = tables['summary'].set_index('arm')
    points = tables['estimates'].set_index(['arm', 'metric'], verify_integrity=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.8), sharey=True)
    fig.subplots_adjust(left=.23, right=.966, bottom=.21, top=.71, wspace=.33)
    heading(fig, '23   Training cost to confirmation and review end',
            'Q30 confirmation · 40 worlds · strict passes shown beside each method')
    fig.legend(handles=[Line2D([], [], marker=marker, color=color, ls='none', label=label)
                        for label, color, marker in (('To confirmation or cap', BLUE, 'o'),
                                                     ('Through review end', TEAL, 'D'))],
               loc='upper left', bbox_to_anchor=(.055, .83), ncol=2, frameon=False)
    for ax, (title, xlabel, fields) in zip(axes, COST_AXES, strict=True):
        ax.set_title(title, loc='left', fontsize=15, weight='bold', pad=12)
        for y, arm in enumerate(COST_ARMS):
            for i, (metric, scale) in enumerate(fields):
                row = points.loc[arm, metric]
                offset = (-.16, .16)[i] if len(fields) == 2 else 0
                whisker(ax, y + offset, *(scale * row[key] for key in ('point', 'lower', 'upper')),
                        (BLUE, TEAL)[i], ('o', 'D')[i])
        ax.set(yticks=range(len(COST_ARMS)), ylim=(len(COST_ARMS) - .5, -.5), xlabel=xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        style_axis(ax)
    axes[0].set_yticklabels([f'{label}   {int(summary.loc[arm, "strict_sum"])}/40'
                            for arm, label in COST_ARMS.items()])
    caption(fig, 'Means and 95% world bootstrap intervals. Misses use the mixed-training cap for the confirmation endpoint.\n'
                 'Matrix compute and update time include warm-up and common cue pretraining as charged in the source ledger.')
    return fig, tables


FIGURES = {'21_repair': repair, '22_timing': timing, '23_cost': cost}


def render(root, out, only=tuple(FIGURES)):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if any(path.name.startswith((stem + '.', stem + '_')) for stem in only):
            raise FileExistsError(path)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for stem in only:
            inputs = mc.SealedCSVs(root)
            fig, tables = FIGURES[stem](inputs)
            hashes = inputs.provenance().to_dict('records')
            for source in (Path(__file__), Path(mv.__file__), Path(mt.__file__)):
                hashes.append(dict(kind='plot_source', file=str(source.resolve()),
                                   sha256=sha256(source.read_bytes()).hexdigest()))
            for bundle, (_, raw, _) in inputs.manifests.items():
                name = f'{stem}_{Path(bundle).name}_input_manifest.json'
                (stage / name).write_bytes(raw)
                hashes.append(dict(kind='manifest_copy', file=bundle + '/manifest.json',
                                   sha256=sha256(raw).hexdigest(), exported_file=name))
            export(fig, stage, stem, hashes=pd.DataFrame(hashes), **tables)
            members = sorted(path for path in stage.iterdir() if path.name.startswith((stem + '.', stem + '_')))
            files = {path.name: sha256(path.read_bytes()).hexdigest() for path in members}
            manifest = stage / f'{stem}_manifest.json'
            manifest.write_text(json.dumps(dict(figure=stem, files=files), indent=2) + '\n', encoding='utf-8')
            checked = json.loads(manifest.read_text(encoding='utf-8'))
            assert checked['files'] == {path.name: sha256(path.read_bytes()).hexdigest() for path in members}
        for path in sorted(stage.iterdir()):
            (out / path.name).hardlink_to(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=FIGURES, default=tuple(FIGURES))
    args = parser.parse_args()
    render(args.root, args.out, tuple(dict.fromkeys(args.only)))


if __name__ == '__main__':
    main()
