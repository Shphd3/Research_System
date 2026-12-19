"""Render four meeting figures from sealed QK result tables."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import meeting_figures as mf
import meeting_match as mm
from meeting_figures import (BLUE, DARK, GRID, ORANGE, SLATE, TEAL, MaxNLocator,
                             Rectangle, caption, export, heading, np, pd, plt, whisker)


DEV = tuple(range(173401, 173441))
CONFIRM = tuple(range(173501, 173541))
FRESH = tuple(range(173601, 173641))
COUNTS = (0, 2, 8, 32, 64)
MODES = ('aligned', 'permuted')
STEPS, ACCURACY = mm.PLOT_METRICS
PLOT_METRICS = (STEPS, ACCURACY)
FLAGS = ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok')
SUMS = ('strict', 'hit', 'tail_review_before_correct', 'tail_review_correct_to_wrong')
RISKS = tuple(f'{panel}_{stage}_risk' for panel in ('e0', 'tail') for stage in ('joint', 'post'))
BUDGET = ('params', 'stored_params', 'forward_mac')
DOSE_METRICS = (*PLOT_METRICS, *RISKS, 'old_held_joint_risk', 'old_held_post_risk',
                'tail_held_joint_risk', 'tail_held_post_risk', 'tail_held_post_accuracy',
                'class_agreement_rate', 'exact_pair_rate', 'public_edge_rate')
FAILURE_RUNS = {'q24aboth': 'Lightweight Q gains', 'q24dwbase': 'Q gains with a free matrix'}
CONFIRM_RAW = {'shared': 'Shared', 'tiedEqual': 'Tied with equal rates', 'safe': 'Protected QK gains'}
CONFIRM_DERIVED = {
    'q24aboth': ('native', {'qonly': ('light_q', 'Lightweight Q'), 'kinit': ('light_k', 'Lightweight K')}),
    'q24dwbase': ('wbase', {'qonly': ('free_q', 'Aligned Q + free'), 'kinit': ('free_k', 'Aligned K + free')}),
    'q24dwperm': ('wperm', {'qonly': ('scrambled_q', 'Scrambled Q + free'), 'kinit': ('scrambled_k', 'Scrambled K + free')}),
    'q24dwblank': ('wblank', {'qonly': ('free_only', 'Free matrix only')}),
}
START = {
    'q20a': {'shared': ('Shared', 'shared'), 'ideal03': ('Oracle gains', 'zero-centered'),
             'afree': ('Learned gains', 'zero-centered')},
    'q21start': {'copyideal03': ('Oracle identity gains', 'identity'),
                 'copyafree': ('Learned identity gains', 'identity')},
}


class SealedCSVs:
    def __init__(self, root):
        self.root = root
        self.manifests = {}
        self.hashes = []

    def manifest(self, bundle):
        if bundle not in self.manifests:
            path = self.root / bundle / 'manifest.json'
            raw = path.read_bytes()
            self.manifests[bundle] = path, raw, json.loads(raw)
        return self.manifests[bundle][2]

    def read(self, bundle, member='runs.csv'):
        manifest = self.manifest(bundle)
        relative = Path(bundle) / member
        raw = (self.root / relative).read_bytes()
        digest = sha256(raw).hexdigest()
        assert digest == manifest['files'][member], relative
        path, manifest_bytes, _ = self.manifests[bundle]
        self.hashes.append(dict(kind='input_csv', file=relative.as_posix(), sha256=digest,
                                manifest=path.relative_to(self.root).as_posix(),
                                manifest_sha256=sha256(manifest_bytes).hexdigest()))
        frame = pd.read_csv(BytesIO(raw), float_precision='round_trip')
        return frame.assign(input_csv=relative.as_posix(), input_csv_sha256=digest)

    def provenance(self):
        for path, raw, _ in self.manifests.values():
            assert path.read_bytes() == raw, path
        code = (Path(__file__).resolve(), Path(mf.__file__).resolve(), Path(mm.__file__).resolve())
        return pd.DataFrame([*self.hashes, *(dict(kind='plot_source', file=str(path),
                             sha256=sha256(path.read_bytes()).hexdigest()) for path in code)])


def grid(frame, **dimensions):
    names = list(dimensions)
    if len(names) == 1:
        name, = names
        wanted = pd.Index(dimensions[name], name=name)
    else:
        wanted = pd.MultiIndex.from_product(dimensions.values(), names=names)
    actual = frame.set_index(names).sort_index()
    assert actual.index.is_unique and actual.index.equals(wanted.sort_values()), ('Invalid grid', names)
    return actual.reset_index()


def paired_grid(frame, **dimensions):
    frame = grid(frame, **dimensions)
    fields = ['warm_sha', 'stream']
    assert frame[fields].notna().all().all() and frame[fields].ne('').all().all()
    assert frame.groupby('world')[fields].nunique().eq(1).all().all(), 'Unpaired warm state or stream'
    return frame


def primary(frame):
    assert frame['primary'].isin((True, False)).all()
    assert frame['primary'].eq(frame['inference'].eq('hard')).all()
    return frame.loc[frame['primary'].eq(True)].rename(columns={'warm_sha256': 'warm_sha', 'stream_sha256': 'stream'})


def validate_metrics(frame, means, sums):
    assert np.isfinite(frame[list(means) + list(sums)].to_numpy(dtype=float)).all()
    assert frame[['hit', 'strict']].isin((True, False)).all().all()
    assert frame[STEPS].between(0, mm.CAP).all() and frame[STEPS].mod(1).eq(0).all()
    assert frame.loc[frame['hit'].eq(False), STEPS].eq(mm.CAP).all()
    if ACCURACY in means:
        assert frame[ACCURACY].between(0, 1).all()


def intervals(seed, worlds):
    draws = np.random.default_rng(seed).integers(len(worlds), size=(mm.DRAWS, len(worlds)))

    def estimate(values):
        return dict(mm.estimate(values, draws), bootstrap_seed=seed)

    return estimate


def summarize(rows, keys, means, sums, estimate):
    summary, levels = [], []
    for values, group in rows.groupby(list(keys), sort=False):
        values = (values,) if len(keys) == 1 and not isinstance(values, tuple) else values
        info = dict(zip(keys, values, strict=True))
        group = group.sort_values('world')
        summary.append(dict(**info, n_worlds=len(group),
                            **{f'{key}_mean': group[key].mean() for key in means},
                            **{f'{key}_sum': int(group[key].sum()) for key in sums}))
        levels.extend(dict(**info, metric=key, **estimate(group[key])) for key in means)
    return pd.DataFrame(summary), pd.DataFrame(levels)


def contrasts(deltas, estimate):
    raw = pd.concat(deltas, ignore_index=True)
    summary = [dict(contrast=name, metric=metric, **estimate(group.sort_values('world')['delta']))
               for (name, metric), group in raw.groupby(['contrast', 'metric'], sort=False)]
    return raw, pd.DataFrame(summary)


def method_deltas(rows, pairs, metrics):
    blocks = {method: block for method, block in rows.groupby('method')}
    numeric = [*metrics]
    return [mm.paired_values(blocks[method], blocks[base], numeric)
            .melt(id_vars='world', var_name='metric', value_name='delta')
            .assign(contrast=f'{method}_minus_{base}') for method, base in pairs]


def dose_deltas(rows):
    result = []
    for metric, sign in ((STEPS, -1), (ACCURACY, 1)):
        cells = rows.pivot(index='world', columns=['mode', 'count'], values=metric).sort_index()
        aligned, permuted = (sign * (cells[mode, 64] - cells[mode, 0]) for mode in MODES)
        for name, values in (('aligned_improvement', aligned), ('permuted_improvement', permuted),
                             ('aligned_minus_permuted_improvement', aligned - permuted)):
            result.append(pd.DataFrame(dict(world=cells.index, contrast=name, metric=metric, delta=values.to_numpy())))
    return result


def dose(inputs):
    raw, levels, summary, deltas, differences = [], [], [], [], []
    for cohort, worlds, seed, tags in (('Q25', DEV, 121825, ('q25d1', 'q25d2')),
                                       ('Q27', FRESH, 121827, ('q27fresh',))):
        parts = [primary(inputs.read('analysis/' + tag)).assign(input_run=tag) for tag in tags]
        assert [part['world'].nunique() for part in parts] == ([1, 39] if cohort == 'Q25' else [40])
        rows = pd.concat(parts, ignore_index=True)
        assert rows['start_public_verified'].eq(True).all() and rows['arm'].eq('qonly').all()
        rows = paired_grid(rows, world=worlds, count=COUNTS, mode=MODES)
        validate_metrics(rows, DOSE_METRICS, SUMS)
        estimate = intervals(seed, worlds)
        sums, points = summarize(rows, ('mode', 'count'), DOSE_METRICS, SUMS, estimate)
        paired, paired_ci = contrasts(dose_deltas(rows), estimate)
        for target, table in zip((raw, summary, levels, deltas, differences),
                                 (rows, sums, points, paired, paired_ci), strict=True):
            target.append(table.assign(cohort=cohort))

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1))
    fig.subplots_adjust(left=.095, right=.965, bottom=.235, top=.74, wspace=.28)
    heading(fig, 'How many intact public pairs help rare rules?', 'Q27 confirmation on 40 independent worlds')
    styles = (('Aligned cue tables', BLUE, 'o'), ('Permuted cue tables', ORANGE, 's'))
    mm.legend(fig, styles)
    points = levels[1].set_index(['metric', 'mode', 'count'])
    for ax, metric, scale, title, ylabel in zip(
            axes, PLOT_METRICS, (1, 100), ('Learning speed', 'Held rare rules'),
            ('Mean capped mix steps', 'Mean accuracy (%)'), strict=True):
        ax.set_title(title, loc='left', weight='bold', pad=12)
        ax.set(xticks=range(len(COUNTS)), xticklabels=COUNTS, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        for mode, (_, color, marker), offset in zip(MODES, styles, (-.045, .045), strict=True):
            level = points.loc[(metric, mode), :].loc[list(COUNTS)]
            x = np.arange(len(COUNTS)) + offset
            ax.vlines(x, scale * level['lower'], scale * level['upper'], color=color, lw=2)
            ax.plot(x, scale * level['point'], marker=marker, color=color, lw=2, ms=7)
    fig.supxlabel('Intact pairs per public batch of 64', y=.15)
    caption(fig, 'Fewer steps and higher accuracy are better. Misses count as 384 mix steps.\n'
                 'Bars show 95% world bootstrap intervals. Q25 exploratory results are in the source tables.')
    return fig, {key: pd.concat(tables, ignore_index=True) for key, tables in
                 zip(('worlds', 'summary', 'estimates', 'paired_worlds', 'paired'),
                     (raw, summary, levels, deltas, differences), strict=True)}


def failure_matrix(frame):
    use = (frame['world'].eq(173510) & frame['step'].eq(mm.JOINT) & frame['panel'].eq('tail_held')
           & frame['arm'].eq('qonly') & frame['run'].isin(FAILURE_RUNS) & frame['e'].isin((1, 2, 3)))
    rows = grid(frame.loc[use], run=tuple(FAILURE_RUNS), e=(1, 2, 3), branch=(0, 1, 2, 3))
    assert rows['n'].eq(384).all()
    assert rows['accuracy'].between(0, 1).all()
    counts = rows['gate_count']
    assert counts.between(0, 384).all() and counts.mod(1).eq(0).all()
    grouped = rows.groupby(['run', 'e'])['gate_count']
    assert grouped.sum().eq(384).all()
    np.testing.assert_allclose(rows['gate_fraction'], counts / rows['n'], atol=1e-12, rtol=0)
    return rows.assign(most_selected=counts.eq(grouped.transform('max')))


def failure(inputs):
    rows = failure_matrix(inputs.read('analysis/q24router', 'branches.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1), sharey=True)
    fig.subplots_adjust(left=.147, right=.945, bottom=.27, top=.77, wspace=.14)
    heading(fig, 'Which branches learned the rare rules?', 'World 173510 after mixed training on held tail pairs')
    for ax, (run, title) in zip(axes, FAILURE_RUNS.items(), strict=True):
        group = rows.loc[rows['run'].eq(run)]
        accuracy = group.pivot(index='e', columns='branch', values='accuracy').to_numpy() * 100
        image = ax.imshow(accuracy, cmap='Blues', vmin=0, vmax=100, interpolation='nearest', aspect='auto')
        ax.set_title(title, loc='left', weight='bold', pad=13)
        ax.set(xticks=range(4), xticklabels=('Public', 'Branch 1', 'Branch 2', 'Branch 3'),
               yticks=range(3), yticklabels=('Replace place', 'Replace item', 'Replace both'))
        ax.tick_params(length=0, pad=8)
        for row in group.itertuples(index=False):
            y, x = row.e - 1, row.branch
            text = f'{row.accuracy:.1%}'
            if row.most_selected:
                text += f'\nGate {row.gate_fraction:.1%}'
                ax.add_patch(Rectangle((x - .46, y - .45), .92, .90, fill=False, ec='white', lw=5))
                ax.add_patch(Rectangle((x - .46, y - .45), .92, .90, fill=False, ec=ORANGE, lw=2.7))
            color = 'white' if row.accuracy >= .68 else DARK
            ax.text(x, y, text, ha='center', va='center', color=color, weight='bold', fontsize=12)
    bar_ax = fig.add_axes([.31, .16, .40, .024])
    fig.colorbar(image, cax=bar_ax, orientation='horizontal', ticks=(0, 25, 50, 75, 100), label='Accuracy (%)')
    caption(fig, 'Frames mark the most selected branch for each rule. Gate percentages show its share of 384 examples.')
    return fig, {'branches': rows}


def report_rows(frame, labels, source):
    rows = frame.loc[frame['label'].isin(labels)].copy()
    assert rows['source'].eq(source).all()
    assert rows[list(FLAGS)].isin((True, False)).all().all()
    assert np.isfinite(rows[['tail_joint_worst_risk', 'tail_joint_worst_accuracy']].to_numpy(dtype=float)).all()
    strict = (rows[list(FLAGS)].eq(True).all(axis=1) & rows['tail_joint_worst_risk'].le(.10)
              & rows['tail_joint_worst_accuracy'].ge(.95))
    return rows.assign(method=rows['label'], strict=strict)


def point_figure(title, subtitle, names, points, axes_spec, colors, note):
    fig, axes = mm.figure(title, subtitle, list(names.values()), tuple(item[1] for item in axes_spec))
    fig.subplots_adjust(left=.245, top=.79)
    index = points.set_index(['method', 'metric'], verify_integrity=True)
    for ax, (metric, _, scale) in zip(axes, axes_spec, strict=True):
        for y, method in enumerate(names):
            row = index.loc[method, metric]
            color = colors[method]
            whisker(ax, y, *(scale * row[key] for key in ('point', 'lower', 'upper')),
                    color, 'o' if color == SLATE else 'D')
    caption(fig, note)
    return fig


def confirm(inputs):
    raw = report_rows(inputs.read('v5_reports/p24a'), CONFIRM_RAW, 'q24a').assign(arm=lambda r: r['label'])
    tables, names = [raw], dict(CONFIRM_RAW)
    colors = dict.fromkeys(names, SLATE)
    for tag, (init, methods) in CONFIRM_DERIVED.items():
        rows = primary(inputs.read('analysis/' + tag))
        assert rows['source'].eq('q24a').all() and rows['init'].eq(init).all()
        rows = grid(rows, world=CONFIRM, arm=tuple(methods))
        tables.append(rows.assign(method=rows['arm'].map({arm: method for arm, (method, _) in methods.items()})))
        for method, name in methods.values():
            names[method] = name
            colors[method] = BLUE if tag == 'q24aboth' else ORANGE
    rows = paired_grid(pd.concat(tables, ignore_index=True), world=CONFIRM, method=tuple(names))
    fields = (*PLOT_METRICS, *RISKS, *BUDGET)
    validate_metrics(rows, fields, SUMS)
    estimate = intervals(121824, CONFIRM)
    summary, points = summarize(rows, ('method',), fields, SUMS, estimate)
    pairs = [(method, base) for method in names for base in ('shared', 'safe') if method != base]
    pairs.extend((('free_q', 'scrambled_q'), ('free_k', 'scrambled_k'), ('free_q', 'free_only'),
                  ('free_k', 'free_only'), ('light_k', 'light_q')))
    deltas, paired_ci = contrasts(method_deltas(rows, pairs, (*fields, *SUMS)), estimate)
    strict = summary.set_index('method')['strict_sum']
    labels = {key: f'{name}   {strict[key]}/{len(CONFIRM)}' for key, name in names.items()}
    fig = point_figure('Independent confirmation across 40 worlds', 'Strict passes are shown beside each method',
                       labels, points, ((STEPS, 'Mean capped mix steps  ↓', 1),
                                        (ACCURACY, 'Held rare-rule accuracy (%)  ↑', 100)), colors,
                       'Blue marks lightweight gains. Orange marks free-matrix controls. Misses count as 384 mix steps.\n'
                       'Accuracy is measured after mixed training. Whiskers show 95% world bootstrap intervals.')
    return fig, dict(worlds=rows, summary=summary, estimates=points, paired_worlds=deltas, paired=paired_ci)


def start(inputs):
    parts, warm_points, names = [], [], {}
    for (source, methods), tag in zip(START.items(), ('p20a', 'p21start'), strict=True):
        report_bundle, run_bundle = 'v5_reports/' + tag, 'v5/' + source
        rows = report_rows(inputs.read(report_bundle), methods, source)
        rows = grid(rows, world=DEV, label=tuple(methods))
        origin = inputs.manifest(report_bundle)['sources'][source]
        manifest = inputs.manifest(run_bundle)
        path, raw, _ = inputs.manifests[run_bundle]
        assert origin['sha256'] == sha256(raw).hexdigest() and origin['asset'] == manifest['id'], path
        records = {(r['world'], r['label']): r for r in manifest['records']}
        assert len(records) == len(manifest['records'])
        for row in rows.itertuples(index=False):
            record = records[row.world, row.label]
            name = f'w{row.world}_{row.label}'
            assert record['dir'] == name and record['warm_sha256'] == row.warm_sha and record['stream_sha256'] == row.stream
            metrics = inputs.read(run_bundle, f'train/{name}/metrics.csv')
            selected = metrics.loc[metrics['step'].eq(mm.WARM) & metrics['panel'].eq('old_seen')
                                   & metrics['e'].isin((1, 2, 3))].assign(world=row.world, method=row.label)
            selected = grid(selected, e=(1, 2, 3))
            assert selected['n'].eq(384).all() and np.isfinite(selected['risk']).all()
            warm_points.append(selected)
        names.update({label: name for label, (name, _) in methods.items()})
        parts.append(rows.assign(init=rows['label'].map({label: init for label, (_, init) in methods.items()})))
    warm = pd.concat(warm_points, ignore_index=True)
    risk = warm.groupby(['world', 'method'], as_index=False)['risk'].mean().rename(columns={'risk': 'warm_tail_risk'})
    rows = paired_grid(pd.concat(parts, ignore_index=True), world=DEV, method=tuple(names))
    rows = rows.merge(risk, on=['world', 'method'], validate='one_to_one', how='left')
    fields = ('warm_tail_risk', STEPS, ACCURACY, *RISKS, *BUDGET)
    validate_metrics(rows, fields, SUMS)
    estimate = intervals(121821, DEV)
    summary, points = summarize(rows, ('method',), fields, SUMS, estimate)
    pairs = [(method, 'shared') for method in names if method != 'shared']
    pairs.extend((('copyideal03', 'ideal03'), ('copyafree', 'afree'),
                  ('ideal03', 'afree'), ('copyideal03', 'copyafree')))
    deltas, paired_ci = contrasts(method_deltas(rows, pairs, fields), estimate)
    colors = dict(shared=SLATE, ideal03=ORANGE, afree=BLUE, copyideal03=ORANGE, copyafree=BLUE)
    fig = point_figure('Starting loss and the cost of learning to route',
                       'Q21 identity gains match the public reader at the fork', names, points,
                       (('warm_tail_risk', 'Warm rare-rule excess NLL (nats)', 1),
                        (STEPS, 'Mean capped mix steps', 1)), colors,
                       'Oracle routes use true rule IDs. Compare the identity rows to hold starting predictions fixed.\n'
                       'Misses count as 384 mix steps. Whiskers show 95% intervals over matched worlds.')
    return fig, dict(worlds=rows, warm_points=warm, summary=summary, estimates=points,
                     paired_worlds=deltas, paired=paired_ci)


FIGURES = {'10_dose': dose, '11_failure': failure, '12_confirm': confirm, '13_start': start}


def render(root, out, only):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    for path in out.glob('*'):
        if any(path.name.startswith((stem + '.', stem + '_')) for stem in only):
            raise FileExistsError(path)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for stem in only:
            inputs = SealedCSVs(root)
            fig, tables = FIGURES[stem](inputs)
            export(fig, stage, stem, hashes=inputs.provenance(), **tables)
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
