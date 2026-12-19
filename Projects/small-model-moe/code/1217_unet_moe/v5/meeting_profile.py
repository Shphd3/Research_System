"""Render Figure 24 from the four sealed Q41 profile runs."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


STEM = '24_scope'
WORLDS = tuple(range(173701, 173741))
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
EARLY = (8, 16, 32)
N = 384
WORDS = 12
DRAWS, SEED = 20_000, 121838
CHANGED = ('taught', 'novel', 'overlap', 'novel_local')
PANELS = (*CHANGED, 'stable', 'old_tail')
SOURCES = {
    'q41a': (('identity__blend', .03), ('spectral__blend', .03)),
    'q41b': (('hidden__blend', .3), ('function__blend', .3), ('popular__blend', .3), ('joint__blend', .3)),
    'q41c': (('shuffled__blend', 1.), ('function__both', 1.)),
    'q41d': (('single', 1.),),
}
REFERENCE = ('freeze', 0.)
COMPARATORS = ('hidden__blend', 'shuffled__blend', 'single', 'function__both')
AUDIT_FIELDS = ('training_sha256', 'past_inputs_sha256', 'evaluation', 'joint_file_sha256')
CURVE_KEY = ['world', 'arm', 'rate', 'update', 'panel', 'rule']
PAIR_KEY = ['world', 'panel', 'rule', 'pair']
METRICS = ('accuracy', 'nll')
FILES = ('curves.csv', 'mappings.csv', 'world_audit.json')
TABLES = ('worlds', 'summary', 'paired', 'hashes')
FORMATS = ('svg', 'png', 'pdf')
TARGETS = (*(f'{STEM}.{ext}' for ext in FORMATS), *(f'{STEM}_{key}.csv' for key in TABLES))


def panel_keys(audit):
    rules = set(audit['rules'])
    assert len(rules) == len(audit['rules']) == 2 and rules <= {1, 2, 3}
    return {(panel, rule) for panel in CHANGED for rule in rules} | {
        ('stable', 0), *(('old_tail', rule) for rule in (1, 2, 3)),
    }


def target_rule(panel, rule):
    return 0 if panel == 'novel_local' else rule


def read_bundle(root, tag):
    relative = Path('analysis') / tag
    manifest_path = relative / 'manifest.json'
    raw = (root / manifest_path).read_bytes()
    manifest = json.loads(raw)
    assert manifest['kind'] == 'v5_qk_profile', tag
    hashes = [dict(kind='manifest', file=manifest_path.as_posix(), sha256=sha256(raw).hexdigest())]
    members = {}
    for name in FILES:
        path = relative / name
        content = (root / path).read_bytes()
        digest = sha256(content).hexdigest()
        assert digest == manifest['files'][name], path
        members[name] = content
        hashes.append(dict(kind='sealed_member', file=path.as_posix(), sha256=digest))
    curves = pd.read_csv(BytesIO(members['curves.csv']), float_precision='round_trip')
    mappings = pd.read_csv(BytesIO(members['mappings.csv']))
    return curves, mappings, json.loads(members['world_audit.json']), hashes


def verify_mappings(mappings, audits):
    """Check each panel against its sealed pair order and the taught cue geometry."""
    indexed = mappings.set_index(PAIR_KEY, verify_integrity=True).sort_index()
    expected = {(world, panel, rule) for world, audit in audits.items() for panel, rule in panel_keys(audit)}
    assert set(indexed.index.droplevel('pair')) == expected
    for world, audit in audits.items():
        taught = dict(zip(audit['rules'], audit['taught_pairs'], strict=True))
        panels = panel_keys(audit)
        evaluation = audit['evaluation']
        assert set(evaluation) == {f'{panel}/{rule}' for panel, rule in panels}
        for panel, rule in panels:
            rows = indexed.loc[(world, panel, rule), :]
            order = evaluation[f'{panel}/{rule}']['pair_order']
            counts = Counter(order)
            assert len(order) == N and set(rows.index) == counts.keys()
            assert rows['target_rule'].eq(target_rule(panel, rule)).all()
            for pair, row in rows.iterrows():
                a, b = divmod(pair, WORDS)
                assert 0 <= a < WORDS and (row['cue_a'], row['cue_b']) == (a + 71, b + 83)
                assert row['evaluation_count'] == counts[pair]
                assert row['new_training_count'] == audit['review_pair_counts'][pair]
                assert row['past_count'] == audit['historical_pair_counts'][pair]
                if panel != 'taught':
                    assert row['new_training_count'] == 0
            if panel == 'taught':
                assert set(rows.index) == {taught[rule]}
            if panel == 'novel':
                a, b = divmod(taught[rule], WORDS)
                left, right = np.divmod(rows.index.to_numpy(), WORDS)
                assert len(rows) == 4 and set(counts.values()) == {N // 4}
                assert len(set(left)) == len(set(right)) == 2 and a not in left and b not in right
                local = evaluation[f'novel_local/{rule}']
                assert local['pair_order'] == order
                assert local['sha256'] != evaluation[f'novel/{rule}']['sha256']
                local_rows = indexed.loc[(world, 'novel_local', rule), :]
                pd.testing.assert_frame_equal(rows.drop(columns='target_rule'),
                                              local_rows.drop(columns='target_rule'), check_exact=True)
    return indexed


def select_curves(curves, conditions, audits):
    assert set(curves['world']) == audits.keys()
    wanted = pd.MultiIndex.from_tuples([REFERENCE, *conditions], names=['arm', 'rate'])
    selected = curves.loc[pd.MultiIndex.from_frame(curves[['arm', 'rate']]).isin(wanted)]
    indexed = selected.set_index(CURVE_KEY, verify_integrity=True).sort_index()
    expected = {(world, arm, rate, update, panel, rule)
                for world, audit in audits.items() for arm, rate in wanted for update in MARKS
                for panel, rule in panel_keys(audit)}
    assert set(indexed.index) == expected
    assert indexed['inference'].eq('hard').all() and indexed['n'].eq(N).all()
    panels = indexed.index.get_level_values('panel')
    rules = indexed.index.get_level_values('rule')
    np.testing.assert_array_equal(indexed['target_rule'], np.where(panels == 'novel_local', 0, rules))
    assert np.isfinite(indexed[[*METRICS, 'risk', 'old_accuracy']].to_numpy()).all()
    assert indexed['accuracy'].between(0, 1).all() and indexed['old_accuracy'].between(0, 1).all()
    return indexed


def load_sources(root, worlds=WORLDS):
    hashes, parts = [], []
    for index, (tag, conditions) in enumerate(SOURCES.items()):
        curves, mappings, records, provenance = read_bundle(root, tag)
        hashes.extend(provenance)
        audits = {row['world']: row for row in records}
        assert len(records) == len(audits) == len(worlds) and audits.keys() == set(worlds), tag
        assert all(row['table_disjoint'] is True and row['exact_initial_gate'] is True for row in records), tag
        checked_mappings = verify_mappings(mappings, audits)
        checked = select_curves(curves, conditions, audits)
        frozen = checked.xs(REFERENCE, level=['arm', 'rate'], drop_level=False)
        if index == 0:
            reference_audits = audits
            reference_mappings = checked_mappings
            reference_freeze = frozen
            parts.append(frozen)
        else:
            for world, audit in audits.items():
                old = reference_audits[world]
                for field in AUDIT_FIELDS:
                    assert audit[field] == old[field], (tag, world, field)
            pd.testing.assert_frame_equal(checked_mappings, reference_mappings, check_exact=True)
            pd.testing.assert_frame_equal(frozen, reference_freeze, check_exact=True)
        parts.append(checked.loc[checked.index.get_level_values('arm') != REFERENCE[0]])
    source = Path(__file__).resolve()
    hashes.append(dict(kind='plot_source', file=source.name, sha256=sha256(source.read_bytes()).hexdigest()))
    return pd.concat(parts, verify_integrity=True).sort_index(), pd.DataFrame(hashes)


def aggregate(curves):
    per_panel = curves.groupby(['world', 'arm', 'rate', 'update', 'panel'])[list(METRICS)].mean()
    cells = per_panel.unstack('panel').loc[:, pd.MultiIndex.from_product([METRICS, PANELS])]
    cells.columns = [f'{panel}_{metric}' for metric, panel in cells.columns]
    cells = cells.reset_index()
    retained = ('stable_accuracy', 'old_tail_accuracy')
    start = cells.loc[cells['arm'].eq('freeze') & cells['rate'].eq(0) & cells['update'].eq(0),
                      ['world', *retained]].rename(columns={name: f'frozen_{name}' for name in retained})
    assert set(start['world']) == set(cells['world'])
    cells = cells.merge(start, on='world', validate='many_to_one')
    cells['pass'] = cells['taught_accuracy'].ge(.95) & cells['novel_accuracy'].ge(.95)
    for name in retained:
        cells['pass'] &= cells[name].ge(cells[f'frozen_{name}'] - .01)
    metrics = [f'{panel}_{metric}' for metric in METRICS for panel in PANELS]
    groups = cells.groupby(['arm', 'rate', 'update'])
    summary = groups[metrics].mean().join(groups['pass'].agg(n_worlds='size', n_pass='sum')).reset_index()
    return cells, summary


def paired_intervals(cells, worlds=WORLDS):
    arms = ('function__blend', *COMPARATORS)
    columns = pd.MultiIndex.from_product([arms, (*EARLY, MARKS[-1])], names=['arm', 'update'])
    selected = cells.loc[cells['arm'].isin(arms) & cells['update'].isin((*EARLY, MARKS[-1]))]
    pivot = selected.pivot(index='world', columns=['arm', 'update'], values='novel_accuracy')
    assert set(pivot.index) == set(worlds) and set(pivot.columns) == set(columns)
    pivot = pivot.loc[list(worlds), columns]
    assert np.isfinite(pivot.to_numpy()).all()
    rates = selected[['arm', 'rate']].drop_duplicates().set_index('arm', verify_integrity=True)['rate']
    draws = np.random.default_rng(SEED).integers(len(worlds), size=(DRAWS, len(worlds)))
    rows = []
    for period, marks in (('mean_8_16_32', EARLY), ('update_128', (MARKS[-1],))):
        reference = pivot['function__blend'][list(marks)].mean(axis=1).to_numpy()
        for other in COMPARATORS:
            comparator = pivot[other][list(marks)].mean(axis=1).to_numpy()
            diffs = reference - comparator
            lower, upper = np.percentile(diffs[draws].mean(axis=1), [2.5, 97.5])
            rows.append(dict(panel='novel', metric='accuracy', period=period, arm=arms[0], rate=rates[arms[0]],
                             comparator=other, comparator_rate=rates[other], n_worlds=len(worlds),
                             arm_mean=reference.mean(), comparator_mean=comparator.mean(), point=diffs.mean(),
                             lower=lower, upper=upper, bootstrap_draws=DRAWS, bootstrap_seed=SEED))
    return pd.DataFrame(rows)


STYLES = {
    'hidden__blend': ('Separate hidden cue vectors', '#3657B5', 'o', '-'),
    'function__blend': ('Historical response profiles', '#00796F', 's', '--'),
    'joint__blend': ('Product of hidden cue vectors', '#B95319', '^', '-.'),
    'shuffled__blend': ('Shuffled response profiles', '#4C6076', 'D', ':'),
    'function__both': ('Response profiles + four-read credit', '#793F82', 'v', (0, (5, 2, 1, 2))),
    'identity__blend': ('Cue identity', '#4C6076', 'o', '-'),
}


def plot(summary):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    navy, slate, grid = '#14283F', '#4C6076', '#E1E8F0'
    fig = Figure(figsize=(16.8, 8.0), facecolor='white')
    left = fig.add_axes((.072, .235, .385, .448))
    right = fig.add_axes((.675, .235, .288, .448))
    fig.text(.055, .953, '24  When should a new rule transfer?', va='top', fontsize=24,
             color=navy, weight='bold')
    fig.text(.055, .890, '40 worlds · two cue pairs taught · each new rule is shown once per batch',
             va='top', fontsize=14, color=slate)
    fig.text(.055, .049, 'The training examples are identical. Only the required answer on unseen combinations changes.',
             fontsize=13, color=slate)
    for ax, title in ((left, 'A   Learning when the rule transfers'), (right, 'B   Same predictions, two possible rules')):
        ax.set_title(title, loc='left', fontsize=16, weight='bold', pad=14, color=navy)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=12, colors=navy)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(grid)
    left.grid(axis='y', color=grid)
    right.grid(axis='x', color=grid)

    by_mark = summary.set_index(['arm', 'update'], verify_integrity=True)
    x = np.arange(len(MARKS))
    lines = []
    for arm, (label, color, marker, linestyle) in STYLES.items():
        if arm == 'identity__blend':
            continue
        points = by_mark.loc[arm].loc[list(MARKS), 'novel_accuracy']
        line, = left.plot(x, points * 100, lw=2.1, ms=5, label=label, color=color,
                          marker=marker, linestyle=linestyle)
        lines.append(line)
    fig.legend(handles=lines, loc='upper left', bbox_to_anchor=(.049, .840), ncol=3,
               frameon=False, fontsize=12, columnspacing=2.2, handlelength=2.6)
    percent_ticks = (0, 25, 50, 75, 100)
    left.set(xticks=x, xticklabels=MARKS, xlim=(-.3, len(MARKS) - .7), ylim=(-3, 103), yticks=percent_ticks)
    left.set_xlabel('Training updates', fontsize=13, color=navy, labelpad=9)
    left.set_ylabel('Accuracy on unseen cue pairs (%)', fontsize=13, color=navy, labelpad=9)

    outcomes = (('novel_accuracy', 'Rule transfers', '#3657B5', 'o', -.13),
                ('novel_local_accuracy', 'Rule stays local', '#B95319', 's', .13))
    for y, arm in enumerate(STYLES):
        row = by_mark.loc[arm, MARKS[-1]]
        coords = [100 * row[metric] for metric, *_ in outcomes]
        right.plot(coords, [y + entry[-1] for entry in outcomes], color='#93A4B6', lw=1.5, zorder=2)
        for value, (_, _, color, marker, offset) in zip(coords, outcomes, strict=True):
            right.plot(value, y + offset, color=color, marker=marker, ls='none', ms=7,
                       markeredgecolor='white', markeredgewidth=.75, zorder=3)
    right.set(yticks=range(len(STYLES)), yticklabels=[style[0] for style in STYLES.values()],
              ylim=(len(STYLES) - .45, -.55), xlim=(-3, 103), xticks=percent_ticks)
    right.set_xlabel('Accuracy under each rule (%)', fontsize=13, color=navy, labelpad=9)
    right.legend(handles=[Line2D([], [], ls='none', marker=marker, color=color, label=label, ms=7)
                          for _, label, color, marker, _ in outcomes], loc='upper center',
                 bbox_to_anchor=(.5, -.225), ncol=2, frameon=False, fontsize=12)
    return fig


def render(root, out):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    for name in TARGETS:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    curves, hashes = load_sources(root)
    worlds, summary = aggregate(curves)
    paired = paired_intervals(worlds)
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp, rc_context({'font.family': 'DejaVu Sans', 'svg.fonttype': 'path',
                                                        'pdf.fonttype': 42}):
        stage = Path(tmp)
        fig = plot(summary)
        FigureCanvasAgg(fig)
        for extension in FORMATS:
            fig.savefig(stage / f'{STEM}.{extension}', dpi=300)
        for key, table in zip(TABLES, (worlds, summary, paired, hashes), strict=True):
            table.to_csv(stage / f'{STEM}_{key}.csv', index=False)
        for name in TARGETS:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out)


if __name__ == '__main__':
    main()
