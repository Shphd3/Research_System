"""Render the sealed Q75 endpoint swaps and Q74 known-dispatch curves."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import meeting_figures as mf
from meeting_evidence import SealedInputs, close
import qk_report as report


STEMS = {'keep': '66_keep', 'oracle': '67_oracle'}
KEEP_RUN = 'q75keep'
KEEP_WORLDS = range(174801, 174961)
KEEP_MODES = {'oldknear': 'knear', 'oldzsingle': 'zsingle', 'oldknearfree': 'knearfree'}
ASSIGNMENT_ARMS = {'oldknear': 'Four answers', 'oldzsingle': 'One read'}
SWAP_ARM = 'oldknearfree'
SWAP_DENOMINATOR = 184155
ORACLE_RUNS = {'q74a': 'identity', 'q74n': 'neutral'}
ORACLE_WORLDS = range(82400, 82403)
ORACLE_LABEL = 'o1r0'
ARM_FIELDS = ('table', 'read', 'lr', 'router_lr', 'init', 'guard', 'prior', 'site')
IDENTITY_FIELDS = ['stream_sha256', 'warm_sha256']
RULES = range(4)
SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
ENDPOINTS = (report.JOINT, report.END)
SWAPS = dict(zip(((k, v) for k in ENDPOINTS for v in ENDPOINTS),
                 ('Neither', 'V only', 'K only', 'K and V'), strict=True))
CHECKS = {'signs': 'All four gain-sign pairs', 'seen': 'All 96 seen cue pairs',
          'seen_and_held': 'All 144 cue pairs'}


def on_grid(frame, keys, axes):
    grid = pd.MultiIndex.from_product(axes, names=keys)
    indexed = frame.set_index(keys, verify_integrity=True)
    assert indexed.index.sort_values().equals(grid.sort_values()), ('Incomplete or unexpected grid', keys)
    return indexed.loc[grid].reset_index()


def check_counts(values, upper):
    assert (values.ge(0) & values.le(upper) & values.mod(1).eq(0)).all(), values.name


def audit_keep(assignment, cross, manifest):
    settings = manifest['settings']
    assert sorted(settings['worlds']) == list(KEEP_WORLDS)
    assert settings['modes'] == KEEP_MODES
    assert settings['endpoints'] == dict(zip(('joint', 'final'), ENDPOINTS, strict=True))
    support = (KEEP_WORLDS, KEEP_MODES)
    assignment = on_grid(assignment, ['world', 'label', 'step', 'e'], (*support, ENDPOINTS, RULES))
    cross = on_grid(cross, ['world', 'label', 'gate_step', 'k_step', 'v_step', 'e'],
                    (*support, ENDPOINTS, ENDPOINTS, ENDPOINTS, RULES))
    for rows in (assignment, cross):
        assert rows['mode'].eq(rows['label'].map(KEEP_MODES)).all()
        assert rows['archive'].eq(settings['archive']).all()
    for split, n in (('seen', 24), ('held', 12)):
        assert assignment[f'{split}_n'].eq(n).all()
        check_counts(assignment[f'{split}_correct'], n)
    assert assignment['route'].isin(RULES).all()
    assert assignment.loc[assignment['e'].eq(0), 'route'].eq(0).all()
    assert assignment.groupby(['world', 'label', 'step'])['route'].nunique().eq(4).all()
    signs = []
    for i, field in enumerate(('place', 'item')):
        expected = assignment['e'].map(dict(enumerate(sign[i] for sign in SIGNS)))
        gains = assignment[f'{field}_gain_mean']
        assert np.isfinite(gains).all() and assignment[f'expected_{field}_sign'].eq(expected).all()
        correct = gains.mul(expected).gt(0)
        assert assignment[f'{field}_sign_correct'].eq(correct).all()
        signs.append(correct)
    assert assignment['signs_correct'].eq(signs[0] & signs[1]).all()

    assert cross['n'].eq(report.EVAL_ROWS).all()
    joint, final = ENDPOINTS
    cell = ['world', 'label', 'e']
    fixed_gate = cross['gate_step'].eq(joint)
    native = cross.loc[fixed_gate & cross['k_step'].eq(joint) & cross['v_step'].eq(joint)].set_index(cell)
    baseline = native['native_joint_correct'].reindex(pd.MultiIndex.from_frame(cross[cell]))
    np.testing.assert_array_equal(cross['native_joint_correct'], baseline)
    check_counts(cross['native_joint_correct'], cross['n'])
    check_counts(cross['correct_to_wrong'], cross['native_joint_correct'])
    check_counts(cross['wrong_to_correct'], cross['n'] - cross['native_joint_correct'])
    assert native[['correct_to_wrong', 'wrong_to_correct']].eq(0).all().all()
    assert cross.loc[fixed_gate, 'changed_route_n'].eq(0).all()
    assert cross.loc[fixed_gate, 'lost_same_route_n'].eq(cross.loc[fixed_gate, 'correct_to_wrong']).all()
    correct = cross['native_joint_correct'] - cross['correct_to_wrong'] + cross['wrong_to_correct']
    close(cross['accuracy'], correct / cross['n'], name='Endpoint transitions')
    conditions = ['world', 'label', 'gate_step', 'k_step', 'v_step']
    assert cross['all_3_pass'].isin((True, False)).all()
    assert cross.groupby(conditions)['all_3_pass'].nunique().eq(1).all()

    selected = assignment.loc[assignment['step'].eq(joint) & assignment['label'].isin(ASSIGNMENT_ARMS)]
    by_world = selected.assign(signs=selected['signs_correct'], seen=selected['seen_correct'].eq(selected['seen_n']),
                               held=selected['held_correct'].eq(selected['held_n']))
    by_world = by_world.groupby(['label', 'world'])[['signs', 'seen', 'held']].all().reset_index()
    by_world['seen_and_held'] = by_world['seen'] & by_world['held']
    counts = by_world.groupby('label')[list(CHECKS)].sum().reindex(list(ASSIGNMENT_ARMS)).reset_index()
    counts['n_worlds'] = len(KEEP_WORLDS)

    rare = cross.loc[fixed_gate & cross['label'].eq(SWAP_ARM) & cross['e'].ne(0)]
    swaps_by_world = rare.groupby(['k_step', 'v_step', 'world'], as_index=False).agg(
        correct_to_wrong=('correct_to_wrong', 'sum'), native_joint_correct=('native_joint_correct', 'sum'),
        all_3_pass=('all_3_pass', 'first'))
    swaps = swaps_by_world.groupby(['k_step', 'v_step'], as_index=False).agg(
        correct_to_wrong=('correct_to_wrong', 'sum'), native_joint_correct=('native_joint_correct', 'sum'),
        worlds_passing=('all_3_pass', 'sum'), n_worlds=('world', 'size'))
    assert swaps['native_joint_correct'].eq(SWAP_DENOMINATOR).all(), 'Unexpected joint-correct denominator'
    swaps['replacement'] = [SWAPS[k, v] for k, v in zip(swaps['k_step'], swaps['v_step'], strict=True)]
    swaps = swaps.assign(label=SWAP_ARM, gate_step=joint)
    return dict(assignment=assignment, cross=cross, assignment_worlds=by_world,
                swap_worlds=swaps_by_world.assign(label=SWAP_ARM, gate_step=joint),
                assignment_counts=counts, swap_counts=swaps)


def plot_keep(assignment_counts, swap_counts):
    n, = assignment_counts['n_worlds'].unique()
    denominator, = swap_counts['native_joint_correct'].unique()
    fig, (left, right) = mf.plt.subplots(1, 2, figsize=(14, 6.8))
    fig.subplots_adjust(left=.19, right=.86, top=.70, bottom=.21, wspace=.68)
    mf.heading(fig, 'Learned expert assignment and forgetting', f'Q75 · {n} paired worlds · One hard read at evaluation')
    y = np.arange(len(CHECKS))
    counts = assignment_counts.set_index('label')
    for (label, name), color, offset in zip(ASSIGNMENT_ARMS.items(), (mf.BLUE, mf.TEAL), (-.19, .19), strict=True):
        values = counts.loc[label, list(CHECKS)]
        bars = left.barh(y + offset, values, height=.32, color=color, label=name)
        left.bar_label(bars, padding=4, color=color, fontsize=11)
    left.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=11)
    left.set_title('A  Assignment before review', loc='left', weight='bold', pad=39)
    left.set(yticks=y, yticklabels=list(CHECKS.values()), ylim=(2.55, -.55),
             xlim=(0, n * 1.14), xlabel=f'Worlds out of {n}')
    left.set_xticks(np.linspace(0, n, 5))

    y = np.arange(len(swap_counts))
    losses = swap_counts['correct_to_wrong']
    bars = right.barh(y, losses, height=.52, color=[mf.SLATE, mf.SLATE, mf.ORANGE, mf.ORANGE])
    right.bar_label(bars, padding=5, fontsize=11)
    right.text(1.08, 1.015, 'Worlds passing\nall three', transform=right.transAxes,
               ha='center', va='bottom', color=mf.SLATE, fontsize=10)
    for level, row in enumerate(swap_counts.itertuples(index=False)):
        right.text(1.08, level, f'{row.worlds_passing}/{row.n_worlds}', transform=right.get_yaxis_transform(),
                   ha='center', va='center', color=mf.SLATE, fontsize=11)
    right.set_title('B  Replace blocks after review', loc='left', weight='bold', pad=39)
    right.set(yticks=y, yticklabels=swap_counts['replacement'], ylim=(3.55, -.55),
              xlim=(0, (int(losses.max()) + 1) * 1.22),
              xlabel=f'Correct → wrong out of {denominator:,} initially correct')
    right.xaxis.set_major_locator(mf.MaxNLocator(5, integer=True))
    for ax in (left, right):
        mf.style_axis(ax)
        ax.tick_params(axis='y', labelsize=11)
    mf.caption(fig, 'A  Fit on 96 seen cues and reuse the assignment for 48 held cues. Both arms start with near-zero private K gains.\n'
                    'B  Four answers without update protection. Keep the pre-review gate fixed and use post-review values for the named blocks.')
    return fig


def oracle_archive(inputs, tag, init):
    manifest = inputs.manifest(tag, 'v5_qk_factor_run')
    assert manifest['steps'] == report.END and manifest['tokens_per_arm'] == report.END * report.BATCH
    assert manifest['panel_order'] == list(report.PANELS)
    assert manifest['old_seen_steps'] == list(report.OLD_STEPS)
    assert manifest['other_panel_steps'] == list(report.BOUNDARIES)
    config_file = 'config.json'
    assert manifest['config_sha256'] == manifest['files'][config_file]
    cfg = json.loads(inputs.read(Path('analysis') / tag / config_file, 'member', manifest['config_sha256']))
    assert len(cfg['worlds']) == len(set(cfg['worlds'])) and set(ORACLE_WORLDS) <= set(cfg['worlds'])
    arm, = (row for row in cfg['arms'] if row['label'] == ORACLE_LABEL)
    assert (arm['table'], arm['read'], arm['lr'], arm['init'], arm['guard']) == (
        'public_attention', 'oracle', .09, init, False)
    runs = inputs.csv(tag, manifest, 'runs.csv')
    runs.set_index(['world', 'label'], verify_integrity=True)
    runs = runs.loc[runs['label'].eq(ORACLE_LABEL)].set_index('world').sort_index()
    np.testing.assert_array_equal(runs.index, list(ORACLE_WORLDS))
    for field in ARM_FIELDS:
        assert runs[field].eq(arm[field]).all(), field
    identity = runs[IDENTITY_FIELDS]
    assert identity.notna().all().all() and identity.ne('').all().all()

    curves = inputs.csv(tag, manifest, 'curves.csv')
    curves.set_index(['world', 'label', 'panel', 'step', 'e'], verify_integrity=True)
    rows = curves.loc[curves['label'].eq(ORACLE_LABEL) & curves['panel'].eq('old_seen')]
    rows = on_grid(rows, ['world', 'step', 'e'], (ORACLE_WORLDS, report.OLD_STEPS, RULES))
    assert rows['inference'].eq('oracle').all()
    assert rows['n'].eq(report.EVAL_ROWS).all() and rows['tokens'].eq(rows['step'] * report.BATCH).all()
    assert rows['accuracy'].between(0., 1.).all()
    correct = rows['accuracy'] * rows['n']
    close(correct, correct.round(), name='Oracle accuracy support')
    for field in IDENTITY_FIELDS:
        assert rows[field].eq(rows['world'].map(identity[field])).all(), field
    settings = manifest['settings']
    setup = dict(config={key: cfg[key] for key in ('warm_run', 'warm_label', 'prior_run')},
                 arm={key: arm[key] for key in ARM_FIELDS if key != 'init'}, inputs=manifest['inputs'],
                 execution={key: settings[key] for key in ('architecture', 'bf16_native', 'fp32_adapter', 'graph',
                                                            'deterministic', 'tf32')},
                 data_manifest_sha256=manifest['data_manifest_sha256'], data_asset=manifest['data_asset'])
    return rows.assign(run=tag, init=init), runs.reset_index().assign(run=tag), identity, setup


def load_oracle(inputs):
    identity, neutral = (oracle_archive(inputs, tag, init) for tag, init in ORACLE_RUNS.items())
    assert identity[3] == neutral[3], 'Oracle setup differs beyond initialization'
    pd.testing.assert_frame_equal(identity[2], neutral[2])
    common = [entry[0].loc[entry[0]['e'].eq(0), 'accuracy'] for entry in (identity, neutral)]
    np.testing.assert_array_equal(*common, err_msg='Common route must agree across initializations')
    curves = pd.concat([identity[0], neutral[0]], ignore_index=True)
    runs = pd.concat([identity[1], neutral[1]], ignore_index=True)
    points = curves.groupby(['init', 'step', 'e'], as_index=False).agg(
        mean_accuracy=('accuracy', 'mean'), n_worlds=('world', 'size'), n_examples=('n', 'sum'))
    points['updates'] = points['step'] - report.WARM
    return dict(curves=curves, runs=runs, points=points)


def plot_oracle(points):
    n_worlds, = points['n_worlds'].unique()
    n_examples, = points['n_examples'].unique()
    mix, end = report.JOINT - report.WARM, report.END - report.WARM
    styles = {'identity': (mf.BLUE, '-', 'o', 'Identity'), 'neutral': (mf.ORANGE, '--', '^', 'Neutral')}
    fig, axes = mf.plt.subplots(1, 3, figsize=(14, 6.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, top=.72, bottom=.23, wspace=.20)
    mf.heading(fig, 'Retrieval with known dispatch',
               f'Frozen retrieval backbone · Old-seen evaluation · {n_worlds} equally weighted worlds')
    common = points.loc[points['init'].eq('identity') & points['e'].eq(0)]
    labels = ('Change place', 'Change item', 'Change both')
    for e, (ax, label) in enumerate(zip(axes, labels, strict=True), 1):
        ax.axvspan(mix, end, color=mf.PALE, linewidth=0)
        ax.axvline(mix, color=mf.SLATE, lw=.8)
        ax.plot(common['updates'], 100 * common['mean_accuracy'], color=mf.SLATE, ls=':', lw=1.6,
                label='Common · both starts', clip_on=False)
        for i, (init, (color, ls, marker, name)) in enumerate(styles.items()):
            rows = points.loc[points['init'].eq(init) & points['e'].eq(e)]
            ax.plot(rows['updates'], 100 * rows['mean_accuracy'], color=color, ls=ls, lw=1.8,
                    marker=marker, ms=4, mfc='white', markevery=(i * 3, 7), label=name, clip_on=False)
        ax.set_title(label, loc='left', weight='bold', pad=11)
        ax.set(xlim=(0, end), ylim=(0, 100), xticks=(0, 128, 256, mix, end), yticks=(0, 25, 50, 75, 100))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=mf.GRID)
        ax.tick_params(labelsize=10)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], names[1:] + names[:1], loc='upper left',
               bbox_to_anchor=(.052, .837), ncol=3, frameon=False, fontsize=11)
    axes[0].set_ylabel('Mean accuracy (%)')
    fig.supxlabel('Updates since warm-up', y=.14)
    mf.caption(fig, f'{n_examples:,} examples per function at each checkpoint. Shading marks common-only review.')
    return fig


def build(inputs, only):
    if only == 'keep':
        manifest = inputs.manifest(KEEP_RUN, 'v5_qk_keep')
        tables = audit_keep(inputs.csv(KEEP_RUN, manifest, 'assignment.csv'),
                            inputs.csv(KEEP_RUN, manifest, 'cross.csv'), manifest)
        return plot_keep(tables['assignment_counts'], tables['swap_counts']), tables
    assert only == 'oracle'
    tables = load_oracle(inputs)
    return plot_oracle(tables['points']), tables


def render(root, out, only):
    stem = STEMS[only]
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the execution root'
    inputs = SealedInputs(root)
    source = inputs.read(Path(__file__).resolve(), 'plot_source')
    for path in (Path(mf.__file__), Path(report.__file__), Path(__file__).with_name('meeting_evidence.py')):
        inputs.read(path.resolve(), 'plot_source')
    fig, tables = build(inputs, only)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        mf.export(fig, stage, stem, **tables, hashes=pd.DataFrame(inputs.hashes))
        (stage / f'{stem}_source.py').write_bytes(source)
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
    parser.add_argument('--only', choices=STEMS, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
