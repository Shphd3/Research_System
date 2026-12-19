"""Render meeting figures for K-only readers and their matched learning curves."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import meeting_core as mc
import meeting_match as mm
from meeting_figures import (BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL,
                             Line2D, MaxNLocator, Rectangle, arrow, box, caption,
                             export, np, pd, plt, style_axis, whisker)


METHODS = {
    'blend': ('q28i8', 'kblend', 'channels', 'all', 'Blend', BLUE, 'o', '-'),
    'attention': ('q28i8', 'kattention', 'attention', 'all', 'Mix attention', SLATE, 's', '--'),
    'predictions': ('q28i8', 'kanswer', 'hard', 'all', 'Mix predictions, Top-1', DARK, 'D', '-.'),
    'guard': ('q29v0', 'kblend', 'channels', 'guard', 'Protected blend', TEAL, '^', '-'),
    'shift': ('q29v2', 'kblend', 'channels', 'offset', 'Shifted guard', ORANGE, 'v', '--'),
}
SEED = 121829
IDENTITIES = ['stream_sha256', 'warm_sha256', 'data_sha256', 'prior_sha256']
LOST = 'tail_review_correct_to_wrong'
BEFORE = 'tail_review_before_correct'
CURVE_METRICS = ['accuracy', 'risk']
LEVELS = ('restricted_k', 'common_final_accuracy', 'rare_joint_accuracy', 'rare_final_accuracy', 'rare_accuracy_change')
SUMS = ('hit', 'strict', BEFORE, LOST)


def title(fig, number, text, subtitle):
    fig.text(.055, .952, f'{number}   {text}', fontsize=20, weight='bold', va='top')
    fig.text(.055, .896, subtitle, fontsize=13, color=SLATE, va='top')


def architecture():
    fig = plt.figure(figsize=(16, 8.5))
    title(fig, '14', 'Where K-only readers share and specialize',
          'Q24 independent answers and Q28/Q29 blended key gains')
    ax = fig.add_axes([.055, .115, .89, .72], xlim=(0, 146), ylim=(0, 70))
    ax.set_axis_off()
    box(ax, 0, 62, 35, 7, 'Prefix cue tokens A, B', edge=BLUE, weight='bold')
    box(ax, 39, 62, 28, 7, 'Gate priors  $\\pi_0,\\ldots,\\pi_3$', edge=BLUE, weight='bold')
    arrow(ax, (35.3, 65.5), (38.7, 65.5), color=BLUE)
    box(ax, 71, 62, 33, 7, 'Query tokens → shared $fW$', edge=TEAL, size=12, weight='bold')
    box(ax, 107, 62, 39, 7, 'Four records  →  keys $k_j$, shared $V$', edge=TEAL, weight='bold')
    ax.plot([90, 90], [3, 58], color=GRID, lw=1.3)
    ax.text(0, 56, 'A   Independent answers', fontsize=18, weight='bold', va='center')
    ax.text(94, 56, 'B   Blended keys', fontsize=18, weight='bold', va='center')
    for x, text in ((6, 'Prior'), (22, 'Key gain'), (41, 'Record scores'), (61, 'Row attention'), (79, 'Answer')):
        ax.text(x, 50.5, text, ha='center', va='center', color=SLATE, fontsize=11)
    rows = (45, 38, 31, 24)
    for r, y in enumerate(rows):
        color = SLATE if r == 0 else BLUE
        gain = '$g_0=\\mathbf{1}$  fixed' if r == 0 else f'$g_{r}$  learned'
        for x, width, label in ((0, 12, f'$\\pi_{r}$'), (15, 14, gain),
                                (32, 18, f'$k_j\\odot g_{r}$ vs. $fW$'),
                                (53, 16, 'Softmax'), (72, 14, f'$p_{r}$, shared $V$')):
            box(ax, x, y - 2.5, width, 5, label, edge=color, size=11)
        for start, end in ((29, 32), (50, 53), (69, 72)):
            arrow(ax, (start + .25, y), (end - .25, y), color=color)
        for j in range(4):
            ax.add_patch(Rectangle((54.1 + j * .85, y - 1.85), .59, .52,
                                   facecolor='white', edgecolor=color, lw=.65))
    box(ax, 0, 10, 42, 9, 'Training credit\n$\\rho_r \\propto \\pi_r p_r(y)$', edge=ORANGE, size=13)
    box(ax, 45, 10, 41, 9, 'Deployment\nRead only the branch with largest $\\pi_r$', edge=BLUE, size=13)
    ax.text(0, 5.3, 'The observed answer $y$ enters training credit.', fontsize=12, color=SLATE, va='center')

    centers = (100, 113, 127, 140)
    for r, x in enumerate(centers):
        box(ax, x - 5, 44, 10, 5, f'$\\pi_{r}g_{r}$', edge=SLATE if r == 0 else BLUE, size=12)
        arrow(ax, (x, 43.8), (x, 40.2), color=BLUE)
    box(ax, 95, 34, 50, 6, r'Blend gains  $\bar{g}=\sum_r\pi_r g_r$', edge=BLUE, size=14)
    box(ax, 95, 24, 50, 7, r'One softmax over  $(fW) (k_j \odot \bar{g})^T$', edge=TEAL, size=13)
    box(ax, 95, 14, 50, 7, 'One read with shared $V$  →  one answer', edge=TEAL, size=13)
    for start, end in ((34, 31), (24, 21)):
        arrow(ax, (120, start - .15), (120, end + .15), color=TEAL)
    ax.text(120, 8, 'Training uses one cross-entropy loss.\nThere is no route posterior.',
            ha='center', va='center', color=SLATE, fontsize=12)
    caption(fig, 'With guard, $\\pi_0 \\geq 0.95$ blocks private-gain and gate/cue-table credit for that example. '
                 'Shared $V$ learns from every target.')
    formulas = pd.DataFrame([
        ('Shared query', 'fW', 'Frozen public query–key match; four evidence records per example'),
        ('Prefix priors', 'pi = softmax(gate(A[a] * B[b]))', 'Only the two visible cue tokens enter the gate'),
        ('Signed gains', 'g_0 = 1; g_1, g_2, g_3 learned', 'Only the private K vectors are trained'),
        ('Branch scores', 's_rj = (fW) dot (k_j * g_r)', 'j indexes the four records'),
        ('Branch answer', 'a_r = softmax_j(s_r); p_r = softmax(a_r @ V_rows)', 'Each record supplies a row from shared V'),
        ('Independent loss', '-log(sum_r pi_r * p_r(y))', 'Four answer distributions in training'),
        ('Posterior credit', 'rho_r = pi_r*p_r(y) / sum_s pi_s*p_s(y)', 'Observed label enters training only'),
        ('Top-1 deployment', 'p_argmax(pi)', 'Choose the branch from the prefix before reading'),
        ('Blended read', 'g_bar = sum_r pi_r*g_r; s_j = (fW) dot (k_j * g_bar)', 'Combine gains before one record softmax and one V read'),
        ('Blended loss', 'CE(one fused logit vector, y)', 'One loss per example, with no route posterior'),
        ('Guard', 'm = 1[stopgrad(pi_0) < .95]', 'Masks private and condition credit using the full batch denominator; V receives all targets'),
    ], columns=['component', 'formula', 'scope'])
    return fig, {'formulas': formulas}


def select_method(runs, curves, method, worlds):
    tag, arm, read, write, name, *_ = METHODS[method]
    candidates = runs.loc[runs['arm'].eq(arm)]
    assert candidates['primary'].isin((True, False)).all()
    assert candidates['primary'].eq(candidates['inference'].eq(read)).all()
    rows = mc.grid(candidates.loc[candidates['primary'].eq(True)], world=worlds)
    assert rows['init'].eq('identity').all() and rows['parts'].eq('k').all() and rows['value'].eq('shared').all()
    assert rows['train_read'].eq('probability' if read == 'hard' else read).all()
    if write != 'all':
        assert rows['write'].eq(write).all()
    assert rows[[*IDENTITIES, 'fork_sha256']].notna().all().all()
    assert rows[[*IDENTITIES, 'fork_sha256']].ne('').all().all()
    mc.validate_metrics(rows, ('restricted_k',), SUMS)
    assert rows[[*mm.FLAGS, 'joint_ok']].isin((True, False)).all().all()
    assert np.isfinite(rows[['tail_joint_worst_risk', 'tail_joint_worst_accuracy']]).all().all()
    hit = rows['hit'].eq(True)
    assert rows.loc[hit, 'confirm_k'].eq(rows.loc[hit, 'restricted_k']).all()
    assert rows.loc[hit, 'restricted_k'].isin(range(36, mm.CAP + 1, 12)).all()
    assert rows.loc[~hit, 'confirm_k'].isna().all()
    joint = rows['tail_joint_worst_risk'].le(.10) & rows['tail_joint_worst_accuracy'].ge(.95)
    assert rows['joint_ok'].eq(joint).all()
    assert rows['strict'].eq(joint & rows[list(mm.FLAGS)].eq(True).all(axis=1)).all()
    assert rows['tail_review_n'].eq(3 * 384).all()
    assert rows[[LOST, BEFORE]].mod(1).eq(0).all().all()
    assert (rows[LOST].ge(0) & rows[LOST].le(rows[BEFORE]) & rows[BEFORE].le(3 * 384)).all()

    use = curves['arm'].eq(arm) & curves['inference'].eq(read) & curves['panel'].eq('old_seen')
    selected = mc.grid(curves.loc[use], world=worlds, step=mm.OLD_STEPS, e=range(4))
    assert selected['n'].eq(384).all() and selected['tokens'].eq(64 * selected['step']).all()
    assert selected['init'].eq('identity').all() and np.isfinite(selected[CURVE_METRICS]).all().all()
    assert selected['accuracy'].between(0, 1).all()
    origins = rows.set_index('world').loc[selected['world'], ['source', 'data', 'label', *IDENTITIES]]
    np.testing.assert_array_equal(selected[origins.columns].to_numpy(), origins.to_numpy())
    meta = dict(method=method, name=name, source_run=tag, write=write)
    return rows.assign(**meta), selected.assign(**meta, update=selected['step'] - mm.WARM)


def read_matched(inputs):
    sources, origins, world_rows, functions = {}, {}, [], []
    for method, (tag, arm, _, write, *_) in METHODS.items():
        bundle = 'analysis/' + tag
        if tag not in sources:
            manifest = inputs.manifest(bundle)
            assert manifest['kind'] == 'v5_qk_aggregate'
            sources[tag] = manifest, inputs.read(bundle), inputs.read(bundle, 'curves.csv')
        manifest, runs, curves = sources[tag]
        cfg = manifest['config']
        assert (cfg['name'], cfg['operation'], cfg['init'], cfg['lr'], cfg['label']) == (
            tag, 'train', 'identity', .08, 'afree')
        assert arm in cfg['arms'] and sorted(cfg['worlds']) == sorted(manifest['worlds']) == list(mm.WORLDS)
        if write == 'all':
            assert 'write' not in cfg
        else:
            assert cfg['write'] == write
        runs, curves = select_method(runs, curves, method, mm.WORLDS)
        assert runs['source'].eq(cfg['source']).all() and runs['label'].eq(cfg['label']).all()
        origins[tag] = {key: manifest['inputs'][key]['sha256'] for key in ('source', 'dataset')}
        world_rows.append(runs)
        functions.append(curves)
    first_origin = next(iter(origins.values()))
    assert all(origin == first_origin for origin in origins.values())
    rows = mc.grid(pd.concat(world_rows, ignore_index=True), world=mm.WORLDS, method=tuple(METHODS))
    assert rows.groupby('world')[[*IDENTITIES, 'fork_sha256']].nunique().eq(1).all().all()
    return rows, pd.concat(functions, ignore_index=True)


def summarize(rows, functions, worlds):
    keys = ['method', 'world', 'step', 'update', 'population']
    world_curves = (functions.assign(population=np.where(functions['e'].eq(0), 'common', 'rare'))
                    .groupby(keys, as_index=False)[CURVE_METRICS].mean())
    means = (world_curves.groupby(['method', 'step', 'update', 'population'], as_index=False)
             .agg(accuracy=('accuracy', 'mean'), risk=('risk', 'mean'), n_worlds=('world', 'size')))
    assert means['n_worlds'].eq(len(worlds)).all()
    means['excess_nll_millinats'] = 1_000 * means['risk']
    endpoints = world_curves.pivot(index=['world', 'method'], columns=['population', 'step'], values='accuracy')
    selects = {'common_final_accuracy': ('common', mm.END), 'rare_joint_accuracy': ('rare', mm.JOINT),
               'rare_final_accuracy': ('rare', mm.END)}
    rows = rows.join(pd.DataFrame({name: endpoints[key] for name, key in selects.items()}), on=['world', 'method'])
    rows = rows.assign(rare_accuracy_change=rows['rare_final_accuracy'] - rows['rare_joint_accuracy'])
    estimate = mc.intervals(SEED, worlds)
    summary, levels = mc.summarize(rows, ('method',), LEVELS, SUMS, estimate)
    summary['lost_fraction_of_joint_correct'] = (
        summary[f'{LOST}_sum'].div(summary[f'{BEFORE}_sum'].where(summary[f'{BEFORE}_sum'].ne(0))))
    pairs = [(method, 'blend') for method in METHODS if method != 'blend']
    paired_worlds, paired = mc.contrasts(mc.method_deltas(rows, pairs, (*LEVELS, *SUMS)), estimate)
    return dict(worlds=rows, curve_functions=functions, curve_worlds=world_curves, curve_means=means,
                summary=summary, estimates=levels, paired_worlds=paired_worlds, paired=paired)


def plot_write(tables, worlds):
    fig = plt.figure(figsize=(16, 10))
    title(fig, '16', 'Which key-gain updates preserve rare rules?',
          f'{len(worlds)} matched worlds · identity gains at the fork · private K rate 0.08')
    handles = [Line2D([], [], color=color, ls=ls, marker=marker, label=name, lw=2)
               for _, _, _, _, name, color, marker, ls in METHODS.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.051, .851), ncol=5,
               frameon=False, fontsize=11, columnspacing=1.6)
    upper = fig.add_gridspec(1, 2, left=.10, right=.958, bottom=.515, top=.765, wspace=.24)
    means = tables['curve_means']
    for i, (population, label) in enumerate((('common', 'A   Common rule'), ('rare', 'B   Rare rules'))):
        ax = fig.add_subplot(upper[i])
        ax.set_title(label, loc='left', fontsize=18, weight='bold', pad=9)
        ax.axvspan(mm.CAP, mm.END - mm.WARM, color=PALE, zorder=0)
        ax.axvline(mm.CAP, color=SLATE, lw=.9, zorder=1)
        for method, (_, _, _, _, _, color, marker, ls) in METHODS.items():
            part = means.loc[means['population'].eq(population) & means['method'].eq(method)].sort_values('update')
            y = part['excess_nll_millinats'] if population == 'common' else 100 * part['accuracy']
            ax.plot(part['update'], y, color=color, lw=2, ls=ls, marker=marker, ms=5, markevery=[-1])
        ax.set(xlim=(0, mm.END - mm.WARM + 8), xticks=(0, 96, 192, 288, 384, 512),
               xlabel='Updates since the fork')
        if population == 'common':
            ax.set_ylabel(r'Excess NLL ($10^{-3}$ nats)')
            ax.yaxis.set_major_locator(MaxNLocator(5))
        else:
            ax.set(ylim=(0, 101), yticks=[0, 25, 50, 75, 100], ylabel='Accuracy (%)')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.9)
    lower = fig.add_gridspec(1, 3, left=.206, right=.938, bottom=.166, top=.390,
                             width_ratios=(1.20, .80, 1.25), wspace=.37)
    axes = [fig.add_subplot(lower[i]) for i in range(3)]
    summary = tables['summary'].set_index('method', verify_integrity=True)
    steps = tables['estimates'].loc[lambda x: x['metric'].eq('restricted_k')].set_index('method', verify_integrity=True)
    max_lost = int(summary[f'{LOST}_sum'].max())
    for ax, label, x_label in zip(axes, ('C   Learning speed', 'D   Strict passes', 'E   Rare answers lost'),
                                  ('Mean capped mix updates', 'Worlds passing', 'Correct → wrong in review'), strict=True):
        ax.set_title(label, loc='left', fontsize=17, weight='bold', pad=11)
        ax.set(yticks=range(len(METHODS)), ylim=(len(METHODS) - .5, -.5), xlabel=x_label)
        style_axis(ax)
    axes[0].set(yticklabels=[spec[4] for spec in METHODS.values()], xlim=(0, mm.CAP), xticks=(0, 96, 192, 288, 384))
    axes[1].set(xlim=(0, len(worlds) + 1), xticks=np.linspace(0, len(worlds), 5))
    axes[2].set_xlim(0, max_lost + max(1, .55 * max_lost))
    axes[2].xaxis.set_major_locator(MaxNLocator(4, integer=True))
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    for y, (method, (_, _, _, _, _, color, marker, _)) in enumerate(METHODS.items()):
        step = steps.loc[method]
        row = summary.loc[method]
        whisker(axes[0], y, step['point'], step['lower'], step['upper'], color, marker)
        passed, lost, before = (int(row[key]) for key in ('strict_sum', f'{LOST}_sum', f'{BEFORE}_sum'))
        axes[1].plot(passed, y, marker=marker, color=color, ls='none', ms=7)
        axes[2].plot(lost, y, marker=marker, color=color, ls='none', ms=7)
        axes[2].annotate(f'{lost:,} / {before:,}', (lost, y), xytext=(7, 0), textcoords='offset points',
                         va='center', fontsize=10, color=color)
    caption(fig, 'Shading marks common-only review. Rare accuracy averages the three rules within each world. '
                 'Mix predictions uses Top-1 at evaluation.\n'
                 'Misses count as 384 updates. Whiskers show 95% world intervals. Rare losses are out of the answers correct before review.')
    return fig


def provenance(inputs):
    path = Path(__file__).resolve()
    record = dict(kind='plot_source', file=str(path), sha256=sha256(path.read_bytes()).hexdigest())
    return pd.concat([inputs.provenance(), pd.DataFrame([record])], ignore_index=True)


def render(root, out, architecture_only=False):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    stems = ('14_split',) if architecture_only else ('14_split', '16_write')
    for path in out.iterdir() if out.exists() else ():
        if any(path.name.startswith((stem + '.', stem + '_')) for stem in stems):
            raise FileExistsError(path)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        fig, tables = architecture()
        export(fig, stage, '14_split', hashes=provenance(mc.SealedCSVs(root)), **tables)
        if not architecture_only:
            inputs = mc.SealedCSVs(root)
            rows, functions = read_matched(inputs)
            tables = summarize(rows, functions, mm.WORLDS)
            export(plot_write(tables, mm.WORLDS), stage, '16_write', hashes=provenance(inputs), **tables)
        for path in sorted(stage.iterdir()):
            (out / path.name).hardlink_to(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--architecture-only', action='store_true')
    args = parser.parse_args()
    render(args.root, args.out, args.architecture_only)


if __name__ == '__main__':
    main()
