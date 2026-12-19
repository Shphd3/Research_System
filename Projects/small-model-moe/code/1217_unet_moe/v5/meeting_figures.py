"""Render four meeting figures from archived experiment records."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


BLUE, SLATE, TEAL, DARK, ORANGE = '#3657B5', '#4C6076', '#00796F', '#14283F', '#B95319'
GRID, PALE = '#E1E8F0', '#F4F7FB'
SYNTHETIC = 'analysis/c2fresh/world.csv'
TRANSFER = 'analysis/t5cf/function_intervals.csv'
REAL = 'analysis/v06heldrep/paired.csv'
DATASET = 'inputs/v5b2'
EXAMPLE = 'v5/q12c/train/w173201_safe'

plt.rcParams.update({
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
    'font.size': 13, 'text.color': DARK, 'axes.labelcolor': DARK,
    'axes.edgecolor': GRID, 'xtick.color': SLATE, 'ytick.color': DARK,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def heading(fig, title, subtitle):
    fig.text(.06, .955, title, fontsize=23, weight='bold', va='top')
    fig.text(.06, .886, subtitle, fontsize=13, color=SLATE, va='top')


def caption(fig, text):
    fig.text(.06, .046, text, fontsize=12, color=SLATE, va='bottom', linespacing=1.45)


def export(fig, out, name, **tables):
    for extension in ('svg', 'pdf', 'png'):
        fig.savefig(out / f'{name}.{extension}', dpi=300)
    plt.close(fig)
    for suffix, table in tables.items():
        table.to_csv(out / f'{name}_{suffix}.csv', index=False)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=.9)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=8)


def whisker(ax, y, point, lower, upper, color, marker):
    ax.hlines(y, lower, upper, color=color, lw=2.0, zorder=3)
    ax.vlines([lower, upper], y - .038, y + .038, color=color, lw=1.3, zorder=3)
    ax.plot(point, y, marker=marker, markersize=8, color=color, markeredgecolor='white',
            markeredgewidth=.7, linestyle='none', zorder=4)


def synthetic(root, out):
    arms = {
        'ideal03': ('Oracle', SLATE), 'safe': ('Learned gains', TEAL),
        'full': ('Full experts', BLUE), 'single': ('One read', SLATE), 'shared': ('Shared QK', DARK),
    }
    source = pd.read_csv(root / SYNTHETIC, usecols=[
        'world', 'label', 'restricted_k', 'strict', 'hit', 'gate_mix', 'tail_joint_risk', 'tail_post_risk',
    ])
    first = source.loc[source['label'].eq(next(iter(arms))), 'world'].sort_values().to_numpy()
    assert len(first) == len(np.unique(first)) == 40
    draws = np.random.default_rng(121812).integers(len(first), size=(20_000, len(first)))
    jitter = np.random.default_rng(121812).permutation(np.linspace(-.31, .10, len(first)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.3), gridspec_kw={'width_ratios': (2.1, 1)})
    fig.subplots_adjust(left=.185, right=.93, bottom=.22, top=.75, wspace=.23)
    heading(fig, 'Learning speed and retention in the synthetic task',
            'Five architectures on the same 40 worlds')
    left.set_title('Updates to confirmed learning', loc='left', fontsize=15, weight='bold', pad=12)
    right.set_title('Strict passes', loc='left', fontsize=15, weight='bold', pad=12)
    points, estimates = [], []
    for y, (label, (name, color)) in enumerate(arms.items()):
        rows = source.loc[source['label'].eq(label)].sort_values('world').copy()
        np.testing.assert_array_equal(rows['world'], first)
        steps = rows['restricted_k'].to_numpy()
        hit = rows['hit'].to_numpy(dtype=bool)
        assert (steps[~hit] == 384).all()
        rows = rows.assign(architecture=name, plot_y=y + jitter, tail_targets_at_restriction=12 * steps,
                           source=SYNTHETIC)
        points.append(rows)
        lower, upper = np.percentile(steps[draws].mean(axis=1), [2.5, 97.5])
        point, passed = steps.mean(), int(rows['strict'].sum())
        estimates.append(dict(label=label, architecture=name, n_worlds=len(rows), strict_passes=passed,
                              mean_restricted_k=point, lower=lower, upper=upper,
                              tail_targets_per_update=12, bootstrap_draws=20_000, bootstrap_seed=121812))
        left.scatter(steps[hit], y + jitter[hit], s=17, color=color, alpha=.55, linewidth=0, zorder=3)
        left.scatter(steps[~hit], y + jitter[~hit], s=21, facecolors='none', edgecolors=ORANGE,
                     linewidths=.8, zorder=3)
        whisker(left, y + .30, point, lower, upper, color, 'D')
        right.hlines(y, 0, len(rows), color=GRID, linewidth=2.6)
        right.hlines(y, 0, passed, color=color, linewidth=3.2)
        right.plot(passed, y, 'o', color=color, markersize=8)
        right.annotate(f'{passed}/{len(rows)}', (passed, y), xytext=(9, 0), textcoords='offset points',
                       va='center', weight='bold', color=color)
    left.set(yticks=range(len(arms)), yticklabels=[name for name, _ in arms.values()],
             xlim=(-8, 399), xticks=[0, 96, 192, 288, 384], xlabel='Mixed-phase updates')
    right.set(yticks=range(len(arms)), yticklabels=[], xlim=(-1, 52), xticks=[0, 10, 20, 30, 40],
              xlabel='Worlds passing all criteria')
    for ax in (left, right):
        style_axis(ax)
        ax.set_ylim(len(arms) - .40, -.58)
    caption(fig, 'Each circle is one world. Hollow circles mark misses at the 384-update limit.\n'
                 'Diamonds show restricted means with 95% world bootstrap intervals. Each update includes 12 tail targets.')
    export(fig, out, '01_synthetic', worlds=pd.concat(points, ignore_index=True), summary=pd.DataFrame(estimates))


def intervals_in_millinats(rows):
    return rows.assign(**{f'{name}_millinats': 1_000 * rows[name] for name in ('point', 'lower', 'upper')})


def axis_range(ax, rows, *, pad=.10, ticks=5):
    low = min(0., float(rows['lower_millinats'].min()))
    high = max(0., float(rows['upper_millinats'].max()))
    margin = pad * (high - low)
    ax.set_xlim(low - margin, high + margin)
    ax.xaxis.set_major_locator(MaxNLocator(ticks))
    ax.axvline(0, color=SLATE, lw=1.15, zorder=2)
    style_axis(ax)


def transfer(root, out):
    sites = {'qk': 'Query / key', 'v': 'Value', 'gate': 'Gate'}
    groups = {'mean_same': ('Same function', TEAL, 'o'), 'mean_other': ('Different function', BLUE, 's')}
    frame = pd.read_csv(root / TRANSFER)
    keep = (frame['step'].eq(48) & frame['eta'].eq(.03) & frame['metric'].eq('gain')
            & frame['subgroup'].eq('rare_same_vs_other'))
    keys = pd.MultiIndex.from_product([sites, groups], names=['site', 'statistic'])
    rows = frame.loc[keep].set_index(['site', 'statistic'], verify_integrity=True).loc[keys].reset_index()
    assert rows['n_worlds'].eq(40).all()
    rows = intervals_in_millinats(rows).assign(source=TRANSFER)
    fig, ax = plt.subplots(figsize=(11.6, 6.1))
    fig.subplots_adjust(left=.19, right=.83, bottom=.225, top=.72)
    heading(fig, 'Where do rare-function updates transfer?',
            'Step 48 updates of norm 0.03, evaluated on independent rare-function targets')
    handles = []
    for group, (label, color, marker) in groups.items():
        handles.append(Line2D([], [], color=color, marker=marker, lw=2, label=label))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.18, .834), ncol=2, frameon=False)
    for i, site in enumerate(sites):
        for (statistic, (_, color, marker)), offset in zip(groups.items(), (-.22, .22), strict=True):
            row, = rows.loc[rows['site'].eq(site) & rows['statistic'].eq(statistic)].itertuples(index=False)
            y = i + offset
            whisker(ax, y, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
            ax.text(1.045, y, f'{row.point_millinats:+.2f}', color=color, weight='bold',
                    transform=ax.get_yaxis_transform(), va='center')
    ax.text(1.045, 1.02, 'Estimate', transform=ax.transAxes, color=SLATE, fontsize=12)
    ax.set(yticks=range(len(sites)), yticklabels=list(sites.values()), ylim=(2.62, -.62),
           xlabel='Cross-entropy reduction (millinats)')
    axis_range(ax, rows)
    caption(fig, 'Positive values indicate lower cross-entropy after the update.\n'
                 'Same- and different-function estimates use paired worlds (N = 40). Whiskers show 95% world intervals.')
    export(fig, out, '02_transfer', estimates=rows)


def real(root, out):
    arms = {
        's4': ('Shared', SLATE, 'o'), 'l5': ('Linear', ORANGE, 's'),
        'f7': ('Fused read', TEAL, '^'), 'm5': ('Four paths / Top-1', BLUE, 'D'),
    }
    panels = (
        {'all': 'All tokens', 'common': 'Common', 'tail': 'All tail', 'tail_first': 'Tail, first mention'},
        {'tail_seen': 'Tail, seen', 'tail_linked': 'Same preceding token', 'tail_separate': 'New preceding token'},
    )
    frame = pd.read_csv(root / REAL)
    keep = frame['base'].eq('native') & frame['stage'].eq('mix') & frame['metric'].eq('top1')
    keys = pd.MultiIndex.from_product([tuple(panels[0]) + tuple(panels[1]), arms], names=['bucket', 'arm'])
    rows = frame.loc[keep & frame['arm'].isin(arms)].set_index(['bucket', 'arm'], verify_integrity=True)
    rows = intervals_in_millinats(rows.loc[keys].reset_index()).assign(source=REAL)
    assert rows['n_models'].eq(4).all()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 7.0))
    fig.subplots_adjust(left=.175, right=.965, bottom=.20, top=.72, wspace=.66)
    heading(fig, 'Where continuation changes next-token loss',
            'Four frozen bases evaluated on the same 2,048 documents after 524,288 training targets')
    handles = [Line2D([], [], marker=marker, color=color, lw=2, label=name) for name, color, marker in arms.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .83), ncol=4, frameon=False)
    for ax, buckets, title in zip(axes, panels, ('Full evaluation and first mentions', 'Repeated tail tokens'), strict=True):
        selected = rows.loc[rows['bucket'].isin(buckets)]
        counts = []
        for i, (bucket, name) in enumerate(buckets.items()):
            block = selected.loc[selected['bucket'].eq(bucket)].set_index('arm')
            n, = block['n'].unique()
            counts.append(f'{name}\nn = {n:,}')
            if i % 2 == 0:
                ax.axhspan(i - .45, i + .45, facecolor=PALE, zorder=0)
            for (arm, (_, color, marker)), offset in zip(arms.items(), np.linspace(-.30, .30, len(arms)), strict=True):
                row = block.loc[arm]
                whisker(ax, i + offset, row['point_millinats'], row['lower_millinats'], row['upper_millinats'], color, marker)
        ax.set_title(title, loc='left', fontsize=15, weight='bold', pad=10)
        ax.set(yticks=range(len(buckets)), yticklabels=counts, ylim=(len(buckets) - .47, -.53),
               xlabel='NLL difference vs. native (millinats)')
        axis_range(ax, selected, ticks=4)
    caption(fig, 'Negative values indicate lower loss. Panels use separate horizontal scales with zero shown in both.\n'
                 'Whiskers show paired 95% document bootstrap intervals. Token counts are for the shared evaluation set.')
    export(fig, out, '03_real', estimates=rows)


def box(ax, x, y, width, height, text, *, fill=PALE, edge=GRID, color=DARK, size=13, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0,rounding_size=.9',
                                facecolor=fill, edgecolor=edge, lw=1.25))
    ax.text(x + width / 2, y + height / 2, text, ha='center', va='center', color=color,
            fontsize=size, weight=weight, linespacing=1.28)


def arrow(ax, start, end, *, color=SLATE):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=13, linewidth=1.3,
                                 shrinkA=0, shrinkB=0, color=color))


def architecture(root, out):
    input_file, vocab_file = f'{DATASET}/w173201.npz', f'{DATASET}/vocab.json'
    snapshot_file, gate_file = f'{EXAMPLE}/snapshots.npz', f'{EXAMPLE}/joint_gate.npz'
    vocab = json.loads((root / vocab_file).read_text(encoding='utf-8'))
    with np.load(root / input_file, allow_pickle=False) as data:
        x = data['old_seen_x'][1, 0]
    with np.load(root / snapshot_file, allow_pickle=False) as snapshot:
        steps = snapshot['old_seen_steps']
        warm, = np.flatnonzero(steps == 384)
        joint, = np.flatnonzero(steps == 768)
        chosen = int(snapshot['old_seen_pos'][1, 0])
        warm_color, joint_color = snapshot['old_seen_pred'][[warm, joint], 1, 0].astype(int) + 55
        mass = snapshot['old_seen_attn_mass'][[warm, joint], 1, 0]
    a, b = (int(x[42]) - 71, int(x[43]) - 83)
    with np.load(root / gate_file, allow_pickle=False) as gate:
        pi = gate['probabilities'].reshape(12, 12, 4)[a, b]
    route = int(pi.argmax())
    cues = [vocab[int(token)].removeprefix('<v5-').removesuffix('>') for token in x[42:44]]
    place, item = vocab[int(x[40])], vocab[int(x[37])]
    records = pd.DataFrame({
        'row': np.arange(1, 5), 'place_id': x[2:32:8], 'item_id': x[4:32:8], 'color_id': x[7:32:8],
    })
    for column in ('place', 'item', 'color'):
        records[column] = records[f'{column}_id'].map(vocab.__getitem__)
    records = records.assign(warm_prediction=records['color_id'].eq(warm_color),
                             target_row=records.index == chosen, source=input_file)
    observations = pd.DataFrame({
        'world': 173201, 'panel': 'old_seen', 'function': 1, 'example_index': 0,
        'step': steps[[warm, joint]], 'query_alias_id': int(x[40]), 'query_alias': place,
        'query_item_id': int(x[37]), 'query_item': item, 'cue_a_id': int(x[42]), 'cue_a': cues[0],
        'cue_b_id': int(x[43]), 'cue_b': cues[1], 'target_row': chosen + 1, 'target_attention_mass': mass,
        'prediction_color_id': [warm_color, joint_color], 'prediction_color': [vocab[warm_color], vocab[joint_color]],
        'source': snapshot_file, 'vocabulary_source': vocab_file,
    })
    gates = pd.DataFrame(dict(route=np.arange(len(pi)), probability=pi, selected=np.arange(len(pi)) == route,
                              cue_a=cues[0], cue_b=cues[1], source=gate_file))

    fig = plt.figure(figsize=(14.4, 8.0))
    heading(fig, 'How the prefix gate changes the evidence read',
            'One observed example from the learned-gain arm, world 173201')
    ax = fig.add_axes([.06, .13, .90, .70], xlim=(0, 120), ylim=(0, 64), frameon=False)
    ax.set_axis_off()
    ax.text(0, 61.6, 'Observed input', fontsize=16, weight='bold', va='center')
    ax.text(0, 56.4, f'Query   {place}  /  {item}', fontsize=14, va='center')
    ax.add_patch(Rectangle((0, 46), 42, 5.5, facecolor=DARK, edgecolor='none'))
    for xpos, label in zip((2, 13, 25, 36), ('Row', 'Place', 'Item', 'Color'), strict=True):
        ax.text(xpos, 48.75, label, color='white', weight='bold', fontsize=12, va='center', ha='left' if xpos == 2 else 'center')
    for i, row in enumerate(records.itertuples(index=False)):
        top = 46 - 6.2 * i
        fill = '#E5EBF4' if row.target_row else '#E1F2EB' if row.warm_prediction else 'white'
        accent = BLUE if row.target_row else TEAL if row.warm_prediction else GRID
        ax.add_patch(Rectangle((0, top - 6.2), 42, 6.2, facecolor=fill, edgecolor=GRID, lw=.75))
        ax.add_patch(Rectangle((0, top - 6.2), .6, 6.2, facecolor=accent, edgecolor='none'))
        for xpos, value in zip((3, 13, 25, 36), (row.row, row.place, row.item, row.color), strict=True):
            ax.text(xpos, top - 3.1, str(value), fontsize=12, va='center', ha='center',
                    weight='bold' if row.target_row or row.warm_prediction else 'normal')
    ax.text(0, 17.5, 'Prediction and target-row attention', fontsize=14, weight='bold')
    for xpos, label, color, value, fill, edge in zip(
            (0, 23), ('After warm-up', 'After mixed training'), (warm_color, joint_color), mass,
            ('#E1F2EB', '#E5EBF4'), (TEAL, BLUE), strict=True):
        box(ax, xpos, 4, 19, 10.3, f'{label}\n{vocab[color]}  ·  {value:.2%}', fill=fill, edge=edge, size=12)
    arrow(ax, (19.35, 9.15), (22.65, 9.15))

    box(ax, 49, 56, 19, 6.4, f'{cues[0]} × {cues[1]}', size=14, weight='bold')
    box(ax, 74, 56, 22, 6.4, 'Prefix gate', fill='#E7EEF9', edge=BLUE, weight='bold')
    arrow(ax, (68.4, 59.2), (73.6, 59.2))
    centers = (55.5, 74, 92.5, 111)
    ax.plot([85, 85], [56, 53], color=SLATE, lw=1.3)
    ax.plot([centers[0], centers[-1]], [53, 53], color=SLATE, lw=1.3)
    for r, center in enumerate(centers):
        active = r == route
        label = 'Public match\nFrozen QK' if r == 0 else f'Expert {r}\nSigned QK gains'
        box(ax, center - 8.5, 40, 17, 9.7, label,
            fill='#E7EEF9' if active else PALE, edge=BLUE if active else GRID,
            color=BLUE if active else DARK, size=12, weight='bold' if active else 'normal')
        arrow(ax, (center, 52.85), (center, 50.05), color=BLUE if active else SLATE)
        ax.plot([center, center], [39.9, 36.7], color=SLATE, lw=1.2)
    ax.plot([centers[0], centers[-1]], [36.7, 36.7], color=SLATE, lw=1.2)
    arrow(ax, (83, 36.6), (83, 34))
    box(ax, 47, 23, 72.5, 10.5,
        'Training\nFour separate answer distributions with shared V\nObserved answer sets posterior credit across paths', size=12)
    ax.text(47, 17.5, 'Inference', fontsize=14, weight='bold')
    box(ax, 47, 4, 21.5, 10.3, f'Prefix gate\nSelects expert {route}', fill='#E7EEF9', edge=BLUE, size=12, weight='bold')
    box(ax, 72.5, 4, 22, 10.3, 'One attention read\nShared V', size=12)
    box(ax, 98.5, 4, 21, 10.3, f'Predicted color\n{vocab[joint_color]}', fill='#E7EEF9', edge=BLUE, size=12)
    arrow(ax, (68.9, 9.15), (72.1, 9.15), color=BLUE)
    arrow(ax, (94.9, 9.15), (98.1, 9.15), color=BLUE)
    caption(fig, 'The highlighted evidence rows and attention masses come from the same prompt at steps 384 and 768.')
    export(fig, out, '04_architecture', records=records, observations=observations, gate=gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        parser.error('--out must be outside the experiment root')
    out.mkdir(parents=True, exist_ok=True)
    for render in (synthetic, transfer, real, architecture):
        render(root, out)


if __name__ == '__main__':
    main()
