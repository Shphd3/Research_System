"""Plot frozen routing repair and online gate feedback from sealed results."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import meeting_figures as mf
import meeting_reversal as reversal
from meeting_evidence import SealedInputs, close
from qk_data import BATCH, MIX, PAIR_WORDS, REVIEW
from qk_report import ENTROPY, TAIL_ACC, TAIL_R


REPLAY = {'native_channels': 'Original single read', 'self': 'Credit with old gate',
          'primary': 'Answer credit', 'channels_repair': 'Selective correction',
          'channels_displaced': 'Correction moved'}
ONLINE = {'none': 'No extra supervision', 'rescue': 'Answer credit', 'posterior': 'With old gate',
          'cycle': 'Rotated credit', 'error': 'All errors'}
EXAMPLE = (173905, 82)
SEED, DRAWS = 121859, 10_000
COLORS = (mf.SLATE, mf.TEAL, mf.BLUE, mf.ORANGE, mf.DARK)
WORLD_COUNT = 40
START = ['source', 'label', 'data', 'stream_sha256', 'data_sha256', 'warm_sha256', 'prior_sha256',
         'fork_sha256', 'warm_ok', 'e0_warm_accuracy', 'e0_warm_risk', 'e0_warm_attn_acc',
         'e0_warm_attn_mass', 'train_forward_mac_per_example']
DELTA_FIELDS = ['restricted_k', 'strict', 'tail_held_joint_risk', 'tail_held_post_risk', 'review_dr',
                'tail_review_correct_to_wrong', 'tail_review_wrong_to_correct']


def replay_example(support, diagnostics):
    keys = ['world', 'pair']
    indexed = support.set_index(keys, verify_integrity=True)
    assert indexed.index.sort_values().equals(pd.MultiIndex.from_product(
        (reversal.WORLDS, range(PAIR_WORDS**2)), names=keys))
    np.testing.assert_array_equal(indexed.groupby(level='world')['n'].sum(), MIX * BATCH)
    for name, total in (('prior', 1), ('S', indexed['n']), ('posterior', indexed['n']),
                        ('R', indexed['repair_count'])):
        values = indexed[[f'{name}_{route}' for route in range(4)]]
        assert values.ge(0).all().all()
        np.testing.assert_allclose(values.sum(axis=1), total, atol=2e-6, rtol=2e-7, err_msg=name)
    example = indexed.loc[EXAMPLE]
    assert example['n'] == 32 and example['native_hard_route'] == 3
    matched = diagnostics.set_index(['panel', *keys, 'e'], verify_integrity=True).loc[('old_seen', *EXAMPLE), :]
    diagnostic, = matched.itertuples()
    assert diagnostic.Index in (1, 2, 3)
    assert diagnostic.observed_n == example['n']
    assert diagnostic.n * 24 == reversal.PANEL_N
    rows = []
    for route in (2, 3):
        prior = example[f'prior_{route}']
        close(getattr(diagnostic, f'prior_{route}'), prior, name='Diagnostic prior')
        correct = getattr(diagnostic, f'route_{route}_correct')
        assert 0 <= correct <= diagnostic.n
        for field, credit in (('posterior', 'With old gate'), ('S', 'Answer only')):
            value = example[f'{field}_{route}']
            close(getattr(diagnostic, f'{field}_{route}'), value, name='Diagnostic credit')
            rows.append(dict(world=EXAMPLE[0], pair=EXAMPLE[1], panel='old_seen', e=diagnostic.Index,
                             expert=route, credit=credit, observed_n=int(example['n']), credit_sum=value,
                             prior=prior, evaluation_n=diagnostic.n, correct=correct))
    return pd.DataFrame(rows)


def replay_endpoints(panels, worlds=reversal.WORLDS, panel_n=reversal.PANEL_N):
    """Compare all three old-seen tail functions at the frozen mix endpoint."""
    keys = ['policy', 'world', 'e']
    keep = panels['panel'].eq('old_seen') & panels['e'].isin((1, 2, 3)) & panels['policy'].isin(REPLAY)
    rows = panels.loc[keep].set_index(keys, verify_integrity=True)
    grid = pd.MultiIndex.from_product((REPLAY, worlds, (1, 2, 3)), names=keys)
    assert len(rows) == len(grid)
    rows = rows.loc[grid].copy()
    assert rows['n'].eq(panel_n).all() and rows['nondeployable'].eq(False).all()
    close(rows['accuracy'], rows['correct'] / panel_n, name='Clean accuracy')
    close(rows['nll'], rows['nll_sum'] / panel_n, name='Expected NLL')
    close(rows['risk'], rows['nll'] - ENTROPY, name='Excess loss')
    baseline = rows.loc['native_channels']
    before = baseline['correct'].reindex(rows.index.droplevel('policy')).to_numpy()
    loss, gain = rows['correct_to_wrong'], rows['wrong_to_correct']
    assert loss.between(0, before).all() and gain.between(0, panel_n - before).all()
    assert baseline[['correct_to_wrong', 'wrong_to_correct']].eq(0).all().all()
    np.testing.assert_array_equal(rows['correct'], before - loss + gain)
    rows['function_pass'] = rows['accuracy'].ge(TAIL_ACC) & rows['risk'].le(TAIL_R)
    counts = rows.groupby(level=['policy', 'world'], sort=False).agg(
        endpoint_pass=('function_pass', 'all'), n=('n', 'sum'),
        corrected=('wrong_to_correct', 'sum'), damaged=('correct_to_wrong', 'sum'))
    summary = counts.groupby(level='policy', sort=False).agg(
        worlds=('endpoint_pass', 'size'), passes=('endpoint_pass', 'sum'),
        n=('n', 'sum'), corrected=('corrected', 'sum'), damaged=('damaged', 'sum')).reset_index()
    return dict(panels=rows.reset_index(), worlds=counts.reset_index(),
                summary=summary.assign(method=summary['policy'].map(REPLAY)))


def load_replay(inputs):
    run = 'q52replay'
    manifest = inputs.manifest(run, 'v5_qk_cue_repair')
    binding = manifest['inputs']['analysis']
    base_manifest = inputs.root / 'analysis/q51base/manifest.json'
    assert Path(binding['path']).resolve() == base_manifest.resolve()
    inputs.manifest('q51base', 'v5_qk_aggregate', binding['sha256'])
    support, diagnostics, panels = (inputs.csv(run, manifest, f'{name}.csv')
                                     for name in ('support', 'cue_diagnostics', 'panels'))
    return dict(example=replay_example(support, diagnostics), **replay_endpoints(panels))


def aligned(rows, baseline):
    """Require the same ordered worlds and identical starts within each read."""
    assert rows.index.equals(baseline.index), 'Worlds or inference reads differ'
    pd.testing.assert_frame_equal(rows[START], baseline[START], check_exact=True)


def online_rows(frame, mode, run, worlds):
    rows = frame.loc[frame['arm'].eq('kblend')].set_index(['inference', 'world'], verify_integrity=True).sort_index()
    grid = pd.MultiIndex.from_product((('channels', 'hard'), worlds), names=rows.index.names)
    assert rows.index.equals(grid)
    for field, value in dict(init='identity', write='guard', train_read='channels', parts='k', value='shared').items():
        assert rows[field].eq(value).all(), field
    np.testing.assert_array_equal(rows['primary'], rows.index.get_level_values('inference') == 'channels')
    assert rows['strict'].isin((True, False)).all() and rows['hit'].isin((True, False)).all()
    assert rows['restricted_k'].between(1, MIX).all()
    assert rows.loc[rows['hit'].eq(False), 'restricted_k'].eq(MIX).all()
    base_mac = rows['train_forward_mac_per_example'] * BATCH
    extra = rows['mix_forward_mac'] - MIX * base_mac
    if mode == 'none':
        assert extra.eq(0).all() and 'feedback' not in rows
    else:
        assert rows['feedback'].eq(mode).all()
        np.testing.assert_array_equal(extra, rows['mix_extra_forward_mac'])
        np.testing.assert_array_equal(extra, rows['extra_forward_mac'])
        np.testing.assert_array_equal(extra, rows['total_probes'] * rows['probe_forward_mac_per_example'])
        assert extra.ge(0).all()
    np.testing.assert_array_equal(rows['main_forward_mac'], (MIX + REVIEW) * base_mac + extra)
    np.testing.assert_array_equal(rows.loc['channels', 'mix_forward_mac'], rows.loc['hard', 'mix_forward_mac'])
    return rows.assign(mode=mode, run=run, method=ONLINE[mode], added_mix_mac=extra)


def interval(values, draws):
    return np.percentile(values[draws].mean(axis=1), (2.5, 97.5))


def online_estimates(channels):
    """Use the same world draws for levels and within-world differences."""
    baseline = channels['none']
    n = len(baseline)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    summaries, paired, deltas = [], [], []
    for mode, rows in channels.items():
        aligned(rows, baseline)
        metadata = dict(mode=mode, method=ONLINE[mode], worlds=n, bootstrap_seed=SEED, bootstrap_draws=DRAWS)
        values = rows['restricted_k'].to_numpy()
        lower, upper = interval(values, draws)
        base_mac = int(baseline['mix_forward_mac'].sum())
        extra_mac = int(rows['added_mix_mac'].sum())
        summaries.append(dict(**metadata, mean_restricted_k=values.mean(), lower=lower, upper=upper,
                              strict_passes=int(rows['strict'].sum()), extra_mix_mac=extra_mac,
                              baseline_mix_mac=base_mac, extra_mix_pct=100 * extra_mac / base_mac))
        difference = rows[DELTA_FIELDS].astype(float) - baseline[DELTA_FIELDS].astype(float)
        assert np.isfinite(difference.to_numpy()).all()
        deltas.append(difference.add_prefix('delta_').assign(mode=mode).reset_index())
        for metric in DELTA_FIELDS:
            values = difference[metric].to_numpy()
            # Express strict differences in worlds per cohort, retaining signed paired changes.
            scale = n if metric == 'strict' else 1
            low, high = interval(values, draws) * scale
            paired.append(dict(**metadata, metric=metric, unit='worlds' if metric == 'strict' else 'per_world',
                               point=values.mean() * scale, lower=low, upper=high))
    return dict(summary=pd.DataFrame(summaries), paired=pd.DataFrame(paired), deltas=pd.concat(deltas, ignore_index=True))


def load_online(inputs, base, prefix):
    blocks = {}
    for mode in ONLINE:
        run = base if mode == 'none' else prefix + mode
        manifest = inputs.manifest(run, 'v5_qk_aggregate')
        cfg = manifest['config']
        assert cfg['name'] == run and cfg['operation'] == 'train' and 'kblend' in cfg['arms']
        assert (cfg['init'], cfg['write']) == ('identity', 'guard')
        assert cfg['worlds'] == manifest['worlds']
        cohort = tuple(sorted(cfg['worlds']))
        assert len(cohort) == len(set(cohort)) == WORLD_COUNT
        recipe = tuple(cfg[field] for field in ('source', 'label', 'lr', 'gate_lr', 'v_lr'))
        if mode == 'none':
            assert 'feedback' not in cfg
            worlds, baseline_recipe = cohort, recipe
            thresholds = manifest['settings']['thresholds']
        else:
            assert cfg['feedback'] == mode
            assert cohort == worlds and recipe == baseline_recipe
            assert manifest['settings']['thresholds'] == thresholds
        frame = inputs.csv(run, manifest, 'runs.csv')
        blocks[mode] = online_rows(frame, mode, run, worlds)
        aligned(blocks[mode], blocks['none'])
    channels = {mode: block.loc['channels'] for mode, block in blocks.items()}
    return dict(worlds=pd.concat(channels.values()).reset_index(),
                hard=pd.concat([block.loc['hard'] for block in blocks.values()]).reset_index(),
                **online_estimates(channels))


def pass_marks(ax, summary, *, endpoint):
    """Keep labels in a fixed column beyond the largest possible count."""
    for y, (row, color) in enumerate(zip(summary.itertuples(index=False), COLORS, strict=True)):
        ax.hlines(y, 0, row.worlds, color=mf.GRID, lw=3)
        ax.hlines(y, 0, row.passes, color=color, lw=4)
        ax.plot(row.passes, y, 'o', color=color, ms=8, zorder=4)
        ax.text(row.worlds + 3, y, f'{row.passes}/{row.worlds}', va='center', weight='bold')
    ax.set(xlim=(-1, 53), xticks=[0, 10, 20, 30, 40],
           ylim=(4.6, -.6), yticks=range(5), yticklabels=summary['method'] if endpoint else [''] * 5)
    ax.set_title('Frozen endpoint pass' if endpoint else 'Strict training pass', loc='left', weight='bold', pad=14)
    mf.style_axis(ax)


def side_column(fig, rect, title, values):
    ax = fig.add_axes(rect, ylim=(4.6, -.6))
    ax.set_axis_off()
    ax.set_title(title, loc='center', weight='bold', pad=14, fontsize=13)
    for y, value in enumerate(values):
        ax.text(.5, y, value, ha='center', va='center', transform=ax.get_yaxis_transform(), weight='bold')
    return ax


def plot_replay(example, summary):
    fig = mf.plt.figure(figsize=(15.5, 8))
    mf.heading(fig, '40   Can earlier answers correct a frozen gate?',
               'Q52 on Q51 checkpoints   /   K-only attention   /   No weight updates')
    cue = example.drop_duplicates('expert').set_index('expert')
    a, b = cue.loc[3], cue.loc[2]
    fig.text(.06, .788, f'World {int(a.world)}, cue {int(a.pair)}   ·   Old gate assigned Expert 3 {a.prior:.2%}', weight='bold')
    fig.text(.06, .745, f'Clean evaluation   ·   Expert 3: {int(a.correct)}/{int(a.evaluation_n)} correct   ·   '
                        f'Expert 2: {int(b.correct)}/{int(b.evaluation_n)} correct', color=mf.SLATE)
    left = fig.add_axes([.123, .255, .282, .38])
    count = fig.add_axes([.404, .255, .054, .38], sharey=left)
    count.set_axis_off()
    for i, (credit, color) in enumerate((('With old gate', mf.SLATE), ('Answer only', mf.TEAL))):
        values = example.set_index(['credit', 'expert']).loc[credit, 'credit_sum'].reindex([2, 3])
        y = np.arange(2) + (-.19 if i == 0 else .19)
        left.barh(y, values, height=.32, color=color, label=credit)
        for pos, value in zip(y, values, strict=True):
            count.text(.5, pos, f'{value:.2f}', ha='center', va='center', weight='bold', color=color)
    left.set(xlim=(0, 32), xticks=[0, 8, 16, 24, 32], ylim=(1.58, -.58), yticks=[0, 1],
             yticklabels=['Expert 2', 'Expert 3'], xlabel='Summed credit across 32 training answers')
    left.legend(loc='lower left', bbox_to_anchor=(0, 1.015), ncol=2, frameon=False, fontsize=12)
    mf.style_axis(left)
    right = fig.add_axes([.625, .255, .213, .38])
    pass_marks(right, summary, endpoint=True)
    side_column(fig, [.846, .255, .066, .38], 'Corrected', (f'{n:,}' for n in summary['corrected']))
    side_column(fig, [.920, .255, .065, .38], 'Damaged', (f'{n:,}' for n in summary['damaged']))
    mf.caption(fig, 'Endpoint pass requires at least 95% accuracy and at most 0.10 excess loss in each of three old-seen tail functions.\n'
                    'Answer counts compare the same tail predictions with the original single read. Replay adds about three mixed phases of forward MACs.')
    return fig


def plot_online(summary, figure_id=41):
    fig = mf.plt.figure(figsize=(15.5, 8))
    mf.heading(fig, f'{figure_id}   Does online feedback improve gate training?',
               'Matched worlds and training streams   /   Private K gains   /   One channel read at inference')
    left = fig.add_axes([.225, .235, .331, .48])
    right = fig.add_axes([.605, .235, .229, .48])
    for y, (row, color) in enumerate(zip(summary.itertuples(index=False), COLORS, strict=True)):
        mf.whisker(left, y, row.mean_restricted_k, row.lower, row.upper, color, 'D')
    left.set(xlim=(-8, MIX + 12), xticks=[0, 96, 192, 288, MIX], ylim=(4.6, -.6),
             yticks=range(5), yticklabels=summary['method'], xlabel='Mixed-phase updates')
    left.set_title('Mean updates to confirmed learning', loc='left', weight='bold', pad=14)
    mf.style_axis(left)
    pass_marks(right, summary.rename(columns={'strict_passes': 'passes'}), endpoint=False)
    side_column(fig, [.858, .235, .125, .48], 'Extra forward MACs',
                (f'{pct:.2f}%' for pct in summary['extra_mix_pct']))
    mf.caption(fig, 'Misses contribute 384 updates. Whiskers show 95% intervals from 10,000 paired world resamples.\n'
                    'Strict pass includes learning and retention. Probe overhead is relative to the baseline mixed phase.')
    return fig


def export_one(inputs, out, stem, fig, tables):
    for module in (__file__, reversal.__file__, mf.__file__, SealedInputs.manifest.__code__.co_filename):
        inputs.read(Path(module).resolve(), 'plot_source')
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        mf.export(fig, stage, stem, **tables, hashes=pd.DataFrame(inputs.hashes).drop_duplicates())
        files = sorted(stage.iterdir())
        digests = pd.DataFrame([dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest()) for path in files])
        checksum = stage / f'{stem}_outputs.csv'
        digests.to_csv(checksum, index=False)
        for path in (*files, checksum):
            dest = out / path.name
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
        for path in (*files, checksum):
            (out / path.name).hardlink_to(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=('replay', 'online'), required=True)
    parser.add_argument('--prefix', default='q53')
    parser.add_argument('--base', default='q51base')
    parser.add_argument('--id', type=int, default=41)
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    assert out.is_dir() and not out.is_relative_to(root), '--out must be an existing directory outside the execution root'
    assert args.prefix.isidentifier() and args.base.isidentifier()
    inputs = SealedInputs(root)
    if args.only == 'replay':
        tables = load_replay(inputs)
        export_one(inputs, out, '40_replay', plot_replay(tables['example'], tables['summary']), tables)
    else:
        tables = load_online(inputs, args.base, args.prefix)
        export_one(inputs, out, f'{args.id}_online', plot_online(tables['summary'], args.id), tables)


if __name__ == '__main__':
    main()
