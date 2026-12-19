"""Render paired route-repair and FFN loss evidence from local archives."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

import meeting_confirm as confirm
import meeting_figures as mf
from meeting_evidence import BUCKETS, SealedInputs
from meeting_feedback import export_one


DEVELOPMENT = tuple(range(174201, 174361))
INTERRUPTED = DEVELOPMENT[:6]
VALIDATION = tuple(range(174401, 174561))
METHODS = {
    'unedited': ('Original', mf.SLATE),
    'success_displaced': ('Displaced', mf.DARK),
    'all_equal': ('Counts', mf.BLUE),
    'success_equal': ('Success', mf.TEAL),
    'success_euclidean': ('Euclidean', mf.ORANGE),
}
READS = ('hard', 'channels')
KEYS = ['world', 'policy', 'inference']
START = ['warm_sha256', 'fork_sha256', 'stream_sha256', 'joint_adam_sha256']
ENDPOINTS = ['joint_sha256', 'final_sha256']
UNEDITED_MATCH = ['strict', 'hit', 'restricted_k', *ENDPOINTS, *START[:3]]
TIMES = ('seconds_full', 'seconds_at_k', 'warm_seconds', 'prior_seconds', 'original_mix_seconds',
         'original_review_seconds', 'replay_mix_seconds', 'tally_seconds', 'edit_seconds', 'review_seconds')
METRICS = ('strict', 'hit', 'restricted_k', 'e0_joint_risk', 'e0_post_risk', 'tail_joint_risk',
           'tail_post_risk', 'tail_held_joint_risk', 'planned_cues', 'changed_cues', *TIMES)
SEED, DRAWS = 121862, 20_000
FFN_METHODS = {'vector_RX': ('Vector score', mf.BLUE, 'o'), 'peer_direct': ('Peer choice', mf.TEAL, 'D')}
FFN_METRICS = ('nll', 'group_nll', 'within_nll', 'within_acc')
FFN_PANELS = (
    ('Tail loss components', {('tail', 'nll'): 'Total NLL', ('tail', 'group_nll'): 'Group mass NLL',
                              ('tail', 'within_nll'): 'Within-group NLL'}),
    ('Within-group loss by occurrence', {('tail_first', 'within_nll'): 'First occurrence',
                                        ('tail_seen', 'within_nll'): 'Repeated token'}),
)


def paired_worlds(frame, worlds):
    grid = pd.MultiIndex.from_product((worlds, METHODS, READS), names=KEYS)
    rows = frame.set_index(KEYS, verify_integrity=True)
    assert rows.index.sort_values().equals(grid.sort_values()), 'Incomplete world, method or read grid'
    rows = rows.loc[grid]
    assert rows[START + ENDPOINTS].notna().all().all()
    assert rows[START].groupby(level='world').nunique().eq(1).all().all(), 'Unpaired starts'
    assert rows[ENDPOINTS].groupby(level=['world', 'policy']).nunique().eq(1).all().all(), 'Read-specific weights'
    for flag in ('strict', 'hit'):
        assert rows[flag].isin((True, False)).all(), flag
    assert not (rows['strict'].eq(True) & rows['hit'].eq(False)).any()
    assert np.isfinite(rows[list(METRICS)].to_numpy(dtype=float)).all()
    return rows


def verify_unedited(rows, original):
    expected = original.set_index(['world', 'inference'], verify_integrity=True)
    actual = rows.xs('unedited', level='policy')
    assert actual.index.sort_values().equals(expected.index.sort_values()), 'Unpaired unedited archive'
    pd.testing.assert_frame_equal(actual[UNEDITED_MATCH], expected.loc[actual.index, UNEDITED_MATCH],
                                  check_exact=True, check_dtype=False)


def read_world(inputs, run, files, world):
    folder = Path('analysis') / run / f'w{world}'
    prefix = f'w{world}'

    def read(name):
        relative = f'{prefix}/{name}'
        if files is None:
            return inputs.read(folder / name, 'interrupted_member')
        return inputs.read(folder / name, 'member', files[relative])

    mix = json.loads(read('mix.json'))
    assert mix['identity']['world'] == world
    rows, edits = [], {}
    for policy in METHODS:
        record = json.loads(read(f'{policy}.json'))
        checkpoint = f'{policy}.pt'
        digest = record['checkpoint_sha256']
        if files is not None:
            assert files[f'{prefix}/{checkpoint}'] == digest
        inputs.read(folder / checkpoint, 'checkpoint', digest)
        edits[policy] = record['edit']
        assert sorted(row['inference'] for row in record['runs']) == sorted(READS)
        for row in record['runs']:
            assert row['policy'] == policy and row['arm'] == 'kblend'
            assert all(row[key] == value for key, value in mix['identity'].items())
            assert row['joint_adam_sha256'] == mix['joint_adam_sha256']
            assert row['planned_cues'] == record['edit']['planned'] and row['changed_cues'] == record['edit']['changed']
            rows.append(row)
    return rows, vote_plan(mix, edits)


def vote_plan(mix, edits):
    all_votes, success_votes = (np.asarray(mix[key]) for key in ('votes_all', 'votes_success'))
    assert all_votes.shape == success_votes.shape == (144, 4)
    assert all_votes.dtype.kind == success_votes.dtype.kind == 'i'
    assert ((0 <= success_votes) & (success_votes <= all_votes)).all()

    def plan(policy, votes):
        edit = edits[policy]
        cues, targets = edit['correction_cues'], edit['targets']
        assert len(cues) == len(set(cues)) == len(targets) == edit['planned'] == edit['correction_count']
        planned = dict(zip(cues, targets, strict=True))
        for cue, route in planned.items():
            assert 0 <= cue < 144 and 0 <= route < 4
            count = votes[cue, route]
            assert route == votes[cue].argmax() and count >= 3 and 2 * count > votes[cue].sum()
            assert edit['routes'][cue] == route
        return planned

    success = plan('success_equal', success_votes)
    counts = plan('all_equal', all_votes)
    filtered = {cue: route for cue, route in counts.items() if 3 * all_votes[cue, route] >= 2 * all_votes[cue].sum()}
    return dict(success_corrections=len(success), counts_corrections=len(counts), filtered_counts_corrections=len(filtered),
                counts_plan_equals_success=counts == success, filtered_counts_plan_equals_success=filtered == success)


def load_history(inputs, stage):
    dev = stage == 'development'
    run, original, worlds = ('q61next', 'q58recent', DEVELOPMENT) if dev else ('q62votes', 'q62recent', VALIDATION)
    sealed_worlds = worlds[len(INTERRUPTED):] if dev else worlds
    manifest = inputs.manifest(run, 'v5_qk_consolidate')
    settings = manifest['settings']
    assert tuple(sorted(settings['options']['worlds'])) == sealed_worlds
    assert (settings['options']['name'], settings['options']['archive']) == (run, original)
    assert set(settings['policies']) == set(METHODS) and settings['primary'] == ['success_equal', 'hard']
    binding = manifest['inputs']['analysis']
    path = Path('analysis') / original / 'manifest.json'
    assert (inputs.root / binding['path']).resolve() == (inputs.root / path).resolve()
    aggregate = inputs.manifest(original, 'v5_qk_aggregate', binding['sha256'])
    cfg = aggregate['config']
    assert tuple(sorted(cfg['worlds'])) == tuple(sorted(aggregate['worlds'])) == worlds
    assert (cfg['name'], cfg['source'], cfg['label'], cfg['operation'], cfg['init'], cfg['write'], cfg['feedback']) == (
        original, 'q58a' if dev else 'q62a', 'afree', 'train', 'identity', 'guard', 'recent')
    assert cfg['arms'] == ['kblend'] and settings['learning_rates'] == {key: cfg[key] for key in ('lr', 'gate_lr', 'v_lr')}
    assert (cfg['lr'], cfg['gate_lr'], cfg['v_lr']) == (.08, .036, .004)
    for filename, digest in binding['files'].items():
        assert aggregate['files'][filename] == digest
    original_runs = inputs.csv(original, aggregate, 'runs.csv')
    assert original_runs['arm'].eq('kblend').all()
    sealed = inputs.csv(run, manifest, 'runs.csv')
    sealed_rows = paired_worlds(sealed, sealed_worlds)
    if dev:
        live = Path('analysis/q61live')
        progress = [json.loads(line) for line in inputs.read(live / 'progress.jsonl', 'interrupted_progress').splitlines()]
        assert tuple(sorted(row['world'] for row in progress)) == INTERRUPTED
        assert all(row['status'] == 'complete' for row in progress)
        sources = {path.relative_to(inputs.root / live).as_posix()
                   for path in (inputs.root / live / 'src').rglob('*') if path.is_file()}
        expected = {name for name in manifest['files'] if name.startswith('src/')}
        assert sources == expected
        for name in sorted(sources):
            inputs.read(live / name, 'interrupted_source', manifest['files'][name])
    raw, copies, plans = [], [], []
    for world in worlds:
        interrupted = world in INTERRUPTED
        analysis_run = 'q61live' if interrupted else run
        evidence = 'interrupted_raw' if interrupted else 'sealed'
        rows, plan = read_world(inputs, analysis_run, None if interrupted else manifest['files'], world)
        (raw if interrupted else copies).extend(rows)
        plans.append(dict(world=world, analysis_run=analysis_run, evidence=evidence, **plan))
    by_file = paired_worlds(pd.DataFrame(copies), sealed_worlds)
    fields = list(dict.fromkeys([*START, *ENDPOINTS, *METRICS]))
    pd.testing.assert_frame_equal(sealed_rows[fields], by_file[fields], check_exact=True, check_dtype=False)
    blocks = [sealed.assign(analysis_run=run, evidence='sealed')]
    if dev:
        blocks.append(pd.DataFrame(raw).assign(analysis_run='q61live', evidence='interrupted_raw'))
    rows = paired_worlds(pd.concat(blocks, ignore_index=True), worlds)
    verify_unedited(rows, original_runs)
    return dict(**history_tables(rows, worlds), vote_plans=pd.DataFrame(plans))


def history_tables(rows, worlds, *, draws=DRAWS):
    n = len(worlds)
    rng = np.random.default_rng(SEED)
    samples = rng.integers(n, size=(draws, n))
    blocks = {(policy, read): rows.xs((policy, read), level=('policy', 'inference')).loc[list(worlds)]
              for policy in METHODS for read in READS}
    summary, pairs, matches = [], [], []
    for read in READS:
        original = blocks['unedited', read]['strict'].to_numpy(dtype=bool)
        success = blocks['success_equal', read]
        for policy, (label, _) in METHODS.items():
            block = blocks[policy, read]
            strict = block['strict'].to_numpy(dtype=bool)
            gained, lost = int((strict & ~original).sum()), int((original & ~strict).sum())
            assert int(strict.sum()) == int(original.sum()) + gained - lost
            summary.append(dict(policy=policy, method=label, inference=read, worlds=n, strict_passes=int(strict.sum()),
                                hits=int(block['hit'].sum()), gained_vs_original=gained, lost_vs_original=lost,
                                **{f'{metric}_mean': float(block[metric].mean()) for metric in METRICS}))
            if policy == 'success_equal':
                continue
            success_pass = success['strict'].to_numpy(dtype=bool)
            success_only, other_only = int((success_pass & ~strict).sum()), int((strict & ~success_pass).sum())
            delta = success[list(METRICS)].to_numpy(dtype=float) - block[list(METRICS)].to_numpy(dtype=float)
            for i, metric in enumerate(METRICS):
                scale = n if metric in ('strict', 'hit') else 1
                lower, upper = np.percentile(delta[samples, i].mean(axis=1) * scale, (2.5, 97.5))
                extra = dict(success_only=success_only, other_only=other_only,
                             mcnemar_p=confirm.mcnemar(success_only, other_only)) if metric == 'strict' else {}
                pairs.append(dict(policy='success_equal', reference=policy, inference=read, metric=metric,
                                  worlds=n, bootstrap_seed=SEED, bootstrap_draws=draws,
                                  unit='worlds' if scale == n and metric in ('strict', 'hit') else 'per_world',
                                  point=delta[:, i].mean() * scale, lower=lower, upper=upper, **extra))
        counts = blocks['all_equal', read]
        joint = success['joint_sha256'].eq(counts['joint_sha256'])
        final = success['final_sha256'].eq(counts['final_sha256'])
        matches.append(dict(inference=read, worlds=n, equal_joint=int(joint.sum()), equal_final=int(final.sum()),
                            equal_both=int((joint & final).sum())))
    return dict(worlds=rows.reset_index(), summary=pd.DataFrame(summary), paired=pd.DataFrame(pairs),
                checkpoint_matches=pd.DataFrame(matches))


def plot_history(tables, stage):
    dev = stage == 'development'
    rows = tables['summary'].set_index(['inference', 'policy']).loc['hard'].loc[list(METHODS)]
    matches = tables['checkpoint_matches'].set_index('inference').loc['hard']
    n, = rows['worlds'].unique()
    fig, (left, right) = mf.plt.subplots(1, 2, figsize=(15.5, 8.3), sharey=True)
    fig.subplots_adjust(left=.147, right=.95, bottom=.20, top=.775, wspace=.30)
    confirm.title(fig, '51   Route repair on development worlds' if dev else '52   Route repair on new worlds',
                  f'{"Q61 development" if dev else "Q62 prospective validation"}  /  {n} paired synthetic worlds  /  Top-1 inference')
    extent = max(3, int(rows[['gained_vs_original', 'lost_vs_original']].max().max()))
    for y, (policy, (_, color)) in enumerate(METHODS.items()):
        row = rows.loc[policy]
        if policy == 'success_equal':
            for ax in (left, right):
                ax.axhspan(y - .47, y + .47, color=mf.PALE, zorder=0)
        left.hlines(y, 0, n, color=mf.GRID, lw=3)
        left.hlines(y, 0, row.strict_passes, color=color, lw=3)
        left.plot(row.strict_passes, y, 'o', color=color, ms=8)
        left.text(n * 1.045, y, f'{row.strict_passes}/{n}', va='center', fontsize=16, weight='bold')
        for count, sign, offset, tone, marker in ((row.lost_vs_original, -1, -.16, mf.ORANGE, 's'),
                                                  (row.gained_vs_original, 1, .16, mf.TEAL, 'o')):
            pos, level = sign * count, y + offset
            right.hlines(level, 0, pos, color=tone, lw=2.5)
            right.plot(pos, level, marker=marker, color=tone, ms=7, zorder=3)
            right.annotate(str(count), (pos, level), xytext=(sign * 10, 0), textcoords='offset points',
                           ha='right' if sign < 0 else 'left', va='center', color=tone, fontsize=15)
    left.set(xlim=(-.025 * n, n * 1.28), xticks=np.linspace(0, n, 5), yticks=range(len(METHODS)),
             yticklabels=rows['method'], ylim=(len(METHODS) - .45, -.55))
    right.set(xlim=(-1.32 * extent, 1.32 * extent), xticks=(-extent, 0, extent), ylim=left.get_ylim())
    right.set_xticklabels((str(extent), '0', str(extent)))
    right.axvline(0, color=mf.SLATE, lw=1)
    for ax, label in ((left, 'Strict passes'), (right, 'Passes lost and gained vs. original')):
        ax.set_title(label, loc='left', fontsize=18, weight='bold', pad=13)
        mf.style_axis(ax)
        ax.tick_params(labelsize=15)
    right.tick_params(labelleft=False)
    right.set_xlabel('Lost                                 Gained', fontsize=15, labelpad=11)
    provenance = 'Development includes six completed worlds from an interrupted run.' if dev else 'Validation uses the fixed methods on independent worlds.'
    confirm.footnote(fig, f'Success and Counts match both checkpoint hashes in {matches.equal_both}/{n} worlds.\n{provenance}')
    return fig


def frequency_estimates(frame):
    keys = ['policy', 'reference', 'bucket', 'metric']
    comparisons = [(policy, reference) for policy in FFN_METHODS for reference in ('native', policy + '_placebo')]
    grid = pd.MultiIndex.from_tuples([(a, b, bucket, metric) for a, b in comparisons
                                      for bucket in BUCKETS for metric in FFN_METRICS], names=keys)
    rows = frame.loc[pd.MultiIndex.from_frame(frame[keys]).isin(grid)].set_index(keys, verify_integrity=True)
    assert rows.index.sort_values().equals(grid.sort_values()), 'Incomplete FFN comparisons'
    rows = rows.loc[grid].reset_index()
    assert rows[['scope', 'reference_scope']].eq('anchor').all().all()
    assert rows['n_models'].eq(4).all() and rows['n_models_negative'].isin(range(5)).all()
    counts = rows.groupby('bucket')['n']
    assert counts.nunique().eq(1).all() and rows['n'].mod(1).eq(0).all() and rows['n'].ge(0).all()
    n = counts.first()
    assert n['all'] == 512 * 256 == n['common'] + n['tail']
    assert n['tail'] == n['tail_first'] + n['tail_seen'] and n['tail_seen'] == n['tail_linked'] + n['tail_separate']
    supported = rows['n'].gt(0)
    assert np.isfinite(rows.loc[supported, ['point', 'lower', 'upper']]).all().all()
    assert rows.loc[supported, 'lower'].le(rows.loc[supported, 'upper']).all()
    assert rows.loc[~supported, ['point', 'lower', 'upper']].isna().all().all()
    parts = rows.loc[supported].pivot(index=keys[:-1], columns='metric', values='point')
    np.testing.assert_allclose(parts['nll'], parts['group_nll'] + parts['within_nll'], atol=1e-10, rtol=0,
                               err_msg='NLL components must add within each comparison and bucket')
    plotted = rows['reference'].eq('native') & pd.MultiIndex.from_frame(rows[['bucket', 'metric']]).isin(
        [key for _, panel in FFN_PANELS for key in panel])
    assert rows.loc[plotted, 'n'].gt(0).all()
    # Accuracy stays a proportion difference in the evidence table.
    losses = rows['metric'].ne('within_acc')
    return rows.assign(plotted=plotted, **{f'{field}_millinats': 1_000 * rows[field].where(losses)
                                         for field in ('point', 'lower', 'upper')})


def plot_frequency(estimates):
    rows = estimates.loc[estimates['plotted']].set_index(['bucket', 'metric', 'policy'])
    fig, axes = mf.plt.subplots(1, 2, figsize=(15.5, 8.3))
    fig.subplots_adjust(left=.17, right=.96, bottom=.22, top=.73, wspace=.57)
    confirm.title(fig, '53   Where does FFN pair selection change tail loss?',
                  'F09  /  Four frozen models  /  512 test segments  /  Differences vs. native')
    handles = [mf.Line2D([], [], color=color, marker=marker, label=label, lw=2)
               for label, color, marker in FFN_METHODS.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.052, .857), ncol=2, frameon=False, fontsize=16)
    for ax, (title, groups) in zip(axes, FFN_PANELS, strict=True):
        labels, plotted = [], []
        for y, ((bucket, metric), label) in enumerate(groups.items()):
            group = rows.loc[(bucket, metric), :]
            n, = group['n'].unique()
            labels.append(label if bucket == 'tail' else f'{label}\nn = {n:,}')
            plotted.append(group)
            if y % 2 == 0:
                ax.axhspan(y - .47, y + .47, color=mf.PALE, zorder=0)
            for (policy, (_, color, marker)), offset in zip(FFN_METHODS.items(), (-.18, .18), strict=True):
                row = group.loc[policy]
                mf.whisker(ax, y + offset, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
        shown = pd.concat(plotted)
        low = min(0., shown[['lower_millinats', 'point_millinats']].min().min())
        high = max(0., shown[['upper_millinats', 'point_millinats']].max().max())
        pad = .12 * (high - low) if high > low else 1.
        ax.set(xlim=(low - pad, high + pad), yticks=range(len(groups)), yticklabels=labels,
               ylim=(len(groups) - .43, -.57))
        ax.set_xlabel('Loss difference (millinats)', fontsize=15, labelpad=12)
        ax.set_title(title, loc='left', fontsize=18, weight='bold', pad=13)
        ax.axvline(0, color=mf.SLATE, lw=1.1)
        ax.xaxis.set_major_locator(mf.MaxNLocator(4))
        mf.style_axis(ax)
        ax.tick_params(labelsize=15)
    confirm.footnote(fig, 'Negative values favor the selected pair. Whiskers show paired 95% document intervals.\n'
                          'Peer choice is a diagnostic. Panels use separate horizontal scales.')
    return fig


def render(root, out, only):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the execution root'
    inputs = SealedInputs(root)
    for source in (__file__, confirm.__file__):
        inputs.read(Path(source).resolve(), 'plot_source')
    with mf.plt.rc_context({'font.family': 'sans-serif', 'font.size': 15}):
        if only == 'ffn':
            manifest = inputs.manifest('f09resume', 'v5_ffn_mass')
            lo, hi = manifest['settings']['split_range']
            assert manifest['settings']['split'] == 'test' and hi - lo == 512 and len(manifest['sources']) == 4
            assert manifest['settings']['metrics'] == list(FFN_METRICS)
            frame = inputs.csv('f09resume', manifest, 'paired.csv')
            tables = dict(estimates=frequency_estimates(frame))
            stem, fig = '53_frequency', plot_frequency(tables['estimates'])
        else:
            tables = load_history(inputs, only)
            stem = '51_history' if only == 'development' else '52_validation'
            fig = plot_history(tables, only)
        out.mkdir(parents=True, exist_ok=True)
        export_one(inputs, out, stem, fig, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only', choices=('development', 'validation', 'ffn'), required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
