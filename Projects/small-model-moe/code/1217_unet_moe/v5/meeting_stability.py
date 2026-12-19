"""Recount Q62 learning stability and chart audited F11 partner contrasts."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import meeting_confirm as confirm
from meeting_evidence import SealedInputs
import meeting_figures as mf
import meeting_history as history
import qk_report as report


WORLDS = history.VALIDATION
MIX = report.MIX_GRID
REVIEW = tuple(step - report.WARM for step in report.REVIEW_GRID)
SCHEDULE = (0, *MIX, *REVIEW)
LIMIT = MIX[-1]
SEED, DRAWS = 121865, 20_000
CONTROLS = ('shared', 'tiedEqual', 'afree', 'safe')
METHODS = (*CONTROLS, 'base', 'recent', 'repair')
PLOT = {
    'shared': ('Shared', mf.DARK, ':'), 'afree': ('Four reads', mf.BLUE, '--'),
    'base': ('Single read', mf.SLATE, '-.'), 'recent': ('+ feedback', mf.ORANGE, '-'),
    'repair': ('+ repair', mf.TEAL, '-'),
}
IDENTITY = ['stream_sha256', 'warm_sha256']
SCORE_FIELDS = ['step', 'tokens', 'panel', 'e', 'n', 'accuracy', 'risk']
DEFINITIONS = {
    'hit': 'First streak of three scheduled mixed checks passing all rare functions, with common protection intact from warm through confirmation.',
    'strict': 'Original hit, warm qualification, common protection through all mix and review checks, and rare passes at joint and final.',
    'stable_first': 'Strict and all three rare functions pass from the first confirming check, inclusive, through every later mix and review check.',
    'stable_mid': 'Strict and all three rare functions pass every mixed check from 192 through 384 inclusive.',
    'stable_last3': 'Strict and all three rare functions pass mixed checks 360, 372 and 384.',
    'terminal_mix': 'Warm qualified, common protected throughout mix, and the final uninterrupted mixed rare-pass streak has at least three checks.',
    'terminal_review': 'Terminal mix pass plus common protection and all three rare functions passing every review check.',
    'restricted_k': 'First confirming mixed update, capped at 384 for misses.',
    'terminal_mix_k': 'Third check of the terminal mixed pass streak, capped at 384 for misses.',
    'terminal_review_k': 'Third check of the terminal mixed pass streak when review also passes, capped at 384 for misses.',
}
PARTNERS = {'native': 'Native Top-2', 'uniform': 'Uniform swap', 'rank3': 'Always rank 3',
            'recent': 'Most recent match', 'suffix': 'Longest suffix match'}
SITES = {'X_tuned': 26528, 'H_tuned': 25427}


def recount(frame):
    """Use the original screen on its scheduled old-seen checks only."""
    steps = [report.WARM + k for k in SCHEDULE]
    keep = frame['panel'].eq('old_seen') & frame['step'].isin(steps)
    grid = pd.MultiIndex.from_product([steps, range(4)], names=['step', 'e'])
    rows = frame.loc[keep].set_index(['step', 'e'], verify_integrity=True)
    assert rows.index.sort_values().equals(grid), 'Incomplete scheduled old-seen checks'
    rows = rows.loc[grid].reset_index()
    assert rows['n'].eq(report.EVAL_ROWS).all()
    assert rows['tokens'].eq(rows['step'] * report.BATCH).all()
    assert np.isfinite(rows[['accuracy', 'risk']].to_numpy()).all()
    points = {(row.step, 'old_seen', row.e): dict(accuracy=row.accuracy, risk=row.risk)
              for row in rows.itertuples(index=False)}
    original = report.thresholds(points)
    rare = rows.loc[rows['e'].ne(0)]
    passing = (rare['accuracy'].ge(report.TAIL_ACC) & rare['risk'].le(report.TAIL_R))
    rare_ok = passing.groupby(rare['step'] - report.WARM).all()
    strict = bool(rare_ok[LIMIT] and all(original[k] for k in
                  ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok')))
    confirmed = original['confirm_k']
    mix = rare_ok.loc[list(MIX)].to_numpy()
    failures = np.flatnonzero(~mix)
    last_start = int(failures[-1] + 1) if failures.size else 0
    terminal = bool(original['gate_mix'] and len(MIX) - last_start >= report.STREAK)
    through_review = bool(terminal and original['gate_post'] and rare_ok.loc[list(REVIEW)].all())
    terminal_k = MIX[last_start + report.STREAK - 1] if terminal else LIMIT
    outcome = dict(**original, strict=strict,
                   stable_first=bool(strict and rare_ok.loc[confirmed:].all()),
                   stable_mid=bool(strict and rare_ok.loc[192:LIMIT].all()),
                   stable_last3=bool(strict and rare_ok.loc[[360, 372, 384]].all()),
                   terminal_mix=terminal, terminal_mix_k=terminal_k,
                   terminal_review=through_review, terminal_review_k=terminal_k if through_review else LIMIT)
    return outcome, rows


def check_saved(outcome, saved, *, strict_saved):
    for key in ('hit', 'restricted_k', 'first_k', 'confirm_k', 'warm_ok', 'gate_mix', 'gate_post', 'tail_post_ok'):
        actual, expected = outcome[key], saved[key]
        assert (pd.isna(expected) if actual is None else actual == expected), (key, actual, expected)
    if strict_saved:
        assert outcome['strict'] == saved['strict']


def same_timing(recent, repair):
    fields = ['world', 'hit', 'first_k', 'confirm_k', 'restricted_k']
    pd.testing.assert_frame_equal(recent[fields], repair[fields], check_exact=True)


def member(inputs, folder, manifest, name):
    return inputs.read(folder / name, 'member', manifest['files'][name])


def check_path(inputs, binding, path):
    assert (inputs.root / binding['path']).resolve() == (inputs.root / path).resolve()


def load_stability(inputs):
    raw_dir, report_dir = Path('v5/q62a'), Path('v5_reports/p62a')
    report_manifest = json.loads(inputs.read(report_dir / 'manifest.json', 'manifest'))
    assert report_manifest['kind'] == 'v5_qk_report' and set(report_manifest['sources']) == {'q62a'}
    origin = report_manifest['sources']['q62a']
    raw_path = raw_dir / 'manifest.json'
    assert (inputs.root / origin['manifest']).resolve() == (inputs.root / raw_path).resolve()
    raw = json.loads(inputs.read(raw_path, 'manifest', origin['sha256']))
    assert raw['kind'] == 'v5_qk_run' and origin['asset'] == raw['id']
    assert raw['old_seen_steps'] == list(report.OLD_STEPS) and raw['other_panel_steps'] == list(report.BOUNDARIES)
    saved_controls = pd.read_csv(BytesIO(member(inputs, report_dir, report_manifest, 'runs.csv')),
                                 float_precision='round_trip')
    saved_controls = saved_controls.loc[saved_controls['label'].isin(CONTROLS)].set_index(
        ['world', 'label'], verify_integrity=True)
    raw_records = {(row['world'], row['label']): row for row in raw['records'] if row['label'] in CONTROLS}
    assert set(raw_records) == set(saved_controls.index) == {(w, m) for w in WORLDS for m in CONTROLS}

    votes = inputs.manifest('q62votes', 'v5_qk_consolidate')
    opts = votes['settings']['options']
    assert (opts['name'], opts['archive'], tuple(sorted(opts['worlds']))) == ('q62votes', 'q62recent', WORLDS)
    assert votes['settings']['primary'] == ['success_equal', 'hard']
    binding = votes['inputs']['analysis']
    check_path(inputs, binding, Path('analysis/q62recent/manifest.json'))
    recent = inputs.manifest('q62recent', 'v5_qk_aggregate', binding['sha256'])
    assert all(recent['files'][key] == sha for key, sha in binding['files'].items())
    base = inputs.manifest('q62base', 'v5_qk_aggregate')
    for tag, manifest in (('q62base', base), ('q62recent', recent)):
        cfg = manifest['config']
        assert (cfg['name'], cfg['source'], cfg['label'], cfg['operation'], cfg['init'], cfg['write']) == (
            tag, 'q62a', 'afree', 'train', 'identity', 'guard')
        assert cfg['arms'] == ['kblend'] and tuple(sorted(cfg['worlds'])) == tuple(sorted(manifest['worlds'])) == WORLDS
        assert ('feedback' not in cfg if tag == 'q62base' else cfg['feedback'] == 'recent')
        source = manifest['inputs']['source']
        check_path(inputs, source, raw_path)
        assert source['sha256'] == origin['sha256']
        assert all(raw['files'][key] == sha for key, sha in source['files'].items())
    assert base['inputs']['dataset']['sha256'] == recent['inputs']['dataset']['sha256'] == raw['data_manifest_sha256']
    assert all(base['config'][k] == recent['config'][k] == votes['settings']['learning_rates'][k]
               for k in ('lr', 'gate_lr', 'v_lr'))

    vote_runs = inputs.csv('q62votes', votes, 'runs.csv')
    recent_runs = inputs.csv('q62recent', recent, 'runs.csv')
    vote_rows = history.paired_worlds(vote_runs, WORLDS)
    history.verify_unedited(vote_rows, recent_runs)
    base_runs = inputs.csv('q62base', base, 'runs.csv')
    vote_curves = inputs.csv('q62votes', votes, 'curves.csv')
    recent_curves = inputs.csv('q62recent', recent, 'curves.csv')
    base_curves = inputs.csv('q62base', base, 'curves.csv')

    def hard(frame):
        return frame.loc[frame['arm'].eq('kblend') & frame['inference'].eq('hard')]

    def curve_block(frame):
        return hard(frame).set_index(['world', 'step', 'panel', 'e'], verify_integrity=True).sort_index()

    unedited = vote_curves.loc[vote_curves['policy'].eq('unedited')]
    pd.testing.assert_frame_equal(curve_block(unedited)[['tokens', 'n', 'accuracy', 'risk', *IDENTITY]],
                                  curve_block(recent_curves)[['tokens', 'n', 'accuracy', 'risk', *IDENTITY]],
                                  check_exact=True)
    side = {
        'base': (hard(base_runs), hard(base_curves), 'q62base'),
        'recent': (hard(vote_runs.loc[vote_runs['policy'].eq('unedited')]), hard(unedited), 'q62votes'),
        'repair': (hard(vote_runs.loc[vote_runs['policy'].eq('success_equal')]),
                   hard(vote_curves.loc[vote_curves['policy'].eq('success_equal')]), 'q62votes'),
    }
    rows, checks = [], []
    prior_by_world = {}

    def add(world, method, path, curve, saved, strict_saved, stream, warm):
        outcome, metrics = recount(curve)
        check_saved(outcome, saved, strict_saved=strict_saved)
        rows.append(dict(world=world, method=method, source=path, stream_sha256=stream, warm_sha256=warm, **outcome))
        checks.append(metrics.assign(world=world, method=method, source=path))

    for world in WORLDS:
        for label in CONTROLS:
            saved = saved_controls.loc[world, label]
            record = raw_records[world, label]
            assert saved['source'] == 'q62a' and record['dir'] == f'w{world}_{label}'
            assert saved['stream'] == record['stream_sha256'] and saved['warm_sha'] == record['warm_sha256']
            if label == 'afree':
                arm_cfg = json.loads(member(inputs, raw_dir, raw, f'train/{record["dir"]}/config.json'))
                assert (arm_cfg['world'], arm_cfg['arm']['label']) == (world, label)
                assert arm_cfg['stream_sha256'] == record['stream_sha256']
                assert arm_cfg['warm_sha256'] == record['warm_sha256']
                prior_sha = arm_cfg['prior_checkpoint_sha256']
                assert raw['files'][arm_cfg['prior_checkpoint']] == prior_sha, world
                prior_by_world[world] = prior_sha
            name = f'train/{record["dir"]}/metrics.csv'
            curve = pd.read_csv(BytesIO(member(inputs, raw_dir, raw, name)), float_precision='round_trip')
            add(world, label, (raw_dir / name).as_posix(), curve, saved, False, saved['stream'], saved['warm_sha'])
    for method, (saved, curves, tag) in side.items():
        saved = saved.set_index('world', verify_integrity=True)
        assert tuple(sorted(saved.index)) == tuple(sorted(curves['world'].unique())) == WORLDS
        for world, block in curves.groupby('world', sort=True):
            row = saved.loc[world]
            for field in (*IDENTITY, 'data_sha256', 'prior_sha256'):
                assert block[field].eq(row[field]).all(), (method, world, field)
            assert row['source'] == 'q62a' and row['label'] == 'afree'
            assert row['prior_sha256'] == prior_by_world[world], (method, world)
            add(world, method, f'analysis/{tag}/curves.csv', block, row, True,
                row['stream_sha256'], row['warm_sha256'])
    worlds = pd.DataFrame(rows)
    assert worlds.groupby('world')[IDENTITY].nunique().eq(1).all().all()
    paired_side = {method: saved.set_index('world').loc[list(WORLDS)] for method, (saved, _, _) in side.items()}
    for method in ('base', 'repair'):
        fields = [*IDENTITY, 'data_sha256', 'prior_sha256', 'fork_sha256']
        pd.testing.assert_frame_equal(paired_side[method][fields], paired_side['recent'][fields], check_exact=True)
    return dict(**stability_tables(worlds), checks=pd.concat(checks, ignore_index=True))


def stability_tables(frame, worlds=WORLDS, *, draws=DRAWS):
    grid = pd.MultiIndex.from_product((METHODS, worlds), names=['method', 'world'])
    indexed = frame.set_index(['method', 'world'], verify_integrity=True)
    assert indexed.index.sort_values().equals(grid.sort_values())
    blocks = {method: indexed.loc[method].loc[list(worlds)].reset_index() for method in METHODS}
    same_timing(blocks['recent'], blocks['repair'])
    n = len(worlds)
    summary, paired, timing = [], [], []
    samples = np.random.default_rng(SEED).integers(n, size=(draws, n))
    for method, block in blocks.items():
        for metric, definition in DEFINITIONS.items():
            values = block[metric]
            rate = not metric.endswith('_k')
            scale = 100 if rate else 1
            summary.append(dict(method=method, metric=metric, n=n, mean=scale * values.mean(),
                                count=int(values.sum()) if rate else None, unit='percent' if rate else 'updates',
                                definition=definition))
            if method not in ('recent', 'base', 'afree', 'shared'):
                continue
            delta = blocks['repair'][metric].to_numpy(dtype=float) - values.to_numpy(dtype=float)
            positive, negative = int((delta > 0).sum()), int((delta < 0).sum())
            lower, upper = np.percentile(scale * delta[samples].mean(axis=1), [2.5, 97.5])
            paired.append(dict(policy='repair', reference=method, metric=metric, n=n,
                               point=scale * delta.mean(), lower=lower, upper=upper,
                               repaired_higher=positive, repaired_lower=negative, ties=n - positive - negative,
                               exact_sign_p=confirm.mcnemar(positive, negative), seed=SEED, draws=draws,
                               unit='percentage points' if rate else 'updates', definition=definition))
        for k in (0, *MIX):
            ever = int((block['hit'] & block['confirm_k'].le(k)).sum())
            timing.append(dict(method=method, mix_updates=k, global_step=report.WARM + k,
                               n=n, ever_confirmed=ever, percent=100 * ever / n))
    return dict(worlds=indexed.loc[grid].reset_index(), summary=pd.DataFrame(summary),
                paired=pd.DataFrame(paired), timing=pd.DataFrame(timing))


def plot_stability(tables):
    fig, (left, right) = mf.plt.subplots(1, 2, figsize=(15.5, 8.3))
    fig.subplots_adjust(left=.09, right=.955, bottom=.19, top=.72, wspace=.52)
    n, = tables['timing']['n'].unique()
    confirm.title(fig, '56   First confirmation and stable learning', f'Q62 / {n} paired synthetic worlds / Native hard read')
    for method, (label, color, style) in list(PLOT.items())[:-1]:
        rows = tables['timing'].loc[tables['timing']['method'].eq(method)]
        left.step(rows['mix_updates'], rows['percent'], where='post', label=label, color=color, ls=style, lw=2.5)
    left.legend(loc='lower right', fontsize=15, frameon=False)
    left.set(xlim=(0, LIMIT), ylim=(0, 102), xticks=(0, 96, 192, 288, 384),
             xlabel='Mixed updates since warm-up', ylabel='Worlds ever confirmed (%)')
    counts = tables['summary'].set_index(['method', 'metric'])['count']
    for y, (method, (label, _, _)) in enumerate(PLOT.items()):
        strict = int(counts.loc[method, 'strict'])
        stable = int(counts.loc[method, 'stable_mid'])
        right.hlines(y, 0, n, color=mf.GRID, lw=1.2)
        for value, offset, color, marker in ((strict, -.19, mf.BLUE, 'o'), (stable, .19, mf.TEAL, 'D')):
            right.plot(value, y + offset, marker=marker, color=color, ms=7)
            right.annotate(str(value), (value, y + offset), xytext=(9, 0), textcoords='offset points',
                           va='center', fontsize=15, color=color)
    right.set(yticks=range(len(PLOT)), yticklabels=[v[0] for v in PLOT.values()],
              ylim=(len(PLOT) - .45, -.55), xlim=(-5, n + 24), xticks=np.linspace(0, n, 5),
              xlabel='Number of worlds')
    handles = [mf.Line2D([], [], marker=marker, color=color, ls='none', label=label)
               for marker, color, label in (('o', mf.BLUE, 'Strict'), ('D', mf.TEAL, 'Strict + mid-mix stability'))]
    right.legend(handles=handles, loc='lower left', bbox_to_anchor=(-.03, 1.10), frameon=False, fontsize=15)
    for ax, title in ((left, 'First confirmation'), (right, 'Strict and stable counts')):
        ax.set_title(title, fontsize=18, weight='bold', loc='left', pad=12)
        mf.style_axis(ax)
        ax.tick_params(labelsize=15)
    confirm.footnote(fig, 'Feedback and repair share the first-confirmation curve.\nMid-mix stability checks every scheduled point from updates 192 to 384 retrospectively.')
    return fig


def partner_estimates(paired, pooled, audit):
    n = 524288
    assert audit['full_test_model_positions'] == n and audit['same_sites'] == SITES
    assert audit['models_verified'] == 4 and audit['document_sum_files_with_discrepancies'] == 0
    assert audit['paired_rows_verified'] == len(paired)
    rows = []
    for anchor, sites in SITES.items():
        def panel(frame):
            keep = (frame['anchor'].eq(anchor) & frame['scope'].eq('same')
                    & frame['population'].eq('full_test') & frame['bucket'].eq('all'))
            return frame.loc[keep]
        means = panel(pooled).set_index('policy', verify_integrity=True).loc[['f10', *PARTNERS]]
        assert means['run'].eq('pooled').all() and means['n'].eq(n).all()
        assert means['n_models'].eq(4).all() and means['n_sites'].eq(sites).all()
        contrasts = panel(paired)
        contrasts = contrasts.loc[contrasts['metric'].eq('nll') & contrasts['policy'].eq('f10')]
        contrasts = contrasts.set_index('reference', verify_integrity=True).loc[list(PARTNERS)].reset_index()
        assert contrasts['n'].eq(n).all() and contrasts['n_models'].eq(4).all()
        assert contrasts['draws'].eq(4096).all() and contrasts['valid_draws'].eq(4096).all()
        values = contrasts[['point', 'lower', 'upper']]
        assert np.isfinite(values.to_numpy()).all() and values['lower'].le(values['upper']).all()
        np.testing.assert_allclose(values['point'], means.loc['f10', 'nll'] - means.loc[list(PARTNERS), 'nll'],
                                   atol=1e-12, rtol=1e-12)
        rows.append(contrasts.assign(n_sites=sites, comparison=contrasts['reference'].map(PARTNERS)))
    return mf.intervals_in_millinats(pd.concat(rows, ignore_index=True))


def plot_partner(estimates):
    fig, axes = mf.plt.subplots(1, 2, figsize=(15.5, 8.3), sharey=True, sharex=True)
    fig.subplots_adjust(left=.215, right=.96, bottom=.20, top=.75, wspace=.23)
    confirm.title(fig, '57   Which partner works at the same swap positions?',
                  'F11 / Four frozen models / 524,288 model-token predictions per panel')
    lo = min(0., estimates[['point_millinats', 'lower_millinats']].min().min())
    hi = max(0., estimates[['point_millinats', 'upper_millinats']].max().max())
    pad = .12 * (hi - lo) if hi > lo else 1.
    for ax, (anchor, sites), label in zip(axes, SITES.items(), ('FFN input match', 'Hidden state match'), strict=True):
        panel = estimates.loc[estimates['anchor'].eq(anchor)].set_index('reference').loc[list(PARTNERS)]
        for y, row in enumerate(panel.itertuples()):
            if y % 2 == 0:
                ax.axhspan(y - .46, y + .46, color=mf.PALE, zorder=0)
            mf.whisker(ax, y, row.point_millinats, row.lower_millinats, row.upper_millinats, mf.TEAL, 'o')
        ax.set(yticks=range(len(PARTNERS)), yticklabels=list(PARTNERS.values()),
               ylim=(len(PARTNERS) - .45, -.55), xlim=(lo - pad, hi + pad),
               xlabel='F10 minus alternative (millinats)')
        ax.set_title(f'{label}\n{sites:,} swap positions', loc='left', fontsize=18, weight='bold', pad=12)
        ax.axvline(0, color=mf.SLATE, lw=1)
        ax.xaxis.set_major_locator(mf.MaxNLocator(4))
        mf.style_axis(ax)
        ax.tick_params(labelsize=15)
    confirm.footnote(fig, 'Negative values favor the F10 partner. Native keeps the original pair.\nWhiskers show 95% paired document intervals across the four fixed models.')
    return fig


def render(root, out, only):
    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the execution root'
    inputs = SealedInputs(root)
    script = Path(__file__).resolve()
    script_bytes = inputs.read(script, 'plot_source')
    for module in (confirm, mf, history, report):
        inputs.read(Path(module.__file__).resolve(), 'plot_source')
    with mf.plt.rc_context({'font.size': 15}):
        if only == 'stability':
            tables = load_stability(inputs)
            fig, stem = plot_stability(tables), '56_stability'
        else:
            tag = 'f11audit'
            manifest = inputs.manifest(tag, 'v5_ffn_same_recount')
            source = manifest['source']
            check_path(inputs, source, Path('analysis/f11dev/manifest.json'))
            frozen = inputs.manifest('f11dev', 'v5_ffn_same', source['sha256'])
            assert manifest['sources'] == frozen['sources'] and len(manifest['sources']) == 4
            assert manifest['files']['paired.csv'] == frozen['files']['paired.csv']
            assert frozen['settings']['bootstrap']['draws'] == 4096
            audit = json.loads(member(inputs, Path('analysis') / tag, manifest, 'diagnostics.json'))
            estimates = partner_estimates(inputs.csv(tag, manifest, 'paired.csv'),
                                          inputs.csv(tag, manifest, 'pooled.csv'), audit)
            tables = dict(estimates=estimates)
            fig, stem = plot_partner(estimates), '57_partner'
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp)
            mf.export(fig, stage, stem, **tables, hashes=pd.DataFrame(inputs.hashes))
            (stage / f'{stem}_source.py').write_bytes(script_bytes)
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
    parser.add_argument('--only', choices=('stability', 'partner'), default='stability')
    args = parser.parse_args(argv)
    render(args.root, args.out, args.only)


if __name__ == '__main__':
    main()
