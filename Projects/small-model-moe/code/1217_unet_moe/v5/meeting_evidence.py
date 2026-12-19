"""Recount sealed real-language losses and render learning curves and margins."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


DEFAULT = dict(
    held_run='v13heldrep', cost_run='v13cost',
    learning_stem='31_learning', learning_title='31   Learning to retrieve old evidence',
    margins_stem='32_margins', margins_title='32   A single gate cannot fix every pairing',
    curves=(('s5', 'Shared QK'), ('jls5', 'Linear'), ('lx0s7', 'Context'), ('pqs7', 'Query gate')),
    margins=(('lx0s7', 'jfs7', 'Context vs. gains'), ('lx0s7', 'jls5', 'Context vs. linear'),
             ('phs7', 'lx0s7', 'Half vs. context'), ('pqs7', 'lx0s7', 'Query gate vs. context'),
             ('oqs7', 'lx0s7', 'After softmax vs. context'), ('pqs7', 'pgs7', 'Query gate vs. global')),
)
PANELS = {'all': 'Overall', 'common': 'High frequency', 'tail': 'Low frequency',
          'tail_first': 'First occurrence', 'tail_linked': 'Repeated pair', 'tail_separate': 'New pairing'}
BUCKETS = ('all', 'common', 'tail', 'tail_first', 'tail_seen', 'tail_linked', 'tail_separate')
MARGIN_BUCKETS = ('all', 'tail', 'tail_separate')
KEYS = ['arm', 'step', 'bucket']
PAIR_KEYS = ['arm', 'base', 'stage', 'bucket']
SPAN, ATOL = 256, 1e-10
TABLES = {'learning': ('curves', 'models', 'milestones', 'cost', 'hashes'), 'margins': ('estimates', 'hashes')}


def check_spec(spec):
    for key in ('held_run', 'cost_run', 'learning_stem', 'margins_stem'):
        assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', spec[key]), key
    assert spec['learning_stem'] != spec['margins_stem']
    arms = [arm for arm, _ in spec['curves']]
    pairs = [(arm, base) for arm, base, _ in spec['margins']]
    assert arms and len(arms) == len(set(arms)) and 'native' not in arms
    assert pairs and len(pairs) == len(set(pairs))
    assert all(arm != base and 'native' not in (arm, base) for arm, base in pairs)


class SealedInputs:
    def __init__(self, root):
        self.root = root
        self.hashes = []

    def read(self, path, kind, expected=None):
        raw = (self.root / path).read_bytes()
        digest = sha256(raw).hexdigest()
        if expected is not None:
            assert digest == expected, f'SHA-256 mismatch: {path}'
        self.hashes.append(dict(kind=kind, file=path.as_posix(), sha256=digest))
        return raw

    def manifest(self, run, kind, expected=None):
        path = Path('analysis') / run / 'manifest.json'
        manifest = json.loads(self.read(path, 'manifest', expected))
        assert manifest['kind'] == kind, run
        return manifest

    def csv(self, run, manifest, name):
        path = Path('analysis') / run / name
        return pd.read_csv(BytesIO(self.read(path, 'member', manifest['files'][name])), float_precision='round_trip')


def source_design(inputs, held, cost):
    sources = held['sources']
    assert sources == cost['runs'] and len(sources) == 4, 'Cohort mismatch'
    assert len({row['fingerprint'] for row in sources.values()}) == 4
    lms = {}
    for run, binding in sources.items():
        assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run)
        expected = inputs.root / 'analysis' / run / 'manifest.json'
        assert (inputs.root / binding['path']).resolve() == expected.resolve(), run
        source = inputs.manifest(run, 'v5_v06_natural_continuation', binding['sha256'])
        assert source['references']['base_fingerprint'] == binding['fingerprint'], run
        assert source['config']['lm'] == binding['lm'], run
        design = {key: value for key, value in source['config'].items() if key != 'lm'}
        if lms:
            assert design == first, run
        else:
            first = design
        lms[run] = binding['lm']
    return first, lms


def close(actual, expected, *, name):
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, equal_nan=True, err_msg=name)


def curve_grid(arms, steps):
    return pd.MultiIndex.from_product((arms, steps, BUCKETS), names=KEYS)


def recount(models, archived, lms, arms, steps):
    """Average fixed-model loss sums and divide by the shared bucket count."""
    grid = curve_grid(arms, steps)
    assert set(models['model']) == set(lms), 'Unexpected model cohort'
    indexed = models.set_index(['model', *KEYS], verify_integrity=True)
    totals, natives = [], []
    for model, lm in lms.items():
        block = indexed.loc[model]
        assert len(block) == len(grid), model
        block = block.loc[grid]
        assert block['lm'].eq(lm).all(), model
        reference = block.xs((arms[0], 0), level=('arm', 'step'))
        buckets = grid.get_level_values('bucket')
        n = reference['n'].reindex(buckets).to_numpy()
        docs = reference['documents'].reindex(buckets).to_numpy()
        assert np.array_equal(block['n'], n) and np.array_equal(block['documents'], docs), f'{model} bucket counts'
        assert np.isfinite(block['top1_nll_sum']).all() and block['top1_nll_sum'].ge(0).all()
        assert block.loc[block['n'].eq(0), 'top1_nll_sum'].eq(0).all()
        denom = block['n'].where(block['n'].gt(0))
        mean = block['top1_nll_sum'] / denom
        close(block['top1_nll'], mean, name=f'{model} top1_nll')
        frozen = reference['native_nll'].reindex(buckets).to_numpy()
        np.testing.assert_array_equal(block['native_nll'].to_numpy(), frozen, err_msg=f'{model} native_nll')
        close(block['top1_minus_native_nll'], mean - frozen, name=f'{model} top1_minus_native_nll')
        totals.append(block['top1_nll_sum'].to_numpy())
        natives.append(frozen)
        if len(totals) == 1:
            shared_n, shared_docs, shared_inputs = n, docs, block['inputs'].to_numpy()
        else:
            assert np.array_equal(n, shared_n) and np.array_equal(docs, shared_docs), 'Unpaired bucket counts'
            assert np.array_equal(block['inputs'], shared_inputs), 'Unpaired training input counts'
    counts = dict(zip(BUCKETS, shared_n[:len(BUCKETS)], strict=True))
    for parent, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                                ('tail_seen', 'tail_linked', 'tail_separate')):
        assert counts[parent] == counts[left] + counts[right], parent
    rows = archived.set_index(KEYS, verify_integrity=True)
    assert len(rows) == len(grid)
    rows = rows.loc[grid].copy()
    assert rows[['model', 'lm']].eq('pooled').all().all()
    for key, expected in (('n', shared_n), ('documents', shared_docs), ('inputs', shared_inputs), ('n_models', len(lms))):
        assert rows[key].eq(expected).all(), key
    mean_sum = np.mean(totals, axis=0)
    frozen = np.mean(natives, axis=0)
    mean = mean_sum / np.where(shared_n > 0, shared_n, np.nan)
    for key, expected in (('top1_nll_sum', mean_sum), ('top1_nll', mean), ('native_nll', frozen),
                          ('top1_minus_native_nll', mean - frozen)):
        close(rows[key], expected, name=key)
        rows[key] = expected
    return rows.reset_index()


def audited_margins(paired, curves, margins, mix, final):
    stages = {'mix': mix, 'final': final}
    wanted = pd.MultiIndex.from_tuples([(arm, base, stage, bucket) for arm, base, _ in margins
                                        for stage in stages for bucket in BUCKETS], names=PAIR_KEYS)
    keep = (paired['metric'].eq('top1') & paired['reference_metric'].eq('top1')
            & pd.MultiIndex.from_frame(paired[PAIR_KEYS]).isin(wanted))
    rows = paired.loc[keep].set_index(PAIR_KEYS, verify_integrity=True).loc[wanted].reset_index()
    rows['step'] = rows['stage'].map(stages)
    lookup = curves.set_index(KEYS, verify_integrity=True)
    a = lookup.loc[pd.MultiIndex.from_frame(rows[['arm', 'step', 'bucket']])].reset_index(drop=True)
    b = lookup.loc[pd.MultiIndex.from_frame(rows[['base', 'step', 'bucket']])].reset_index(drop=True)
    for key in ('n', 'n_models'):
        assert rows[key].eq(a[key]).all() and rows[key].eq(b[key]).all(), key
    close(rows['point'], a['top1_nll'] - b['top1_nll'], name='Paired point (arm minus base)')
    present = rows['valid_draws'].gt(0)
    assert rows['valid_draws'].between(0, rows['draws']).all()
    assert rows.loc[~present, ['lower', 'upper']].isna().all().all()
    intervals = rows.loc[present, ['lower', 'upper']]
    assert np.isfinite(intervals.to_numpy()).all() and intervals['lower'].le(intervals['upper']).all()
    labels = {(arm, base): label for arm, base, label in margins}
    rows['comparison'] = [labels[arm, base] for arm, base in zip(rows['arm'], rows['base'], strict=True)]
    rows['plotted'] = rows['stage'].eq('mix') & rows['bucket'].isin(MARGIN_BUCKETS)
    assert rows.loc[rows['plotted'], 'valid_draws'].gt(0).all()
    return rows.assign(**{f'{key}_millinats': 1_000 * rows[key] for key in ('point', 'lower', 'upper')})


def audit_cost(cost, lms, arms, mix):
    cost.set_index(['run', 'arm'], verify_integrity=True)
    assert set(cost['run']) == set(lms) and cost['lm'].eq(cost['run'].map(lms)).all()
    assert cost['arm'].isin(arms).all() and cost['replay_step'].eq(mix + 1).all()
    ce = cost[['replay_ce', 'original_step_ce', 'replay_minus_original_ce', 'max_ce_abs']]
    assert np.isfinite(ce.to_numpy()).all()
    close(cost['replay_minus_original_ce'], cost['replay_ce'] - cost['original_step_ce'], name='Replay CE difference')
    # The replay requires at most 1e-5 logit error. CE can change by twice that amount.
    assert cost['max_ce_abs'].between(0., 2e-5 + 2 * np.finfo(np.float32).eps).all(), 'Top1 replay CE mismatch'


def load_tables(root, spec):
    inputs = SealedInputs(root)
    held_run, cost_run = spec['held_run'], spec['cost_run']
    held = inputs.manifest(held_run, 'v5_v06_report')
    replay = inputs.manifest(cost_run, 'v5_v06_cost_replay')
    cfg, lms = source_design(inputs, held, replay)
    mix, final = cfg['mix'], cfg['mix'] + cfg['review']
    arms = [arm['label'] for arm in cfg['arms']]
    assert all(arm in arms for arm, _ in spec['curves'])
    assert all(arm in arms and base in arms for arm, base, _ in spec['margins'])
    models = inputs.csv(held_run, held, 'model_summary.csv')
    curves = recount(models, inputs.csv(held_run, held, 'curves.csv'), lms, arms, cfg['eval_steps'])
    assert curves.loc[curves['bucket'].eq('all'), 'n'].eq(cfg['test_rows'] * SPAN).all()
    assert curves['inputs'].eq(curves['step'] * cfg['batch'] * SPAN).all()
    paired = inputs.csv(held_run, held, 'paired.csv')
    estimates = audited_margins(paired, curves, spec['margins'], mix, final)
    milestones = inputs.csv(held_run, held, 'milestones.csv')
    cost = inputs.csv(cost_run, replay, 'summary.csv')
    audit_cost(cost, lms, arms, mix)
    for path in (Path(__file__).resolve(), Path(__file__).resolve().with_name('meeting_figures.py')):
        inputs.read(path, 'plot_source')
    hashes = pd.DataFrame(inputs.hashes)
    return dict(curves=curves, models=models, milestones=milestones, cost=cost, hashes=hashes), \
        dict(estimates=estimates, hashes=hashes), mix * cfg['batch'] * SPAN, final * cfg['batch'] * SPAN


def plot_learning(curves, spec, mix_inputs, final_inputs):
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    from meeting_figures import BLUE, DARK, GRID, ORANGE, SLATE, TEAL, Line2D, heading, plt

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.3), sharex=True)
    fig.subplots_adjust(left=.083, right=.965, bottom=.135, top=.75, wspace=.32, hspace=.38)
    held, = curves.loc[curves['bucket'].eq('all'), 'n'].unique()
    heading(fig, spec['learning_title'], f'Four models  /  {held:,} held-out predictions  /  Lower loss is better')
    styles = ((SLATE, '--', 's'), (ORANGE, '-.', '^'), (BLUE, '-', 'o'), (TEAL, ':', 'D'), (DARK, '--', 'v'))
    lines = [(arm, label, styles[i % len(styles)]) for i, (arm, label) in enumerate(spec['curves'])]
    handles = [Line2D([], [], label=label, color=color, ls=ls, marker=marker, mfc='none', lw=1.8, ms=5)
               for _, label, (color, ls, marker) in lines]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.055, .841), ncol=min(5, len(handles)), frameon=False)
    mix, end = mix_inputs / 1_000, final_inputs / 1_000
    pad = end * .025
    ticks = np.linspace(0, end, 4)
    for ax, (bucket, title) in zip(axes.flat, PANELS.items(), strict=True):
        ax.axvspan(mix, end + pad, color='#eef0f3', lw=0)
        ax.axvline(mix, color=SLATE, lw=.85, alpha=.55)
        panel = curves.loc[curves['bucket'].eq(bucket)]
        for i, (arm, _, (color, ls, marker)) in enumerate(lines):
            rows = panel.loc[panel['arm'].eq(arm)].sort_values('step')
            ax.plot(rows['inputs'] / 1_000, rows['top1_nll'], color=color, ls=ls, marker=marker,
                    lw=2.1 if i == 2 else 1.8, ms=5, mfc='none', markevery=(i % 2, 2), zorder=3 + i)
        ax.set_title(title, loc='left', fontsize=15, weight='bold', pad=9, color=DARK)
        ax.set(xticks=ticks, xticklabels=[f'{tick:.0f}' for tick in ticks], xlim=(-pad, end + pad))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.8)
        ax.spines['left'].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.tick_params(length=0, pad=7, labelsize=11)
        ax.margins(y=.12)
    for ax in axes[:, 0]:
        ax.set_ylabel('Loss (nat)')
    fig.supxlabel('Training input tokens (thousands)', y=.071, fontsize=13, color=DARK)
    fig.text(.965, .032, 'Gray shading marks common-only review.', ha='right', color=SLATE, fontsize=11)
    return fig


def plot_margins(estimates, spec):
    from meeting_figures import BLUE, DARK, ORANGE, PALE, SLATE, TEAL, axis_range, caption, heading, plt, whisker

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 8.3))
    fig.subplots_adjust(left=.22, right=.957, bottom=.185, top=.75, wspace=.28)
    step, = estimates.loc[estimates['plotted'], 'step'].unique()
    heading(fig, spec['margins_title'], f'Mix endpoint at update {step}  /  Four models  /  Paired 95% intervals')
    styles = ((BLUE, 'o'), (BLUE, 's'), (ORANGE, '^'), (TEAL, 'D'), (SLATE, 'v'), (TEAL, 'o'))
    margins = spec['margins']
    selected = estimates.loc[estimates['plotted']].set_index(['bucket', 'arm', 'base'])
    for i, (ax, bucket) in enumerate(zip(axes, MARGIN_BUCKETS, strict=True)):
        panel = selected.loc[bucket]
        for y, (arm, base, _) in enumerate(margins):
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, color=PALE, zorder=0)
            row = panel.loc[arm, base]
            color, marker = styles[y % len(styles)]
            whisker(ax, y, row.point_millinats, row.lower_millinats, row.upper_millinats, color, marker)
        axis_range(ax, panel, ticks=4)
        ax.set(ylim=(len(margins) - .5, -.5), yticks=range(len(margins)),
               yticklabels=[label for _, _, label in margins] if i == 0 else [''] * len(margins))
        ax.tick_params(labelsize=11)
        ax.set_title(PANELS[bucket], loc='left', fontsize=16, weight='bold', pad=12, color=DARK)
    fig.supxlabel('Loss difference (millinats)', x=.59, y=.113, fontsize=13, color=DARK)
    caption(fig, 'Negative values favor the first method. Whiskers show paired document bootstrap intervals.\n'
                 'Each panel uses its own horizontal scale.')
    return fig


def render(root, out, spec=DEFAULT):
    from meeting_figures import export

    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    check_spec(spec)
    targets = [f'{spec[kind + "_stem"]}{suffix}' for kind, names in TABLES.items()
               for suffix in ('.svg', '.pdf', '.png', *(f'_{name}.csv' for name in names))]
    for name in targets:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    learning, margins, mix_inputs, final_inputs = load_tables(root, spec)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        export(plot_learning(learning['curves'], spec, mix_inputs, final_inputs), stage, spec['learning_stem'], **learning)
        export(plot_margins(margins['estimates'], spec), stage, spec['margins_stem'], **margins)
        for name in targets:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='JSON object overriding fields in DEFAULT')
    args = parser.parse_args(argv)
    override = {} if args.config is None else json.loads(args.config.read_text(encoding='utf-8'))
    assert override.keys() <= DEFAULT.keys(), 'Unknown configuration field'
    render(args.root, args.out, DEFAULT | override)


if __name__ == '__main__':
    main()
