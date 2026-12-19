"""Render the sealed E62 training panel as two editable SVG figures."""
import argparse
from html import escape
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
from statistics import fmean

from e59_curves import COLORS, DASHES, Svg, close, hashlib_digest, index_rows, plot, read_csv, read_json, y_ticks


RUNS = ('e62f', 'e62h', 'e62d')
RULES = dict(zip(RUNS, ('standard', 'rec_match_half', 'soft_detach'), strict=True))
NAMES = dict(zip(RUNS, ('Native', 'E48', 'Soft match'), strict=True))
PAIRS = tuple(combinations(RUNS, 2))
STEPS = tuple(range(0, 25, 4))
START_STEP, START_TOKENS = 1908, 500_000_000
PER_STEP, SPAN = 262144, 2048
BUCKETS = ('all', 'common', 'middle', 'tail', 'tail_first', 'tail_seen')
LEARNING = ('all', 'common', 'tail_first', 'tail_seen')
PAIRED = ('all', 'common', 'middle', 'tail_first', 'tail_seen')
TITLES = dict(all='All targets', common='Common', middle='Middle', tail_first='Tail first', tail_seen='Tail repeated')
LAST_THREE = ' '.join(str(START_STEP + step) for step in STEPS[-3:])
TABLES = ('curve.csv', 'paired.csv', 'quality.csv')


def digest(path):
    with path.open('rb') as handle:
        return hashlib_digest(handle)


def curve_points(rows, counts):
    points = index_rows(rows, lambda row: (row['run'], row['bucket'], int(row['step_delta'])))
    assert len(points) == len(RUNS) * len(BUCKETS) * len(STEPS)
    for run in RUNS:
        for bucket in BUCKETS:
            initial = float(points[RUNS[0], bucket, 0]['nll'])
            for step in STEPS:
                row = points[run, bucket, step]
                assert row['rule'] == RULES[run] and int(row['step']) == START_STEP + step
                assert int(row['tokens_since_start']) == step * PER_STEP
                assert int(row['tokens_seen']) == START_TOKENS + step * PER_STEP
                n = int(row['n'])
                assert n == counts[bucket] > 0
                nll = float(row['nll'])
                assert math.isfinite(nll) and nll >= 0.
                close(row['nll_sum'], n * nll)
                if step == 0:
                    assert nll == initial, (run, bucket, nll, initial)
    return points


def paired_points(rows, points, counts, sequences, draws):
    indexed = index_rows(rows, lambda row: (row['reference'], row['run'], row['bucket'], row['effect'], row['step']))
    assert len(indexed) == len(PAIRS) * len(BUCKETS) * (len(STEPS) + 1)
    result = {}
    for left, right in PAIRS:
        for bucket in BUCKETS:
            for step in (*STEPS, None):
                effect, checkpoint, support = (('last_three_mean', '', STEPS[-3:]) if step is None else
                                               ('checkpoint', str(START_STEP + step), (step,)))
                row = indexed[left, right, bucket, effect, checkpoint]
                assert row['effect_steps'] == (LAST_THREE if step is None else checkpoint)
                assert int(row['n']) == counts[bucket] and int(row['n_sequences']) == sequences
                valid, empty = int(row['valid_draws']), int(row['zero_denominator_draws'])
                assert int(row['draws']) == draws and valid > 0 and empty >= 0 and valid + empty == draws
                ref, actual = (fmean(float(points[run, bucket, t]['nll']) for t in support) for run in (left, right))
                close(row['reference_nll'], ref)
                close(row['run_nll'], actual)
                close(row['delta_nats'], actual - ref)
                for field in ('reference_nll', 'run_nll', 'delta_nats'):
                    low, high = (float(row[f'{field}_{end}_95']) for end in ('lower', 'upper'))
                    assert math.isfinite(low) and math.isfinite(high) and low <= high, (left, right, bucket, field)
                if step is None:
                    result[left, right, bucket] = tuple(float(row[key]) for key in
                        ('delta_nats', 'delta_nats_lower_95', 'delta_nats_upper_95'))
    return result


def describe(svg, text):
    svg.parts.insert(2, f'<desc>{escape(text)}</desc>')


def learning_series(points, bucket):
    series = {}
    for arm, run in enumerate(RUNS, 1):
        series[arm] = []
        for step in STEPS:
            row = points[run, bucket, step]
            targets = int(row['tokens_since_start'])
            nll = float(row['nll'])
            label = f'{run} {NAMES[run]} · Step {step} · {targets:,} added targets · NLL {nll} nats'
            series[arm].append((targets / 1e6, nll, label))
    return series


def learning_svg(points):
    svg = Svg(1200, 790, 'Held-out loss during DCLM continuation')
    describe(svg, 'Four plots of absolute negative log likelihood for E62f Native, E62h E48, and E62d Soft match. '
                  'Each begins at the same checkpoint and shows seven evaluations over 24 training updates. '
                  'The panel headings give the common starting loss. Each panel has its own vertical scale.')
    svg.text(56, 41, 'Held-out loss during DCLM continuation', size=31)
    svg.text(56, 72, '2,048-token sequences · Absolute NLL in nats', size=21)
    for i, run in enumerate(RUNS, 1):
        x = 56 + (i - 1) * 355
        svg.line(x, 105, x + 34, 105, COLORS[i - 1], DASHES[i - 1], 2)
        svg.marker(x + 17, 105, i, run)
        svg.text(x + 46, 112, f'{run.upper()} {NAMES[run]}', size=21)
    ticks = tuple((step * PER_STEP / 1e6, f'{step * PER_STEP / 1e6:.2f}' if step else '0') for step in STEPS)
    for i, bucket in enumerate(LEARNING):
        left, top = 104 + (i % 2) * 590, 192 + (i // 2) * 302
        initial = float(points[RUNS[0], bucket, 0]['nll'])
        plot(svg, (left, top, 425, 220), f'{TITLES[bucket]} · Start {initial:.4f}',
             learning_series(points, bucket), ticks, 'Added training targets (millions)')
    return svg.render()


def paired_svg(points):
    svg = Svg(1210, 880, 'Paired held-out loss differences')
    describe(svg, 'Point estimates and 95% percentile intervals for later-arm minus earlier-arm negative log '
                  'likelihood. The last three evaluations are averaged within each sequence before resampling. '
                  'All three comparisons share one horizontal scale. Negative values favor the later arm.')
    svg.text(56, 41, 'Paired held-out loss differences', size=31)
    svg.text(56, 73, 'Mean of updates 16, 20 and 24 · 95% paired sequence intervals', size=21)
    svg.text(864, 112, 'Estimate', anchor='middle', size=19)
    svg.text(1053, 112, '95% interval', anchor='middle', size=19)
    values = [0., *(1000 * value for triple in points.values() for value in triple)]
    ticks, spacing = y_ticks(values)
    low, high = min(*values, ticks[0]) - .12 * spacing, max(*values, ticks[-1]) + .12 * spacing

    def x(value):
        return 244 + 520 * (value - low) / (high - low)

    for i, (left, right) in enumerate(PAIRS):
        top = 136 + i * 224
        color = COLORS[RUNS.index(right)]
        svg.text(56, top, f'{NAMES[right]} − {NAMES[left]}', size=23, color=color)
        svg.line(x(0.), top + 16, x(0.), top + 191, '#8798AB', width=1.5)
        for j, bucket in enumerate(PAIRED):
            y = top + 33 + j * 34
            estimate, lo, hi = (1000 * value for value in points[left, right, bucket])
            svg.text(56, y + 6, TITLES[bucket])
            svg.line(x(lo), y, x(hi), y, color, width=2.5)
            for end in (lo, hi):
                svg.line(x(end), y - 5, x(end), y + 5, color, width=2)
            svg.marker(x(estimate), y, RUNS.index(right) + 1,
                       f'{TITLES[bucket]} · {estimate:+.6g} · [{lo:+.6g}, {hi:+.6g}]')
            svg.text(864, y + 6, f'{estimate:+.3f}', anchor='middle')
            svg.text(1053, y + 6, f'[{lo:+.3f}, {hi:+.3f}]', anchor='middle')
    svg.line(244, 787, 764, 787, '#8798AB')
    for tick in ticks:
        svg.line(x(tick), 787, x(tick), 793, '#8798AB')
        svg.text(x(tick), 815, f'{tick:.4g}', anchor='middle', size=17)
    svg.text(504, 849, 'Later arm minus earlier arm (0.001 nat)', anchor='middle', size=20)
    return svg.render()


def run(panel, out):
    manifest_path = panel / 'manifest.json'
    manifest_sha = digest(manifest_path)
    manifest = read_json(manifest_path)
    assert manifest['kind'] == 'v5_e62_compare'
    files = manifest['files']
    for name, expected in files.items():
        assert digest(panel / name) == expected, name
    settings = read_json(panel / 'settings.json')
    assert settings == manifest['settings']
    assert settings['order'] == list(RUNS) and settings['steps'] == [START_STEP + step for step in STEPS]
    assert (settings['seed'], settings['draws'], settings['interval']) == (121962, 2048, .95)
    assert settings['full_update_targets'] == PER_STEP
    evaluation = settings['evaluation']
    counts = evaluation['denominators']
    sequences = len(evaluation['seq_ids'])
    assert counts['all'] == evaluation['full_targets'] == SPAN * sequences
    assert counts['all'] == counts['common'] + counts['middle'] + counts['tail']
    assert counts['tail'] == counts['tail_first'] + counts['tail_seen']
    curve = curve_points(read_csv(panel / 'curve.csv'), counts)
    paired = paired_points(read_csv(panel / 'paired.csv'), curve, counts, sequences, settings['draws'])
    assert digest(manifest_path) == manifest_sha
    out.mkdir()
    for name in TABLES:
        shutil.copyfile(panel / name, out / name)
        assert digest(out / name) == files[name], name
    figures = {'learning.svg': learning_svg(curve), 'paired.svg': paired_svg(paired)}
    for name, svg in figures.items():
        with (out / name).open('x', encoding='utf-8') as handle:
            handle.write(svg)
    origins = dict(panel=str(panel.resolve()), manifest_sha256=manifest_sha,
                   files={name: files[name] for name in (*TABLES, 'settings.json')},
                   a0_source=settings['source'],
                   arms={name: {key: settings['arms'][name][key] for key in ('manifest', 'manifest_sha256', 'contract')}
                         for name in RUNS}, step_deltas=STEPS, paired_steps=STEPS[-3:],
                   valid_targets_per_update=PER_STEP, evaluation=evaluation,
                   seed=settings['seed'], draws=settings['draws'], interval=settings['interval'])
    with (out / 'origins.json').open('x', encoding='utf-8') as handle:
        json.dump(origins, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write('\n')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args(argv)
    return run(args.panel, args.out)


if __name__ == '__main__':
    main()
