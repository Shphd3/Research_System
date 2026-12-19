"""Render E21 absolute loss and exact quality evidence as offline SVGs."""
import argparse
import csv
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from statistics import fmean


MIX = 1024
MIX_ANSWERS = 4_194_304
DEADLINES = (512, 768, MIX)
REVIEW_TICKS = (0, 16, 32, 64)
ARMS = (1, 2, 3, 4)
BUCKETS = ('tail_first', 'tail_seen', 'common', 'all')
TITLES = ('Tail · first', 'Tail · repeated', 'Common', 'All targets')
COLORS = ('#4C6076', '#00796F', '#3657B5')
DASHES = ('8 5', '3 4', 'none')
INK = '#14283F'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_source(panel, evidence, name):
    path = panel / name
    # The receipt records the producer's absolute path. A copy retains its panel name.
    digest, = (value for source, value in evidence.items()
               if Path(source).parts[-2:] == (panel.name, name))
    with path.open('rb') as handle:
        assert hashlib_digest(handle) == digest, path


def hashlib_digest(handle):
    digest = sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        digest.update(chunk)
    return digest.hexdigest()


def index_rows(rows, key):
    indexed = {}
    for row in rows:
        position = key(row)
        assert position not in indexed, position
        indexed[position] = row
    return indexed


def close(text, expected):
    assert math.isclose(float(text), expected, rel_tol=1e-12, abs_tol=1e-12), (text, expected)


def panel_curves(settings, learning, archived, names):
    assert settings['mix'] == MIX
    starts = settings['starts']
    models = tuple(item['lm'] for item in starts)
    assert len(models) == len(set(models)) == len({item['fingerprint'] for item in starts}) == 4
    assert len({lm[:4] for lm in models}) == 4
    tags = dict(zip(models, settings['groups'], strict=True))
    assert all(len(group) == len(ARMS) for group in tags.values())
    assert len({tag for group in tags.values() for tag in group}) == 16
    rows = index_rows(learning, lambda row: (row['lm'], int(row['arm']), row['bucket'], int(row['step'])))
    means = index_rows(archived, lambda row: (int(row['arm']), row['bucket'], int(row['step'])))
    steps = sorted({step for _, _, _, step in rows})
    assert steps[0] == 0 and set(DEADLINES) <= set(steps)
    assert {MIX + offset for offset in REVIEW_TICKS} <= set(steps)
    assert len(rows) == 16 * len(BUCKETS) * len(steps)
    assert len(means) == len(ARMS) * len(BUCKETS) * len(steps)
    first = models[0]
    ns = {bucket: int(rows[first, 1, bucket, 0]['n']) for bucket in BUCKETS}
    answers = {step: int(rows[first, 1, 'all', step]['answers']) for step in steps}
    assert answers[0] == 0 and answers[MIX] == MIX_ANSWERS
    assert all(answers[a] < answers[b] for a, b in zip(steps, steps[1:]))
    documents = int(means[1, 'all', 0]['n_documents'])
    assert documents > 0 and all(n > 0 for n in ns.values())
    points, curve = {}, []
    for lm in models:
        for arm in ARMS:
            for bucket in BUCKETS:
                for step in steps:
                    key = lm, arm, bucket, step
                    row = rows[key]
                    assert row['run'] == tags[lm][arm - 1], key
                    assert (int(row['n']), int(row['answers'])) == (ns[bucket], answers[step]), key
                    value = float(row['nll'])
                    assert math.isfinite(value) and value >= 0, key
                    initial = float(rows[lm, arm, bucket, 0]['nll'])
                    close(row['reduction_nats'], initial - value)
                    if step == 0:
                        assert value == float(rows[lm, 1, bucket, 0]['nll']), key
                    points[key] = value
    for bucket in BUCKETS:
        for step in steps:
            for arm in ARMS:
                values = [points[lm, arm, bucket, step] for lm in models]
                initial = [points[lm, arm, bucket, 0] for lm in models]
                current = fmean(values)
                saved = means[arm, bucket, step]
                assert tuple(int(saved[key]) for key in ('n_models', 'n_documents', 'n', 'answers')) == (
                    4, documents, ns[bucket], answers[step])
                for field, expected in dict(nll=current, reduction_nats=fmean(a - b for a, b in zip(initial, values)),
                                            nll_min=min(values), nll_max=max(values),
                                            start_nll_min=min(initial), start_nll_max=max(initial)).items():
                    close(saved[field], expected)
                delta = difference = None
                if step >= MIX:
                    changes = [points[lm, arm, bucket, step] - points[lm, arm, bucket, MIX] for lm in models]
                    delta = fmean(changes)
                    difference = fmean(change - (points[lm, 1, bucket, step] - points[lm, 1, bucket, MIX])
                                       for lm, change in zip(models, changes, strict=True))
                curve.append(dict(arm=arm, name=names[arm - 1], bucket=bucket, step=step, answers=answers[step],
                                  n=ns[bucket], n_models=4, n_documents=documents, nll=current,
                                  review_delta_nats=delta, review_delta_vs_arm1_nats=difference))
    return models, rows, points, steps, curve


def streak_steps(steps, passing, deadline):
    start = len(steps)
    for passes in reversed(passing):
        if not passes:
            break
        start -= 1
    eligible = [step for step in steps[start:] if step <= deadline]
    return tuple(eligible[i] if i < len(eligible) else None for i in range(2))


def exact_rows(settings, records, models, learning, points, steps):
    assert settings['arm'] == 3 and settings['mix'] == MIX
    assert tuple(settings['reference_steps']) == DEADLINES
    tolerances = (0., .005)
    assert tuple(settings['tolerances']) == tolerances
    index = index_rows(records, lambda row: (row['lm'], int(row['reference_arm']), int(row['at_step']), float(row['tol'])))
    assert len(index) == len(models) * 2 * len(DEADLINES) * len(tolerances)
    mixed = [step for step in steps if 0 < step <= MIX]
    selected = []
    for base in (1, 2):
        for lm in models:
            for deadline in DEADLINES:
                baseline = learning[lm, base, 'all', deadline]
                for tol in tolerances:
                    row = index[lm, base, deadline, tol]
                    assert int(row['run_arm']) == 3 and row['run'] == learning[lm, 3, 'all', 0]['run']
                    assert row['reference'] == baseline['run'] and row['reference_answers'] == baseline['answers']
                    close(row['reference_update_wall_seconds'], float(baseline['update_wall_seconds']))
                    target = {bucket: points[lm, base, bucket, deadline] for bucket in BUCKETS}
                    for bucket, value in target.items():
                        close(row[f'reference_{bucket}_nll'], value)
                    passing = [all(points[lm, 3, bucket, step] <= value + tol for bucket, value in target.items())
                               for step in mixed]
                    for phase, step in zip(('early', 'confirm'), streak_steps(mixed, passing, deadline), strict=True):
                        assert row[f'{phase}_step'] == ('' if step is None else str(step))
                        fields = ('answers', 'update_wall_seconds', 'answers_savings_fraction',
                                  'update_wall_seconds_savings_fraction', *(f'{b}_delta_nats' for b in BUCKETS))
                        if step is None:
                            assert all(row[f'{phase}_{field}'] == '' for field in fields)
                            continue
                        actual = learning[lm, 3, 'all', step]
                        assert row[f'{phase}_answers'] == actual['answers']
                        seconds = float(actual['update_wall_seconds'])
                        ref_seconds = float(baseline['update_wall_seconds'])
                        close(row[f'{phase}_update_wall_seconds'], seconds)
                        close(row[f'{phase}_answers_savings_fraction'], 1. - int(actual['answers']) / int(baseline['answers']))
                        if ref_seconds:
                            close(row[f'{phase}_update_wall_seconds_savings_fraction'], 1. - seconds / ref_seconds)
                        else:
                            assert row[f'{phase}_update_wall_seconds_savings_fraction'] == ''
                        for bucket, value in target.items():
                            close(row[f'{phase}_{bucket}_delta_nats'], points[lm, 3, bucket, step] - value)
                    if tol == 0.:
                        selected.append(row)
    return selected


class Svg:
    def __init__(self, width, height, title):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
                      f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>',
                      f'<g font-family="Arial, Helvetica, sans-serif" font-size="19" fill="{INK}">']

    def text(self, x, y, label, *, anchor='start', size=19, color=INK):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
                          f'fill="{color}">{escape(str(label))}</text>')

    def line(self, x, y, x2, y2, color, dash='none', width=1):
        self.parts.append(f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def marker(self, x, y, arm, title):
        color = COLORS[arm - 1]
        shapes = (f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.4"',
                  f'<rect x="{x - 3.4:.3f}" y="{y - 3.4:.3f}" width="6.8" height="6.8"',
                  f'<path d="M{x:.3f},{y - 4.3:.3f} l4.3,4.3 -4.3,4.3 -4.3,-4.3 Z"')
        self.parts.append(f'{shapes[arm - 1]} fill="{color}"><title>{escape(title)}</title>'
                          f'</{("circle", "rect", "path")[arm - 1]}>')

    def render(self):
        return '\n'.join([*self.parts, '</g>', '</svg>', ''])


def y_ticks(values):
    low, high = min(values), max(values)
    if low == high:
        pad = .01 * max(1., abs(low))
        low, high = low - pad, high + pad
    scale = 10. ** math.floor(math.log10((high - low) / 4))
    for factor in (1., 1.25, 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12.5, 15., 20.):
        spacing = factor * scale
        start, stop = math.floor(low / spacing), math.ceil(high / spacing)
        if 3 <= stop - start <= 4:
            return [i * spacing for i in range(start, stop + 1)], spacing
    raise AssertionError((low, high))


def plot(svg, box, title, series, xticks, xlabel, *, zero=False):
    left, top, width, height = box
    bottom = top + height
    values = [point[1] for points in series.values() for point in points]
    if zero:
        values.append(0.)
    ticks, spacing = y_ticks(values)
    low, high = min(*values, ticks[0]), max(*values, ticks[-1])
    margin = .10 * spacing
    low, high = low - margin, high + margin
    xmax = xticks[-1][0]

    def x(value):
        return left + width * value / xmax

    def y(value):
        return bottom - height * (value - low) / (high - low)

    svg.text(left, top - 14, title, size=22)
    decimals = max(0, -math.floor(math.log10(spacing))) + (not math.isclose(spacing / 10 ** math.floor(math.log10(spacing)), round(spacing / 10 ** math.floor(math.log10(spacing)))))
    for tick in ticks:
        label = f'{tick:.{decimals + 1}f}'.rstrip('0').rstrip('.') if decimals else f'{tick:.0f}'
        svg.line(left, y(tick), left + width, y(tick), '#E1E8F0')
        svg.text(left - 10, y(tick) + 6, label, anchor='end', size=17)
    if zero:
        svg.line(left, y(0), left + width, y(0), '#8798AB', width=1.5)
    svg.line(left, bottom, left + width, bottom, '#8798AB')
    svg.line(left, top, left, bottom, '#8798AB')
    for value, label in xticks:
        svg.text(x(value), bottom + 24, label, anchor='middle', size=17)
    svg.text(left + width / 2, bottom + 49, xlabel, anchor='middle')
    for arm, points in series.items():
        path = ' '.join(f'{x(px):.3f},{y(py):.3f}' for px, py, _ in points)
        svg.parts.append(f'<polyline data-arm="{arm}" points="{path}" fill="none" '
                         f'stroke="{COLORS[arm - 1]}" stroke-width="2" stroke-dasharray="{DASHES[arm - 1]}"/>')
    # Draw smaller marks last so coincident checkpoints remain visible.
    for arm, points in reversed(tuple(series.items())):
        for px, py, label in points:
            svg.marker(x(px), y(py), arm, label)


def legend(svg, names):
    svg.text(55, 37, 'Mean across four fixed model starts', size=22)
    for arm in ARMS[:3]:
        left = 55 + (arm - 1) * 306
        svg.line(left, 72, left + 32, 72, COLORS[arm - 1], DASHES[arm - 1], 2)
        svg.marker(left + 16, 72, arm, names[arm - 1])
        svg.text(left + 42, 79, names[arm - 1])


def curve_series(curve, bucket, *, review=False):
    series = {arm: [] for arm in ((2, 3) if review else (1, 2, 3))}
    for row in sorted(curve, key=lambda item: item['step']):
        arm, step = row['arm'], row['step']
        if row['bucket'] != bucket or arm not in series:
            continue
        if review and MIX <= step <= MIX + REVIEW_TICKS[-1]:
            delta = row['review_delta_vs_arm1_nats']
            label = f"{row['name']} · Step {step} · NLL {row['nll']} nats · Excess increase {delta} nats"
            series[arm].append((step - MIX, 1000 * delta, label))
        elif not review and step <= MIX:
            label = f"{row['name']} · Step {step} · {row['answers']:,} targets · NLL {row['nll']} nats"
            series[arm].append((row['answers'] / 1e6, row['nll'], label))
    return series


def learning_svg(curve, names, *, first=False):
    xticks = ((0, '0'), (1, '1'), (2, '2'), (3, '3'), (MIX_ANSWERS / 1e6, '4.194'))
    svg = Svg(1000, 440 if first else 720, 'First-mention loss' if first else 'Absolute loss during mix training')
    legend(svg, names)
    for i, (bucket, title) in enumerate(zip(BUCKETS, TITLES, strict=True)):
        left, top = 108 + (i % 2) * 500, 136 + (i // 2) * 310
        plot(svg, (left, top, 343, 206), f'{title} (nats)', curve_series(curve, bucket), xticks,
             'Supervised targets (millions)')
        if first:
            plot(svg, (608, 136, 343, 206), 'Review · excess increase (10⁻³ nats)',
                 curve_series(curve, bucket, review=True), tuple((t, str(t)) for t in REVIEW_TICKS),
                 'Review updates')
            svg.text(779, 422, f'Increase since mix end vs {names[0]}', anchor='middle', size=17)
            break
    return svg.render()


def quality_svg(records, models, names):
    svg = Svg(970, 500, 'Exact absolute loss matching')
    indexed = {(int(row['reference_arm']), row['lm'], int(row['at_step'])): row for row in records}
    svg.text(485, 35, 'All four absolute NLLs at or below the reference', anchor='middle', size=22)
    svg.text(485, 65, 'Second consecutive checkpoint in the streak that holds to mix end', anchor='middle')
    styles = {'Earlier': ('#294C9C', '#294C9C', 'white', 'none'),
              'Same step': ('#DDE6F1', '#DDE6F1', INK, 'none'),
              'Unconfirmed': ('#F3F5F7', '#A6B1BE', INK, '5 4')}

    def tile(x, y, width, height, state, label, title):
        fill, stroke, color, dash = styles[state]
        svg.parts.append(f'<g><title>{escape(title)}</title><rect x="{x}" y="{y}" width="{width}" height="{height}" '
                         f'fill="{fill}" stroke="{stroke}" stroke-dasharray="{dash}"/>')
        svg.text(x + width / 2, y + height / 2 + 6, label, anchor='middle', color=color)
        svg.parts.append('</g>')

    for base in (1, 2):
        left = 50 + (base - 1) * 475
        svg.text(left + 185, 125, f'{names[2]} vs {names[base - 1]}', anchor='middle', size=23)
        svg.text(left + 218, 155, 'Reference checkpoint', anchor='middle', size=17)
        for col, deadline in enumerate(DEADLINES):
            svg.text(left + 124 + 94 * col, 183, deadline, anchor='middle')
        for i, lm in enumerate(models):
            y = 196 + 50 * i
            svg.text(left, y + 28, lm[:4])
            for col, deadline in enumerate(DEADLINES):
                saved = indexed[base, lm, deadline]['confirm_step']
                state = ('Unconfirmed' if saved == '' else 'Earlier' if int(saved) < deadline else 'Same step')
                tile(left + 82 + 94 * col, y, 84, 44, state, saved if saved else '—',
                     f'{lm} · Reference step {deadline} · {state}' + (f' · Confirmed at step {saved}' if saved else ''))
    for i, state in enumerate(styles):
        left = 185 + 210 * i
        tile(left, 439, 30, 26, state, '', state)
        svg.text(left + 41, 459, state)
    return svg.render()


def run(panel, exact, out, names):
    settings = read_json(panel / 'settings.json')
    match_settings = read_json(exact / 'settings.json')
    assert match_settings['panel'] == panel.name and match_settings['groups'] == settings['groups']
    evidence = read_json(exact / 'source_hashes.json')['inputs']
    for name in ('learning.csv', 'settings.json', 'source_hashes.json'):
        check_source(panel, evidence, name)
    models, learning, points, steps, curve = panel_curves(
        settings, read_csv(panel / 'learning.csv'), read_csv(panel / 'mean_curve.csv'), names)
    matches = exact_rows(match_settings, read_csv(exact / 'match.csv'), models, learning, points, steps)
    figures = {'learning': learning_svg(curve, names), 'first': learning_svg(curve, names, first=True),
               'quality': quality_svg(matches, models, names)}
    out.mkdir()
    for name, svg in figures.items():
        with (out / f'{name}.svg').open('x', encoding='utf-8') as handle:
            handle.write(svg)
    write_csv(out / 'curve.csv', curve)
    write_csv(out / 'exact.csv', matches)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('exact', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--names', nargs=4, required=True)
    args = parser.parse_args(argv)
    run(args.panel, args.exact, args.out, args.names)


if __name__ == '__main__':
    main()
