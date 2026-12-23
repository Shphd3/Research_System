"""Export audited V7 trajectories and paired intervals as standalone SVG and CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import stage_audit


WIDTH = 1120
SVG_NS = 'http://www.w3.org/2000/svg'
INK, REF, BLUE, TEAL = '#14283F', '#4C6076', '#3657B5', '#00796F'
GRID = '#DCE4EC'
GROUPS = {'all': 'Overall', 'common': 'Common tokens', 'rare_first': 'Rare first', 'rare_repeat': 'Rare repeat'}
STYLES = {'common': ('Prior shared', BLUE, '', 'circle'),
          'current': ('Current state', TEAL, '8 4', 'square'),
          'tilt': ('Aligned', BLUE, '', 'circle'),
          'shift': ('Shifted', TEAL, '8 4', 'square'),
          'gain': ('Current gain', TEAL, '8 4', 'square'),
          'pick': ('Score only', '#984719', '3 4', 'triangle'),
          'view': ('Input only', '#763D82', '10 4 2 4', 'diamond'),
          'coupled': ('Coupled', BLUE, '', 'circle')}
OUTPUTS = ('curves.csv', 'trajectories.svg', 'paired.svg')


def node(parent, tag, content=None, **attrs):
    element = ET.SubElement(parent, tag, {key.replace('_', '-'): str(value) for key, value in attrs.items()})
    element.text = content
    return element


def text(parent, x, y, content, *, size=16, anchor='start', color=INK, bold=False, **attrs):
    return node(parent, 'text', content, x=x, y=y, font_size=size, text_anchor=anchor, fill=color,
                font_weight='700' if bold else '400', **attrs)


def line(parent, x1, y1, x2, y2, color=GRID, *, width=1, dash=''):
    attrs = {'stroke_dasharray': dash} if dash else {}
    node(parent, 'line', x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)


def mark(parent, x, y, style, radius=4.5):
    _, color, _, shape = style
    if shape == 'circle':
        node(parent, 'circle', cx=x, cy=y, r=radius, fill=color, stroke='white', stroke_width=1)
    elif shape == 'square':
        node(parent, 'rect', x=x - radius, y=y - radius, width=2 * radius, height=2 * radius,
             fill=color, stroke='white', stroke_width=1)
    else:
        vertices = ((0, -1), (1, 1), (-1, 1)) if shape == 'triangle' else ((0, -1), (1, 0), (0, 1), (-1, 0))
        points = ' '.join(f'{x + dx * radius},{y + dy * radius}' for dx, dy in vertices)
        node(parent, 'polygon', points=points, fill=color, stroke='white', stroke_width=1)


def figure(name, title, height):
    prefix = f'v7-stage-{name}'
    svg = ET.Element('svg', {'xmlns': SVG_NS, 'id': prefix, 'viewBox': f'0 0 {WIDTH} {height}',
                             'role': 'img', 'aria-labelledby': f'{prefix}-title',
                             'font-family': 'Arial, Liberation Sans, sans-serif'})
    node(svg, 'title', title, id=f'{prefix}-title')
    node(svg, 'rect', x=0, y=0, width=WIDTH, height=height, fill='white')
    text(svg, 38, 43, title, size=26, bold=True)
    return svg


def symmetric_limit(values):
    maximum = max(abs(value) for value in values)
    if maximum == 0.:
        return 1.
    scale = 10. ** math.floor(math.log10(maximum))
    return next(scale * step for step in (1, 2, 2.5, 5, 10, 20) if scale * step > maximum)


def tick(value):
    return f'{value:.3g}'


def curves(paired):
    for run, report in paired.items():
        native_deltas = {entry['lhs']: entry['checkpoints'] for entry in report['contrasts'] if entry['rhs'] == 'native'}
        for mode, points in report['arms'].items():
            for offset in report['offsets']:
                key = str(offset)
                point = points[key]
                for group in GROUPS:
                    band = dict(delta=0., lo=0., hi=0.) if mode == 'native' else native_deltas[mode][key][group]
                    yield dict(run=run, mode=mode, offset=offset, group=group, ce=point['groups'][group]['ce'],
                               count=point['groups'][group]['count'], step=point['step'],
                               effective_targets=point['effective_targets'], train_seconds=point['train_seconds'],
                               delta=band['delta'], lo=band['lo'], hi=band['hi'], params_total=point['params_total'],
                               train_peak_allocated_bytes=point['train_peak_allocated_bytes'],
                               eval_peak_allocated_bytes=point['eval_peak_allocated_bytes'],
                               effective_targets_per_second=point['effective_targets_per_second'],
                               paired_source=f'{run}/paired.json')


def annotations(svg, y, validation):
    first, stop = validation['start'], validation['start'] + validation['rows']
    text(svg, 38, y, f'Validation rows {first} to {stop - 1}, weighted by target count within each group.', color=REF)


def trajectories(paired, rows, validation):
    svg = figure('trajectories', 'V7 cross-entropy differences from native over training', 1010)
    text(svg, 38, 78, 'Each arm is compared with native training at the same checkpoint in its own run.', color=REF)
    text(svg, 38, 102, 'Negative values favor the arm. Lines connect measured checkpoints.', color=REF)
    line(svg, 840, 125, 869, 125, REF, width=2)
    text(svg, 879, 130, 'Native reference', color=REF)
    points = {(row['run'], row['mode'], row['offset'], row['group']): row for row in rows}
    column = 940 / len(paired)
    for c, (run, report) in enumerate(paired.items()):
        left = 145 + c * column
        x0, x1 = left + 7, left + column - 22
        text(svg, (x0 + x1) / 2, 156, run.upper(), size=19, anchor='middle', bold=True)
        modes = [mode for mode in report['arms'] if mode != 'native']
        for m, mode in enumerate(modes):
            label, color, dash, _ = STYLES[mode]
            lx, ly = left + (m % 2) * column / 2 + 8, 175 + (m // 2) * 24
            line(svg, lx, ly, lx + 22, ly, color, width=2, dash=dash)
            mark(svg, lx + 11, ly, STYLES[mode])
            text(svg, lx + 28, ly + 5, label)
        offsets = report['offsets']
        targets = [points[run, 'native', offset, 'all']['effective_targets'] for offset in offsets]
        x_at = [x0 + (x1 - x0) * value / targets[-1] for value in targets]
        for r, (group, label) in enumerate(GROUPS.items()):
            top = 231 + 164 * r
            y0, y1 = top + 28, top + 142
            limit = symmetric_limit(row['delta'] * 1000 for row in rows if row['group'] == group)

            def y_at(value):
                return (y0 + y1) / 2 - value * (y1 - y0) / (2 * limit)

            if c == 0:
                text(svg, 61, top + 11, label, size=19, bold=True)
            for value in (-limit, 0., limit):
                y = y_at(value)
                line(svg, x0, y, x1, y, REF if value == 0 else GRID, width=1.6 if value == 0 else 1)
                if c == 0:
                    text(svg, x0 - 11, y + 5, tick(value), anchor='end', color=REF)
            for x, value in zip(x_at, targets, strict=True):
                line(svg, x, y0, x, y1, GRID)
                if r == len(GROUPS) - 1:
                    text(svg, x, y1 + 25, f'{value / 1e6:.2f}' if value else '0', anchor='middle', color=REF)
            for mode in modes:
                style = STYLES[mode]
                ys = [y_at(points[run, mode, offset, group]['delta'] * 1000) for offset in offsets]
                for (xa, ya), (xb, yb) in zip(zip(x_at, ys), zip(x_at[1:], ys[1:])):
                    line(svg, xa, ya, xb, yb, style[1], width=2.2, dash=style[2])
                for x, y in zip(x_at, ys, strict=True):
                    mark(svg, x, y, style)
    text(svg, 27, 553, 'CE difference in nats per 1,000 targets', anchor='middle',
         color=REF, transform='rotate(-90 27 553)')
    text(svg, 615, 928, 'Additional effective training targets in millions', anchor='middle', bold=True)
    annotations(svg, 974, validation)
    return svg


def forest_rows(audit):
    candidates = []
    for run, entry in audit['runs'].items():
        for mode, data in entry['arms'].items():
            if mode != 'native':
                candidates.append((f'{run.upper()} {STYLES[mode][0]}', STYLES[mode], data['last_two_vs_native']['groups'],
                                   100 * (data['steady_median_update_seconds_ratio'] - 1.)))
    repeats = [(f'{item["newer"].upper()} vs {item["older"].upper()}', ('Native', REF, '5 4', 'diamond'),
                item['last_two_nonzero_mean']['groups'], None) for item in audit['native_repeats']]
    return candidates, repeats


def format_percentage(percentage):
    if percentage == 0:
        return '0.0%'
    if abs(percentage) < 0.1:
        return f'{percentage:+#.2g}%'
    return f'{percentage:+.1f}%'


def paired_figure(audit):
    candidates, repeats = forest_rows(audit)
    begin, row_height = 190, 40
    repeat_heading = begin + len(candidates) * row_height + 3
    repeat_begin = repeat_heading + 31
    ys = [begin + i * row_height for i in range(len(candidates))]
    ys += [repeat_begin + i * row_height for i in range(len(repeats))]
    axis = ys[-1] + 36
    svg = figure('paired', 'V7 paired checkpoint differences', axis + 133)
    text(svg, 38, 76, 'Average of checkpoints at 200 and 300 updates. Paired 95% intervals from resampled validation blocks.',
         color=REF)
    direction = 'One trajectory per arm. Points left of zero favor the named arm.'
    if repeats:
        direction += ' Native repeats subtract earlier runs from later runs.'
    text(svg, 38, 102, direction, color=REF)
    text(svg, 38, 151, 'Arm and stage', size=19, bold=True)
    text(svg, 1021, 142, 'Steady step', size=16, anchor='middle', bold=True)
    text(svg, 1021, 163, 'time change', size=16, anchor='middle', bold=True)
    entries = candidates + repeats
    if repeats:
        line(svg, 38, repeat_heading - 20, 1080, repeat_heading - 20, GRID)
        text(svg, 38, repeat_heading + 3, 'Native repeats', size=19, bold=True)
    for y, (label, style, _, percentage) in zip(ys, entries, strict=True):
        text(svg, 38, y + 5, label, color=style[1])
        if percentage is not None:
            text(svg, 1021, y + 5, format_percentage(percentage), anchor='middle', color=REF)
    for i, (group, label) in enumerate(GROUPS.items()):
        center, half = 319 + i * 177, 68
        limit = symmetric_limit(1000 * bands[group][key] for _, _, bands, _ in entries for key in ('lo', 'delta', 'hi'))

        def x_at(value):
            return center + half * value / limit

        text(svg, center, 151, label, size=19, anchor='middle', bold=True)
        line(svg, center, 171, center, axis, REF, width=1.5)
        line(svg, center - half, axis, center + half, axis, REF)
        for value in (-limit, 0., limit):
            x = x_at(value)
            line(svg, x, axis, x, axis + 6, REF)
            text(svg, x, axis + 24, tick(value), anchor='middle', color=REF)
        for y, (case, style, bands, _) in zip(ys, entries, strict=True):
            band = bands[group]
            low, middle, high = (x_at(1000 * band[key]) for key in ('lo', 'delta', 'hi'))
            interval = node(svg, 'g')
            node(interval, 'title', f'{case}, {label}, {band["delta"] * 1000:.4g} [{band["lo"] * 1000:.4g}, {band["hi"] * 1000:.4g}]')
            line(interval, low, y, high, y, style[1], width=2, dash=style[2])
            for x in (low, high):
                line(interval, x, y - 4, x, y + 4, style[1], width=1.5)
            mark(interval, middle, y, style, radius=5)
    text(svg, 585, axis + 51, 'CE difference in nats per 1,000 targets', anchor='middle', bold=True)
    annotations(svg, axis + 82, audit['validation'])
    text(svg, 38, axis + 107, 'Steady step time compares medians after omitting the first update of each segment.', color=REF)
    return svg


def check_outputs(output):
    if not output.is_dir():
        raise NotADirectoryError(output)
    for name in OUTPUTS:
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def write_outputs(output, paired, audit):
    check_outputs(output)
    rows = list(curves(paired))
    figures = {'trajectories.svg': trajectories(paired, rows, audit['validation']), 'paired.svg': paired_figure(audit)}
    with (output / 'curves.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, svg in figures.items():
        with (output / name).open('xb') as stream:
            ET.ElementTree(svg).write(stream, encoding='utf-8', xml_declaration=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--runs', choices=tuple(stage_audit.RUNS), nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    check_outputs(args.output)
    audited = stage_audit.audit(args.base, args.runs)
    paired = {run: stage_audit.compare.read_json(args.base / run / 'paired.json') for run in audited['runs']}
    write_outputs(args.output, paired, audited)


if __name__ == '__main__':
    main()
