"""Build offline E50–52 development curves from sealed CSV exports."""
import argparse
import csv
from html import escape
import math
from pathlib import Path


BASELINE = 'e32sb'
STEPS = (0, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512,
         640, 768, 896, 1024, 1040, 1056, 1088)
MIX_END = 1024
MIX_STEPS = tuple(step for step in STEPS if step <= MIX_END)
REVIEW_STEPS = tuple(step for step in STEPS if step >= MIX_END)
LAST_THREE = MIX_STEPS[-3:]
FINAL = STEPS[-1]
EFFECTS = ('last_three_mix', 'review_increment')
GROUPS = (
    ('e50joint', 'E50', 'Adaptive vs fixed', ('e50p', 'e50w', 'e50g', 'e50c', 'e50a', 'e50b')),
    ('e51joint', 'E51', 'Support vs repair', ('e51s', 'e51r', 'e51n', 'e51u')),
    ('e52joint', 'E52', 'Adaptive vs fixed', ('e52p', 'e52w', 'e52i', 'e52j', 'e52c', 'e52t')),
)
PANELS = (
    ('tail_first', 'first', 'First-occurrence tail', '低频首见'),
    ('common', 'common', 'Common', '常用词'),
    ('tail_seen', 'repeat', 'Repeated tail', '低频复现'),
    ('all', 'all', 'All targets', '全部答案'),
)
LEARNING_FIELDS = ('run', 'step', 'bucket', 'n', 'nll', 'reduction_nats', 'answers',
                   'update_wall_seconds', 'wall_seconds')
PAIRED_FIELDS = ('run', 'reference', 'effect', 'bucket', 'n', 'n_documents', 'run_nll',
                 'reference_nll', 'delta_nats', 'lower_95', 'upper_95', 'draws',
                 'valid_draws', 'zero_denominator_draws')
BUCKETS = tuple(panel[0] for panel in PANELS)
ARMS = tuple(run for _, _, _, runs in GROUPS for run in runs)
INK, MUTED = '#14283F', '#4C6076'
PRIMARY, CONTROL = '#3657B5', '#00796F'


def read_rows(path, fields):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == fields, path
        yield from reader


def assert_close(actual, expected, key):
    assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), (key, actual, expected)


def read_learning(path, runs):
    points = {}
    for row in read_rows(path, LEARNING_FIELDS):
        for name in ('step', 'n', 'answers'):
            row[name] = int(row[name])
        for name in ('nll', 'reduction_nats', 'update_wall_seconds', 'wall_seconds'):
            row[name] = float(row[name])
        key = row['run'], row['step'], row['bucket']
        assert key not in points, (path, key)
        points[key] = row
    expected = {(run, step, bucket) for run in (BASELINE, *runs) for step in STEPS for bucket in BUCKETS}
    assert points.keys() == expected, (path, expected - points.keys(), points.keys() - expected)
    for (run, step, bucket), row in points.items():
        assert row['n'] == points[BASELINE, 0, bucket]['n'] > 0, (path, run, step, bucket)
        assert_close(row['reduction_nats'], points[run, 0, bucket]['nll'] - row['nll'], (run, step, bucket))
    return points


def effect_nll(points, run, bucket, effect):
    if effect == 'last_three_mix':
        return math.fsum(points[run, step, bucket]['nll'] for step in LAST_THREE) / len(LAST_THREE)
    return points[run, FINAL, bucket]['nll'] - points[run, MIX_END, bucket]['nll']


def read_pairs(path, runs, points):
    pairs = {}
    for row in read_rows(path, PAIRED_FIELDS):
        run, effect, bucket = row['run'], row['effect'], row['bucket']
        if run not in runs or row['reference'] != BASELINE or effect not in EFFECTS or bucket not in BUCKETS:
            continue
        key = run, effect, bucket
        assert key not in pairs, (path, key)
        for name in ('run_nll', 'reference_nll', 'delta_nats', 'lower_95', 'upper_95'):
            row[name] = float(row[name])
        run_nll = effect_nll(points, run, bucket, effect)
        reference_nll = effect_nll(points, BASELINE, bucket, effect)
        assert_close(row['run_nll'], run_nll, (key, 'run_nll'))
        assert_close(row['reference_nll'], reference_nll, (key, 'reference_nll'))
        assert_close(row['delta_nats'], run_nll - reference_nll, key)
        assert math.isfinite(row['lower_95']) and math.isfinite(row['upper_95']), key
        assert row['lower_95'] <= row['upper_95'], key
        pairs[key] = row
    expected = {(run, effect, bucket) for run in runs for effect in EFFECTS for bucket in BUCKETS}
    assert pairs.keys() == expected, (path, expected - pairs.keys())
    return pairs


def load(analysis):
    points, pairs = {}, {}
    for directory, _, _, runs in GROUPS:
        root = analysis / directory
        block = read_learning(root / 'learning.csv', runs)
        pairs.update(read_pairs(root / 'paired.csv', runs, block))
        for key, row in block.items():
            if key in points:
                assert row == points[key], (root, key, 'shared baseline differs')
            else:
                points[key] = row
    return points, pairs


def nll_gap(points, run, step, bucket):
    return points[run, step, bucket]['nll'] - points[BASELINE, step, bucket]['nll']


def review_gap(points, run, step, bucket):
    change = points[run, step, bucket]['nll'] - points[run, MIX_END, bucket]['nll']
    native_change = points[BASELINE, step, bucket]['nll'] - points[BASELINE, MIX_END, bucket]['nll']
    return change - native_change


def write_curves(path, points):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=(*LEARNING_FIELDS, 'delta_nats'))
        writer.writeheader()
        for run in (BASELINE, *ARMS):
            for step in STEPS:
                for bucket in BUCKETS:
                    writer.writerow(dict(points[run, step, bucket], delta_nats=nll_gap(points, run, step, bucket)))


def y_scale(series):
    values = [y for curve in series for _, y in curve]
    low, high = min(0., *values), max(0., *values)
    if low == high:
        return [-1., -.5, 0., .5, 1.]
    span = high - low
    low, high = low - .08 * span, high + .08 * span
    target = (high - low) / 4
    magnitude = 10. ** math.floor(math.log10(target))
    spacing = next(magnitude * unit for unit in (1, 2, 2.5, 5, 10) if magnitude * unit >= target)
    return [i * spacing for i in range(math.floor(low / spacing), math.ceil(high / spacing) + 1)]


def svg_text(x, y, text, *, size=16, color=INK, anchor='start', weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')


def svg_line(x1, y1, x2, y2, color, width=1):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def marker(x, y, control):
    if control:
        return f'<rect x="{x - 3.1:.2f}" y="{y - 3.1:.2f}" width="6.2" height="6.2" fill="{CONTROL}"/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{PRIMARY}"/>'


def svg_curve(coords, control):
    points = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coords)
    color, dash = (CONTROL, ' stroke-dasharray="7 5"') if control else (PRIMARY, '')
    yield f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>'
    for x, y in coords:
        yield marker(x, y, control)


def plot_panel(left, top, series, review):
    width, height = 352, 132
    right, bottom = left + width, top + height
    x_ticks = (0, 16, 32, 64) if review else (0, 256, 512, 768, 1024)
    y_ticks = y_scale(series)

    def x_pos(x):
        return left + width * x / x_ticks[-1]

    def y_pos(y):
        return bottom - height * (y - y_ticks[0]) / (y_ticks[-1] - y_ticks[0])

    for tick in x_ticks:
        x = x_pos(tick)
        yield svg_line(x, top, x, bottom, '#E8EEF4')
        yield svg_text(x, bottom + 22, str(tick), size=14, color=MUTED, anchor='middle')
    for tick in y_ticks:
        y = y_pos(tick)
        yield svg_line(left, y, right, y, '#8294A6' if tick == 0 else '#E3EAF1', 1.6 if tick == 0 else 1)
        yield svg_text(left - 9, y + 5, format(tick, '.4g'), size=14, color=MUTED, anchor='end')
    yield svg_line(left, top, left, bottom, '#A7B6C4')
    yield svg_line(left, bottom, right, bottom, '#A7B6C4')
    yield svg_text((left + right) / 2, bottom + 44, 'Review steps' if review else 'Training steps',
                   size=15, color=MUTED, anchor='middle')
    for control, curve in enumerate(series):
        yield from svg_curve([(x_pos(x), y_pos(y)) for x, y in curve], control)


def make_svg(points, bucket, title):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 750" role="img" '
             f'aria-label="{escape(title)} loss curves" font-family="system-ui, sans-serif">',
             '<rect width="1100" height="750" fill="#FFFFFF"/>',
             svg_text(24, 34, title, size=22, weight=700),
             svg_text(24, 62, 'Independent linear y-scales', size=15, color=MUTED)]
    for x, control, label in ((798, False, 'Primary'), (942, True, 'Control')):
        parts.extend(svg_curve([(x, 28), (x + 20, 28), (x + 40, 28)], control))
        parts.append(svg_text(x + 48, 34, label, size=16))
    for left, heading, subhead in ((256, 'Mix training', 'Loss difference (millinats)'),
                                   (711, 'Common-word review', 'Loss increase difference (millinats)')):
        parts.append(svg_text(left, 90, heading, size=18, weight=700))
        parts.append(svg_text(left, 112, subhead, size=15, color=MUTED))
    for index, (_, label, comparison, runs) in enumerate(GROUPS):
        top = 137 + 205 * index
        parts.append(svg_text(24, top + 49, label, size=20, weight=700))
        parts.append(svg_text(24, top + 74, comparison, size=16, color=MUTED))
        for left, review in ((256, False), (711, True)):
            steps, start, gap = (REVIEW_STEPS, MIX_END, review_gap) if review else (MIX_STEPS, 0, nll_gap)
            series = [[(step - start, 1000 * gap(points, run, step, bucket)) for step in steps]
                      for run in runs[:2]]
            parts.extend(plot_panel(left, top, series, review))
    parts.append('</svg>')
    return '\n'.join(parts)


def milli(value):
    return f'{1000 * value:.3f}'


def with_interval(row):
    return (f"{milli(row['delta_nats'])} <span class=\"interval\">"
            f"[{milli(row['lower_95'])}, {milli(row['upper_95'])}]</span>")


def make_table(bucket, points, pairs):
    parts = ['<div class="scroll" tabindex="0" aria-label="数值表"><table>',
             '<caption>16 个实验臂与共同原生基线的差值（millinats）</caption>',
             '<thead><tr><th scope="col">Run</th><th scope="col">混训末三点评估差及 95% 区间</th>'
             '<th scope="col">混训末步差</th><th scope="col">复习增损差及 95% 区间</th>'
             '<th scope="col">复习后绝对损失差</th></tr></thead>']
    for _, label, _, runs in GROUPS:
        parts.append(f'<tbody><tr class="group"><th scope="rowgroup" colspan="5">{label}</th></tr>')
        for run in runs:
            mix, review = (pairs[run, effect, bucket] for effect in EFFECTS)
            mix_gap = math.fsum(nll_gap(points, run, step, bucket) for step in LAST_THREE) / len(LAST_THREE)
            end_gap = nll_gap(points, run, MIX_END, bucket)
            final_gap = nll_gap(points, run, FINAL, bucket)
            increment = review_gap(points, run, FINAL, bucket)
            assert_close(mix['delta_nats'], mix_gap, (run, bucket, EFFECTS[0]))
            assert_close(review['delta_nats'], increment, (run, bucket, EFFECTS[1]))
            assert_close(increment, final_gap - end_gap, (run, bucket, 'review identity'))
            parts.append(f'<tr><th scope="row">{run}</th><td>{with_interval(mix)}</td>'
                         f'<td>{milli(end_gap)}</td><td>{with_interval(review)}</td>'
                         f'<td>{milli(final_gap)}</td></tr>')
        parts.append('</tbody>')
    parts.append('</table></div>')
    return '\n'.join(parts)


PAGE_STYLE = '''
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #14283F; background: #F4F7FA; }
body { margin: 0; }
main { max-width: 1120px; margin: auto; padding: clamp(12px, 3vw, 32px); }
h1 { font-size: clamp(24px, 5vw, 38px); margin: 0 0 12px; }
p { margin: 8px 0; line-height: 1.65; max-width: 75ch; }
.intro { color: #4C6076; }
.summary { margin: 18px 0; }
.tabs { border: 0; padding: 0; margin: 16px 0 0; min-inline-size: 0; }
.tabs legend { font-weight: 650; margin-bottom: 8px; }
.tabs input { margin-left: 8px; accent-color: #3657B5; }
.tabs label { display: inline-block; padding: 7px 10px 7px 2px; cursor: pointer; }
.panel { display: none; margin-top: 12px; background: white; border: 1px solid #DFE7EF; border-radius: 10px; }
.scroll { overflow-x: auto; }
.scroll:focus-visible { outline: 2px solid #3657B5; outline-offset: -2px; }
svg { display: block; width: 100%; min-width: 900px; height: auto; }
table { border-collapse: collapse; width: 100%; min-width: 785px; font-variant-numeric: tabular-nums; }
caption { text-align: left; padding: 16px; font-weight: 650; }
th, td { padding: 8px 14px; border-top: 1px solid #E3EAF1; text-align: right; white-space: nowrap; }
th:first-child { text-align: left; }
thead th, .group th { background: #F0F4F8; }
.interval { color: #4C6076; }
'''


def make_page(points, pairs, svgs):
    visibility = '\n'.join(f'#{slug}:checked ~ #panel-{slug} {{ display: block; }}' for _, slug, _, _ in PANELS)
    parts = ['<!doctype html>', '<html lang="zh-CN"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>换专家、分配更新与低频学习</title>', f'<style>{PAGE_STYLE}{visibility}</style>',
             '</head><body><main><h1>换专家、分配更新与低频学习</h1>',
             '<div class="intro"><p>每个检查点的 NLL 以该桶的有效答案词元数为分母。低频首见指低频答案词在当前 256 长窗口的可见前缀中未出现。区间来自同一开发集上的文段配对。</p>',
             '<p>左图在同一步减共同原生基线。右图从混训第 1024 步起算，先算各自增损，再减原生增损。两图负值均表示差值对实验臂有利。横轴按实际更新步等比排列，各面板纵轴刻度独立。</p>',
             '<p>表中混训末三点评估取第 768、896、1024 步等权平均。混训末步为第 1024 步，复习后绝对损失差取第 1088 步。图表差值均为 millinats，CSV 保留 nats。</p></div>',
             '<div class="summary">{{SUMMARY}}</div>', '<fieldset class="tabs"><legend>评估分桶</legend>']
    for _, slug, _, label in PANELS:
        checked = ' checked' if slug == 'first' else ''
        parts.append(f'<input type="radio" name="bucket" id="{slug}"{checked}><label for="{slug}">{label}</label>')
    for bucket, slug, _, label in PANELS:
        parts.extend((f'<section class="panel" id="panel-{slug}" aria-label="{label}">',
                      '<div class="scroll" tabindex="0" aria-label="曲线图">', svgs[slug], '</div>',
                      make_table(bucket, points, pairs), '</section>'))
    parts.append('</fieldset></main></body></html>')
    return '\n'.join(parts) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path, metavar='ANALYSIS')
    parser.add_argument('output_dir', type=Path, metavar='OUTPUT_DIR')
    args = parser.parse_args(argv)
    points, pairs = load(args.analysis)
    svgs = {slug: make_svg(points, bucket, title) for bucket, slug, title, _ in PANELS}
    page = make_page(points, pairs, svgs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_curves(args.output_dir / 'curves.csv', points)
    for slug, svg in svgs.items():
        (args.output_dir / f'{slug}.svg').write_text(svg + '\n', encoding='utf-8')
    (args.output_dir / 'index.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()
