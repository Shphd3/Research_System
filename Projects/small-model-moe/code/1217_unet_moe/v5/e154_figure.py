"""Render E154 loss curves and consecutive quality confirmations from measured CSV rows."""
import argparse
import base64
import csv
from decimal import Decimal
from html import escape
from pathlib import Path


STEPS = (0, 128, 256, 512, *range(896, 2049, 64))
TAGS = ('e154native', 'e154output')
METRICS = ('all', 'common', 'tail_first', 'tail_seen')
TITLES = ('Overall', 'Common', 'Rare first', 'Rare repeat')
BASELINES = (1024, 1536, 1792)
TOLERANCES = (Decimal('0'), Decimal('.001'))
DEFAULT = (1536, TOLERANCES[0])
COLORS = ('#4C6076', '#3657B5')
ACCENT = '#00796F'
INK = '#14283F'
LABELS = ('Native', 'Output gate')


def read_table(path):
    records = {tag: {} for tag in TAGS}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            rows = records[row['tag']]
            step = int(row['k'])
            values = {key: Decimal(row[key]) for key in ('s', *METRICS)}
            if step in rows or any(not value.is_finite() for value in values.values()):
                raise ValueError(f'Duplicate coordinate or nonfinite measurement at {row["tag"]}/{step}')
            rows[step] = values
    for tag, rows in records.items():
        if tuple(sorted(rows)) != STEPS:
            raise ValueError(f'{tag} must contain the 23 E154 coordinates')
        times = [rows[k]['s'] for k in STEPS]
        if times[0] != 0 or any(left >= right for left, right in zip(times, times[1:])):
            raise ValueError(f'{tag} update time must start at zero and strictly increase')
    if records[TAGS[0]][0] != records[TAGS[1]][0]:
        raise ValueError('The two conditions must have identical starting measurements')
    return records


def quality(records, baseline, tolerance):
    limits = dict(records[TAGS[0]][baseline])
    limits['common'] += tolerance
    verdicts, milestones = {}, {}
    for tag in TAGS:
        rows = records[tag]
        passed = {k: all(rows[k][key] <= limits[key] for key in METRICS) for k in STEPS}
        first = next((k for k in STEPS if passed[k]), None)
        confirmed = next((k for prev, k in zip(STEPS, STEPS[1:]) if passed[prev] and passed[k]), None)
        verdicts[tag] = passed
        milestones[tag] = (first, confirmed)
    return limits, verdicts, milestones


def _text(x, y, value, cls='', anchor='start'):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(str(value))}</text>'


def _line(x1, y1, x2, y2, cls):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{cls}"/>'


def _circle(x, y, i, filled, radius=4.4):
    fill = COLORS[i] if filled else 'white'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" stroke="{COLORS[i]}" stroke-width="2" fill="{fill}"/>'


def _svg(title, height, body):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" role="img" aria-label="{escape(title)}">
<title>{escape(title)}</title>
<style>
.e154-root text {{font:16px system-ui,sans-serif;fill:{INK}}}
.e154-root .e154-title {{font-size:29px;font-weight:700}}
.e154-root .e154-sub {{font-size:20px;font-weight:650}}
.e154-root .e154-accent {{fill:{ACCENT};font-weight:650}}
.e154-grid {{stroke:#E1E7EE;stroke-width:1}}
.e154-axis {{stroke:#A4B1BF;stroke-width:1.2}}
.e154-guide {{stroke:{ACCENT};stroke-width:1.5;stroke-dasharray:3 5}}
.e154-limit {{stroke:{ACCENT};stroke-width:2;stroke-dasharray:8 5}}
.e154-native {{stroke:{COLORS[0]};stroke-width:2.1;stroke-dasharray:7 5;fill:none}}
.e154-output {{stroke:{COLORS[1]};stroke-width:2.1;fill:none}}
</style>
<g class="e154-root"><rect width="1080" height="{height}" fill="white"/>{''.join(body)}</g></svg>'''


def _legend(x, y):
    parts = []
    for i, label in enumerate(LABELS):
        cls = ('e154-native', 'e154-output')[i]
        parts.extend((_line(x, y, x + 33, y, cls), _circle(x + 16, y, i, bool(i)),
                      _text(x + 43, y + 5, label)))
        x += 128
    return parts


def _series(records, key, steps, x, y):
    parts = []
    for i, tag in enumerate(TAGS):
        points = [(x(k), y(records[tag][k][key])) for k in steps]
        coords = ' '.join(f'{xx:.2f},{yy:.2f}' for xx, yy in points)
        cls = ('e154-native', 'e154-output')[i]
        parts.append(f'<polyline class="{cls}" points="{coords}"/>')
        parts.extend(_circle(xx, yy, i, bool(i)) for xx, yy in points)
    return parts


def _linear(lo, hi, start, end):
    return lambda value: start + float((value - lo) / (hi - lo)) * (end - start)


def _loss_axis(values, left, right, top, bottom):
    low, high = min(values), max(values)
    padding = (high - low) / 10 if high != low else Decimal('.001')
    low, high = low - padding, high + padding
    y = _linear(low, high, bottom, top)
    parts = []
    for i in range(5):
        value = low + (high - low) * i / 4
        parts.extend((_line(left, y(value), right, y(value), 'e154-grid'),
                      _text(left - 9, y(value) + 5, f'{value:.5f}', anchor='end')))
    return y, parts


def _step_axis(x, ticks, y, label_y):
    parts = [_line(x(ticks[0]), y, x(ticks[-1]), y, 'e154-axis')]
    for k in ticks:
        parts.extend((_line(x(k), y, x(k), y + 6, 'e154-axis'), _text(x(k), label_y, k, anchor='middle')))
    return parts


def curves_svg(records):
    steps = tuple(k for k in STEPS if k >= 896)
    body = [_text(38, 44, 'Measured continuation losses', 'e154-title'),
            _text(38, 75, 'Cross-entropy (nats) · 8,192 targets per added step'), *_legend(760, 68)]
    for index, (key, title) in enumerate(zip(METRICS, TITLES, strict=True)):
        left = 115 + index % 2 * 524
        right = left + 383
        top = 141 + index // 2 * 300
        bottom = top + 168
        x = _linear(896, 2048, left, right)
        values = [records[tag][k][key] for tag in TAGS for k in steps]
        y, grid = _loss_axis(values, left, right, top, bottom)
        delta = records[TAGS[1]][2048][key] - records[TAGS[0]][2048][key]
        body.extend((_text(left, top - 20, title, 'e154-sub'), *grid,
                     *_step_axis(x, (896, 1152, 1408, 1664, 1920, 2048), bottom, bottom + 24),
                     *_series(records, key, steps, x, y),
                     _text(left, bottom + 52, f'Step 2048 · Output minus Native {delta:+.5f} nats', 'e154-accent')))
    body.append(_text(540, 699, 'Added updates', anchor='middle'))
    return _svg('Measured continuation losses', 720, body)


def gate_svg(records, baseline, tolerance, result):
    limits, verdicts, milestones = result
    # Keep the middle comparison fixed and show the reference neighborhood for the lower baseline.
    lo, hi = (896, 1280) if baseline == 1024 else (1408, 1792) if baseline == 1536 else (1600, 1984)
    steps = tuple(k for k in STEPS if lo <= k <= hi)
    left, right = 222, 1016
    top, bottom = 160, 324
    x = _linear(lo, hi, left, right)
    limit = limits['common']
    values = [records[tag][k]['common'] for tag in TAGS for k in steps]
    y, grid = _loss_axis([*values, limit], left, right, top, bottom)
    probe_step = baseline + 64
    excess = records[TAGS[0]][probe_step]['common'] - limit
    callout = f'Native at {probe_step} · {excess:+.5f} nats vs Common limit'
    body = [_text(38, 45, 'Joint quality gate', 'e154-title'),
            _text(38, 77, f'Native at {baseline} sets the four limits · Common tolerance {tolerance:.3f} nats'),
            *_legend(760, 71), _text(38, 126, 'Common loss (nats)', 'e154-sub'),
            _text(right, 126, callout, 'e154-accent', 'end'), *grid,
            _line(left, y(limit), right, y(limit), 'e154-limit')]
    body.append(_line(x(probe_step), top, x(probe_step), 521, 'e154-guide'))
    body.extend(_series(records, 'common', steps, x, y))
    body.extend((_text(26, 383, 'All four limits', 'e154-sub'),
                 _text(left, 383, 'Filled passes · Open misses · Outlined twice confirms')))
    for i, tag in enumerate(TAGS):
        row_y = 427 + i * 58
        confirm = milestones[tag][1]
        confirm_text = 'no confirmation' if confirm is None else f'confirmed at {confirm}'
        body.extend((_text(26, row_y - 2, LABELS[i]),
                     _text(26, row_y + 20, confirm_text, 'e154-accent'),
                     _line(left, row_y, right, row_y, 'e154-grid')))
        for k in steps:
            body.append(_circle(x(k), row_y, i, verdicts[tag][k], 6.5))
            if k == confirm:
                body.append(f'<circle cx="{x(k):.2f}" cy="{row_y}" r="11" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    body.extend(_step_axis(x, steps, 521, 547))
    body.append(_text((left + right) / 2, 580, 'Added updates · measured coordinates', anchor='middle'))
    return _svg('Joint quality gate and consecutive confirmation', 604, body)


def _img(svg, alt):
    encoded = base64.b64encode(svg.encode('utf-8')).decode('ascii')
    return f'<div class="e154-scroll"><img width="1080" src="data:image/svg+xml;base64,{encoded}" alt="{escape(alt)}"></div>'


def _seconds(value, *, signed=False):
    return format(value, '+.3f' if signed else '.3f').rstrip('0').rstrip('.')


def _state_text(records, baseline, tolerance, result):
    limits, verdicts, milestones = result
    rows = []
    for tag, label in zip(TAGS, ('原生', '输出门'), strict=True):
        first, confirmed = milestones[tag]
        first_text = '未达标' if first is None else str(first)
        confirmed_text = '未确认' if confirmed is None else str(confirmed)
        seconds = '未确认' if confirmed is None else _seconds(records[tag][confirmed]['s'])
        rows.append(f'<tr><th scope="row">{label}</th><td>{first_text}</td><td>{confirmed_text}</td><td>{seconds}</td></tr>')
    table = ('<table><thead><tr><th>条件</th><th>首达步</th><th>确认步</th>'
             '<th>累计更新秒</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')
    probe_step = baseline + 64
    native = records[TAGS[0]][probe_step]
    excess = native['common'] - limits['common']
    if excess > 0:
        only = all(native[key] <= limits[key] for key in METRICS if key != 'common')
        note = f'原生第 {probe_step} 步的 Common 超限 {excess:.5f} nat。'
        if only:
            note += '这一点的其余三项均合格。'
    else:
        note = f'原生第 {probe_step} 步的 Common 合格，实测值减门槛为 {excess:+.5f} nat。'
        note += '该步四项均合格。' if verdicts[TAGS[0]][probe_step] else '该步还有指标超限。'
    a, b = (milestones[tag][1] for tag in TAGS)
    if a is None or b is None:
        comparison = '至少一组未在观测区间内确认，无法比较确认用时。'
    else:
        seconds = records[TAGS[1]][b]['s'] - records[TAGS[0]][a]['s']
        comparison = f'本次观测中，输出门减原生的确认差为 {b - a:+d} 步、{_seconds(seconds, signed=True)} 更新秒。'
    title = f'原生第 {baseline} 步门槛 · Common 容忍 {tolerance:.3f} nat'
    return f'<h2>{title}</h2>{table}<p>{note} {comparison}</p>'


def html_page(records, filename, curves, gates, *, audit=False):
    audit_section = ''
    if audit:
        audit_section = '''<h2>真实运行审计</h2>
<p>在同一批文档上做了 2000 次配对重抽样，每次固定实测更新秒数。按中档严格门槛，输出门仅在 815 次重抽样中更快确认。</p>
<p>固定预算终点，低频首见损失的输出门减原生差值的 95% 区间为 −0.01265 至 −0.00617 nat。该区间只反映文档重抽样的变动，未计入训练种子和机器的波动。</p>'''
    buttons, sections, selectors = [], [], []
    for baseline in BASELINES:
        for tolerance in TOLERANCES:
            state = baseline, tolerance
            sid = f'e154-s{baseline}-{int(tolerance * 1000)}'
            checked = ' checked' if state == DEFAULT else ''
            label = f'{baseline} 步 / 容忍 {tolerance:.3f}'
            buttons.append(f'<input class="e154-choice" type="radio" name="e154-gate" id="{sid}"{checked}>'
                           f'<label for="{sid}">{label}</label>')
            svg, result = gates[state]
            summary = _state_text(records, baseline, tolerance, result)
            sections.append(f'<section class="e154-state e154-{sid}">{summary}{_img(svg, "四项门槛实测图")}</section>')
            selectors.append(f'#{sid}:checked ~ .e154-{sid} {{display:block}}')
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>预测损失下降，训练省时了吗？</title>
<style>
.e154-page {{color:{INK};background:white;font:17px/1.65 system-ui,sans-serif;margin:0}}
.e154-page main {{max-width:1080px;margin:auto;padding:24px 18px 48px}}
.e154-page h1 {{line-height:1.2;margin:0 0 16px}}
.e154-page h2 {{line-height:1.3;margin:18px 0 10px}}
.e154-page p {{max-width:76ch;margin:8px 0 14px}}
.e154-page label,.e154-page button {{display:inline-block;padding:4px 10px;margin:3px;border:1px solid #A4B1BF;border-radius:4px;background:white;color:{INK};font:inherit;cursor:pointer}}
.e154-page input:checked + label {{background:#E7F4F2;border-color:{ACCENT};font-weight:bold}}
.e154-page input:focus-visible + label {{outline:2px solid {ACCENT}}}
.e154-page .e154-choice {{position:absolute;opacity:0;width:1px;height:1px}}
.e154-page table {{border-collapse:collapse;width:min(100%,680px);font-variant-numeric:tabular-nums}}
.e154-page th,.e154-page td {{text-align:left;border-bottom:1px solid #D5DFEA;padding:6px 8px}}
.e154-page .e154-scroll {{overflow-x:auto}}
.e154-page img {{display:block;width:100%;min-width:900px;height:auto}}
.e154-page .e154-state {{display:none;margin-top:12px}}
{''.join(selectors)}
</style></head><body class="e154-page"><main>
<h1>预测损失下降，训练省时了吗？</h1>
<p>四项损失同时不高于门槛即为首达。连续两个实测点都合格时，在第二点确认。步数和累计更新秒取自实测点。</p>
<form aria-label="切换质量门槛">{''.join(buttons)}<button type="reset">重置</button>{''.join(sections)}</form>
<h2>四项实测损失</h2>
{_img(curves, '整体、常见、低频首见和低频重复的续训损失曲线')}
<h2>实验口径</h2>
<p>开发区为 DCLM 512 篇，共 131072 个预测。Common 104716 个，低频首见 21170 个，低频重复 5186 个。模型为 6 层、宽度 256、4 专家 Top2，辅助项系数 0.01，基础学习率 0.0004，输出头二阶矩系数 0.999。</p>
<p>两组从 e70b 的共同起点续训，此前已处理 16777216 个预测。续训用 Stream C，每步 8192 个预测。输出门在一次注意力读取后，按输入逐头调整读出强度。两组使用相同的 FFN 路由公式。</p>
<p>每组只有一次计时，只计更新。结果限于本次文档区、训练流和运行条件。图中只显示这批文档的点估计。各步之间未做插值。</p>
<p>来源为 E154 原运行 e154native 和 e154output 的汇总表 e154qa.csv。本次读取 {escape(filename)}。判定使用新增 0 至 2048 步的全部 23 个实测坐标，曲线图显示 896 至 2048 步。</p>
{audit_section}
</main></body></html>'''


def render(table, out, *, audit=False):
    records = read_table(table)
    curves = curves_svg(records)
    gates = {}
    for baseline in BASELINES:
        for tolerance in TOLERANCES:
            result = quality(records, baseline, tolerance)
            gates[baseline, tolerance] = gate_svg(records, baseline, tolerance, result), result
    page = html_page(records, table.name, curves, gates, audit=audit)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'E154 output directory must be empty: {out}')
    for name, content in (('curves.svg', curves), ('gate.svg', gates[DEFAULT][0]), ('index.html', page)):
        with (out / name).open('x', encoding='utf-8') as file:
            file.write(content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--audit', action='store_true', help='Include the audit for the original E154 runs')
    args = parser.parse_args(argv)
    render(args.table, args.out, audit=args.audit)


if __name__ == '__main__':
    main()
