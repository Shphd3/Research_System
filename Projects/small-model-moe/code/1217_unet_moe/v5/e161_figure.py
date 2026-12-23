"""Render the E161 learning and E163 credit tables as offline figures."""
import argparse
import base64
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from html import escape
from pathlib import Path


WIDTH = 1060
INK = '#14283F'
LEARNING_CSV = 'e161paired.csv'
CREDIT_CSV = 'e163qa.csv'
WORLDS = {'c': '14701', 'a': '14702', 'b': '14703'}
ROUNDS = (0, 1, 2, 4, 8, 16, 17)
STEPS = (0, 128, 256, 512, 1024, 1536, 1792, 2048)
BASELINE = 'e149o'
BASELINE_LABEL = 'MoE + Gated Attention'
VARIANTS = {'e163forward': 'Assign Q', 'e163reverse': 'Assign O',
            'e163shuffle': 'Shuffled', 'e163joint': 'Same sign'}
METRICS = {'all': 'Overall', 'common': 'Common', 'tail_first': 'Rare first', 'tail_seen': 'Rare repeat'}
STYLES = (('#2553A4', 'circle', ''), ('#9C3F25', 'square', '9 4'),
          ('#00796F', 'triangle', '3 4'), ('#75449A', 'diamond', '10 4 2 4'))


def measurements(row, fields):
    values = tuple(Decimal(row[field]) for field in fields)
    if any(not value.is_finite() for value in values):
        raise ValueError('Measurements must be finite')
    return values


def store(rows, key, values):
    if key in rows:
        raise ValueError(f'Duplicate coordinate {key}')
    rows[key] = values


def read_learning(path):
    rows = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['world'], int(row['i']), int(row['k'])
            store(rows, key, measurements(row, ('loss', 'acc')))
    expected = {(world, i, k) for world in WORLDS for i in range(6) for k in ROUNDS}
    if rows.keys() != expected:
        raise ValueError('E161 requires every world, pair and round exactly once')
    means = {}
    for world in WORLDS:
        means[world] = {}
        for k in ROUNDS:
            loss, acc = zip(*(rows[world, i, k] for i in range(6)), strict=True)
            means[world][k] = {'loss': sum(loss) / 6, 'acc': sum(acc) * 100 / 6}
    return means


def read_credit(path):
    rows = {}
    tags = (BASELINE, *VARIANTS)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            tag = row['tag']
            if tag != 'e145bn':
                store(rows, (tag, int(row['k'])), measurements(row, METRICS))
    if rows.keys() != {(tag, k) for tag in tags for k in STEPS}:
        raise ValueError('E163 requires every included run and step exactly once')
    if any(rows[tag, 0] != rows[BASELINE, 0] for tag in VARIANTS):
        raise ValueError('E163 must start at E149o on all four losses')
    return {tag: {k: dict(zip(METRICS, (a - b for a, b in zip(rows[tag, k], rows[BASELINE, k], strict=True)),
                              strict=True)) for k in STEPS} for tag in VARIANTS}


def text(x, y, label, anchor='start', cls=''):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{escape(str(label))}</text>'


def line(x1, y1, x2, y2, cls):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"/>'


def marker(x, y, style, label):
    color, shape, _ = style
    geometries = {'circle': 'M0 -4.5a4.5 4.5 0 1 0 0 9a4.5 4.5 0 1 0 0 -9Z',
                  'square': 'M-4 -4H4V4H-4Z', 'triangle': 'M0 -5L5 4H-5Z',
                  'diamond': 'M0 -5L5 0L0 5L-5 0Z'}
    return (f'<path transform="translate({x:.3f} {y:.3f})" d="{geometries[shape]}" '
            f'stroke="{color}" stroke-width="2" fill="white"><title>{escape(label)}</title></path>')


def series_line(points, style, dash=None):
    color, _, pattern = style
    dash = pattern if dash is None else dash
    coords = ' '.join(f'{x:.3f},{y:.3f}' for x, y in points)
    return (f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-dasharray="{dash or "none"}"/>')


def svg(title, height, parts):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(title)}">
<title>{escape(title)}</title><style>
text {{font:16px system-ui,sans-serif;fill:{INK}}}
.title {{font-size:29px;font-weight:700}} .panel {{font-size:20px;font-weight:650}}
.grid {{stroke:#E2E8EF}} .axis {{stroke:#95A4B5}} .zero {{stroke:{INK};stroke-width:1.4}}
</style><rect width="{WIDTH}" height="{height}" fill="white"/>{''.join(parts)}</svg>'''


def legend(labels):
    parts = []
    for i, label in enumerate(labels):
        x = 42 + i * 212
        parts.extend((series_line(((x, 105), (x + 36, 105)), STYLES[i]),
                      marker(x + 18, 105, STYLES[i], label), text(x + 46, 110, label)))
    return parts


def scale(values):
    low, high = min(0, *values), max(0, *values)
    if low == high:
        low, high = Decimal('-0.001'), Decimal('0.001')
    span = high - low
    unit = Decimal(1).scaleb((span / 4).adjusted())
    interval = next(n * unit for n in (1, 2, 5, 10) if n * unit >= span / 4)
    first = int((low / interval).to_integral_value(rounding=ROUND_FLOOR))
    last = int((high / interval).to_integral_value(rounding=ROUND_CEILING))
    return [i * interval for i in range(first, last + 1)]


def tick_label(value):
    if not value:
        return '0'
    if value.adjusted() < -4 or value.adjusted() > 3:
        return f'{value.normalize():.2g}'
    return format(value.normalize(), 'f')


def chart(records, labels, key, title, ks, left, *, review=False):
    top, bottom, right = 180, 395, left + 402
    ticks = scale([row[k][key] for row in records.values() for k in ks])

    def y(value):
        return bottom - float((value - ticks[0]) / (ticks[-1] - ticks[0])) * (bottom - top)

    xs = [left + (right - left) * (i / (len(ks) - 1) if review else k / ks[-1])
          for i, k in enumerate(ks)]
    parts = [text(left, 153, title, cls='panel')]
    if review:
        cut = (xs[-1] + xs[-2]) / 2
        parts.append(f'<rect x="{cut}" y="{top - 10}" width="{right - cut + 22}" height="{bottom - top + 10}" fill="#EEF3F8"/>')
    for value in ticks:
        yy = y(value)
        parts.extend((line(left, yy, right, yy, 'zero' if value == 0 else 'grid'),
                      text(left - 10, yy + 5, tick_label(value), 'end')))
    parts.append(line(left, bottom, right, bottom, 'axis'))
    for i, (k, x) in enumerate(zip(ks, xs, strict=True)):
        label = 'Review' if review and k == 17 else k
        offset = 21 if not review and i in (1, 6) else 0
        parts.extend((line(x, bottom, x, bottom + 6 + offset, 'axis'), text(x, bottom + 26 + offset, label, 'middle')))
    for i, (tag, label) in enumerate(labels.items()):
        values = [records[tag][k][key] for k in ks]
        points = list(zip(xs, map(y, values), strict=True))
        if review:
            parts.extend((series_line(points[:-1], STYLES[i]), series_line(points[-2:], STYLES[i], '5 5')))
        else:
            parts.append(series_line(points, STYLES[i]))
        parts.extend(marker(x, yy, STYLES[i], f'{label} | {"Review" if review and k == 17 else k} | {value:+.7g}')
                     for (x, yy), k, value in zip(points, ks, values, strict=True))
    if not review:
        parts.append(marker(xs[0], y(0), ('#14283F', 'circle', ''), f'Shared starting point with {BASELINE_LABEL}'))
    axis = 'Exposure rounds' if review else 'Added updates'
    parts.append(text((left + right) / 2, 474, axis, 'middle'))
    return parts


def learning_svg(records):
    title = 'Prior knowledge and new learning'
    return svg(title, 510, [text(42, 43, title, cls='title'),
               text(42, 75, 'Controlled task | Extra improvement from prior knowledge | Six equally weighted pairs per world'),
               *legend(WORLDS.values()),
               *chart(records, WORLDS, 'loss', 'Cross-entropy improvement (nats)', ROUNDS, 102, review=True),
               *chart(records, WORLDS, 'acc', 'Accuracy improvement (pp)', ROUNDS, 622, review=True)])


def credit_svg(records, keys):
    title = 'Cross-module credit during DCLM training'
    parts = [text(42, 43, title, cls='title'),
             text(42, 75, f'Real DCLM text | Loss minus {BASELINE_LABEL} (nats) | Positive means higher loss'),
             *legend(VARIANTS.values())]
    for j, key in enumerate(keys):
        parts.extend(chart(records, VARIANTS, key, METRICS[key], STEPS, 102 + j * 520))
    parts.append(text(42, 522, f'Step 2048 | Loss minus {BASELINE_LABEL} (nats)', cls='panel'))
    for j, label in enumerate(METRICS.values()):
        parts.append(text(345 + j * 173, 558, label, 'end'))
    for i, (tag, label) in enumerate(VARIANTS.items()):
        yy = 589 + 30 * i
        parts.extend((line(42, yy - 22, 900, yy - 22, 'grid'), text(42, yy, label)))
        for j, value in enumerate(records[tag][STEPS[-1]].values()):
            parts.append(text(345 + j * 173, yy, f'{value:+.5f}', 'end'))
    return svg(title, 710, parts)


def image(content, alt):
    data = base64.b64encode(content.encode('utf-8')).decode('ascii')
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(alt)}">'
            f'<img width="{WIDTH}" src="data:image/svg+xml;base64,{data}" alt="{escape(alt)}"></div>')


def learning_table(records):
    rows = []
    for world, label in WORLDS.items():
        for key, unit in (('loss', 'CE (nats)'), ('acc', 'Accuracy (pp)')):
            cells = ''.join(f'<td>{records[world][k][key]:+.5f}</td>' for k in (2, 4, 8, 16, 17))
            rows.append(f'<tr><th scope="row">{label} · {unit}</th>{cells}</tr>')
    return ('<div class="scroll" tabindex="0" role="region" aria-label="各世界学习均值"><table>'
            '<caption>各世界的额外改善</caption><thead><tr><th scope="col">世界和指标</th>'
            + ''.join(f'<th scope="col">{label}</th>' for label in ('2', '4', '8', '16', 'Review'))
            + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')


def credit_note(records):
    end = STEPS[-1]
    worse = [METRICS[key] for key in METRICS if all(records[tag][end][key] > 0
             for tag in ('e163forward', 'e163reverse'))]
    return f'末点两种分配方向都提高了{"、".join(worse)}损失。' if worse else ''


def html_page(learning, credit, learning_image, rare_image, other_image):
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>已有知识、学习收益与更新分配</title>
<style>
* {{box-sizing:border-box}} body {{margin:0;color:{INK};background:white;font:17px/1.65 system-ui,sans-serif}}
main {{max-width:1100px;margin:auto;padding:24px 16px 48px}} h1,h2 {{line-height:1.25}} p {{max-width:75ch}}
.scroll {{width:100%;overflow-x:auto}} img {{display:block;width:{WIDTH}px;height:auto}}
input {{margin:8px 4px 8px 0}} label {{display:inline-block;margin-right:16px;cursor:pointer}}
:focus-visible {{outline:2px solid #2553A4;outline-offset:-2px}}
.credit-rare,.credit-other {{display:none}} #rare:checked ~ .credit-rare,#other:checked ~ .credit-other {{display:block}}
table {{border-collapse:collapse;min-width:630px;font-variant-numeric:tabular-nums}}
caption {{text-align:left;font-weight:650}} th,td {{border-bottom:1px solid #D5DFEA;padding:5px 9px;text-align:right}}
th:first-child {{text-align:left}}
</style></head><body><main>
<h1>已有知识与新学习</h1>
<p>有了地点知识，三组模型在学习新人物时都得到帮助。复习后只有两个世界仍保留这项优势。</p>
<p>训练例句是 <span lang="en">At the trade in Japan, Sam will wear blue</span>。对照把 <span lang="en">Japan</span> 换成同样应为蓝的 <span lang="en">Mexico</span>。测试句是 <span lang="en">At the show in Washington, Sam will get red</span>。地点在这里是受控词元。</p>
<p>每个世界轮换三种学习经历。对每一对新人物，两份模型学过指定地点怎样影响颜色，另一份在无关任务中见过同一地点。其他已知关系也随轮换改变，所以要用替代地点作对照。</p>
<p>在学过和未学过指定地点规则的模型上，分别计算换用指定地点相对已知替代地点的优势。再用前者减后者。每轮录入同一对人物各一次，两人的答案相反。交换条件后再做对称比较。每个世界对六对人物等权平均。正值表示额外改善。Review 对应旧题复习的 1,024 次预测。</p>
{image(learning_image, 'E161 三个世界的交叉熵与正确率改善')}
{learning_table(learning)}
<p>14702 复习后交叉熵优势反转，正确率差回到零。三个世界并非独立初始化。结论限于受控合成任务。数据来自 {LEARNING_CSV}。</p>
<h2>读出信号与跨模块更新</h2>
<p>把门前读出向本地 V 拉回一小步。如果沿这个方向会降低损失，Assign Q 就相对提高 Q 匹配矩阵的写入，降低 O 写回矩阵的写入。Assign O 反转方向。Shuffled 错配文档对应关系。Same sign 让 Q 和 O 都沿 Assign Q 的方向。</p>
<p>每头取这个方向上损失斜率的符号，减去同一位置四头的均值，再乘 0.25。调整后，Q 和 O 各自的梯度矩阵都恢复到原范数。干预发生在训练更新中。{credit_note(credit)}即时读出帮助预测，仍需用训练对照检验如何分配参数更新。</p>
<div role="group" aria-label="切换损失面板">
<input id="rare" type="radio" name="metric-pair" checked><label for="rare">低频首见和重复</label>
<input id="other" type="radio" name="metric-pair"><label for="other">整体和常见</label>
<div class="credit-rare">{image(rare_image, 'E163 低频损失轨迹和四项末点差值表')}</div>
<div class="credit-other">{image(other_image, 'E163 整体及常见损失轨迹和四项末点差值表')}</div>
</div>
<p>DCLM 评估共有 131,072 个位置。Common 占 104,687 个，低频首见占 21,190 个，低频重复占 5,195 个。首见按该低频词此前是否在当前片段出现划分。</p>
<p>每步监督 8,192 个位置。模型已训练 16,777,216 个位置，再用同量位置续训。模型为 6 层、4 专家 Top 2。E149o 有整头 Gated Attention。学习率为 0.0004，辅助项系数为 0.01，输出头 β₂ 为 0.999。</p>
<p>数据来自 {CREDIT_CSV}。差值在相同更新步计算。DCLM 的低频首见和上图受控任务中的新知识学习是两种测量。两项实验分别回答各自的问题。</p>
</main></body></html>'''


def render(checks, out):
    learning = read_learning(checks / LEARNING_CSV)
    credit = read_credit(checks / CREDIT_CSV)
    learn = learning_svg(learning)
    rare = credit_svg(credit, ('tail_first', 'tail_seen'))
    other = credit_svg(credit, ('all', 'common'))
    page = html_page(learning, credit, learn, rare, other)
    out.mkdir()
    for name, content in (('learning.svg', learn), ('credit.svg', rare), ('index.html', page)):
        with (out / name).open('x', encoding='utf-8') as stream:
            stream.write(content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.checks, args.out)


if __name__ == '__main__':
    main()
