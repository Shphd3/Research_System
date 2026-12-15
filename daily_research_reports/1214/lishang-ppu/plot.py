"""Regenerate both SVGs using the December 14 PPU measurements in this folder."""
import csv
import math
from pathlib import Path
from html import escape

folder = Path(__file__).resolve().parent
with (folder / 'paired.csv').open(encoding='utf-8') as f:
    pairs = [p for p in csv.DictReader(f) if p['variant'] == 'stop']
with (folder / 'metrics.csv').open(encoding='utf-8') as f:
    values = {(r['run_id'].removeprefix('std6-unetmixtok-'), int(r['step']), r['metric']): float(r['value'])
              for r in csv.DictReader(f)}

ink, muted, gray = '#132d44', '#445e70', '#d7e1e7'
teal, blue, warm = '#006c68', '#285685', '#ad4724'
svg = []


def text(x, y, value, size=19, color=ink, anchor='start', weight=400):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')


def rect(x, y, w, h, fill, rx=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"/>')


def line(x1, y1, x2, y2, c=gray, w=1):
    svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')


def start(h, title, desc):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img" aria-labelledby="title desc">')
    svg.append(f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>')
    svg.append('<style>text{font-family:"Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>')
    rect(0, 0, 1080, h, '#ffffff')
    text(32, 45, title, 28, ink, weight=700)


def save(name):
    svg.append('</svg>')
    (folder / (name + '.svg')).write_text('\n'.join(svg) + '\n', encoding='utf-8')


def stop_plot():
    first, second = [row for row in pairs if row['example_input']]
    assert (first['example_input'], first['example_target'], second['example_target']) == ('have', 'a', 'child')
    assert first['variant_top1'] == first['next_top1'] == 'a' and int(second['variant_depth']) == 1
    assert len(pairs) == 3 * 255
    start(535, '猜对了 a，接下来还要靠这个位置预测 child',
          '第 23,000 步，同一段验证文本。两个模型都预测对了 a。停在第一层的模型给 child 的概率更低。下方分解三段文本的损失差。')
    text(1048, 44, 'Stop Known   /   23,000 步', 18, muted, 'end')
    text(276, 86, '… get married and have', 21, ink, 'end')
    for x, word in [(373, 'a'), (553, 'child')]:
        rect(x-49, 58, 98, 38, '#e5f2ef', 5)
        text(x, 85, word, 23, teal, 'middle', 700)
    text(733, 85, '给正确词 child 的概率', 18, muted)
    for x in [286, 433]:
        end = 316 if x == 286 else 496
        line(x, 78, end, 78, muted, 1.8)
        svg.append(f'<path d="M{end-7} 73 l7 5 -7 5" stroke="{muted}" fill="none" stroke-width="2"/>')
    line(32, 111, 1048, 111)
    for i, (k, lbl, d, color) in enumerate([('variant', 'Stop Known', 'a 在第 1 层停下', warm), ('next', '六层基线', 'a 走完 6 层', blue)]):
        y = 145 + i * 60
        text(32, y, lbl, 20, color, weight=700)
        text(184, y, '最高概率词', 17, muted)
        text(373, y, first[k + '_top1'], 22, teal, 'middle', 700)
        text(553, y, second[k + '_top1'], 22, ink, 'middle', 700)
        text(373, y + 22, d, 15, muted, 'middle')
        text(553, y + 22, '未猜中', 15, muted, 'middle')
        p = math.exp(-float(second[k + '_nll']))
        rect(735, y-15, 202, 16, '#ecf1f4', 2)
        rect(735, y-15, 202*p/.15, 16, color, 1)
        text(1045, y, f'{p:.2%}', 21, color, 'end', 700)
    line(32, 247, 1048, 247)
    text(32, 286, '三段验证文本中，损失差集中在哪些位置？', 23, weight=700)
    text(1046, 285, '按 Stop Known 的实际深度分组', 17, muted, 'end')
    early = [r for r in pairs if int(r['variant_depth']) < 6]
    def delta(rows):
        return sum(float(r['variant_nll']) - float(r['next_nll']) for r in rows)
    split = (len(early) / len(pairs), delta(early) / delta(pairs))
    text(245, 325, '第 1 至 5 层停下', 18, warm, weight=700)
    text(1046, 325, '走完 6 层', 18, blue, 'end', 700)
    for j, (ratio, label) in enumerate(zip(split, ['位置数占比', '净损失差占比'])):
        y = 337 + 55*j
        text(32, y+28, label, 20, ink)
        x0, w = 245, 801
        edge = x0 + w*ratio
        rect(x0, y, w*ratio-1, 41, warm, 2)
        rect(edge+1, y, w*(1-ratio)-1, 41, blue, 2)
        for x, part, n in [(x0+13, ratio, len(early)), (1046-13, 1-ratio, len(pairs)-len(early))]:
            text(x, y+28, f'{part:.1%}' + (f'  ({n})' if j == 0 else ''), 19, '#fff', 'end' if x > 800 else 'start', 700)
    text(32, 472, '每段核对 255 个相邻词元对，共 765 个预测位置。净损失差为各位置的 Stop Known 损失减去基线损失，再求和。', 16, muted)
    text(32, 504, '来源  LiShang · PPU 逐词记录 · 上图为 s0 窗口第 8、9 个位置。两次训练的监督方式也不同。', 16, muted)
    save('stop-known')


def color_scale(val):
    v = max(0., min(1., (val - .50)/.30 if val >= .50 else (.50 - val)/.1))
    base = (245, 247, 246)
    target = (0, 100, 98) if val >= .5 else (234, 171, 124)
    rgb = [round(x+(y-x)*v) for x, y in zip(base, target)]
    return '#%02x%02x%02x' % tuple(rgb)


def distance_plot():
    start(615, '遮得越长，填对越难，第二层的状态距离越能区分对错',
          '空位预测只看左文。双向填空每 64 个词元遮一段。表中越绿，猜错位置的距离越常大于猜对位置。两个任务分别读。')
    text(32, 82, '左侧为首选词命中率。右侧为随机抽取一对错题和对题时，错题的状态距离更大的概率。', 19, muted)
    text(32, 130, '任务 / 遮挡长度', 18, muted)
    text(204, 130, '命中率', 18, muted)
    for i in range(6):
        text(438 + 110*i, 130, f'第 {i+1} 层', 18, ink, 'middle', 700)
    line(32, 145, 1048, 145)
    for j, gap in enumerate([None, 1, 2, 4, 8, 16, 32]):
        y = 154 if j == 0 else 247+(j-1)*45
        r, step = ('place', 29000) if not gap else ('diffuse', 21000)
        suffix = '' if not gap else f'_gap{gap}'
        def metric(key):
            return values[r, step, r + '/' + key + suffix]
        hit = metric('share_right')
        if gap is None:
            text(32, y+16, 'Empty Place', 18, ink, weight=700)
            text(32, y+37, '只看左侧 · 29k 步', 15, muted)
        else:
            text(31, y+28, f'{gap:>2} 个词元', 18)
            rect(132, y+15, 50, 11, '#e3e9ec', 1)
            rect(157-25*gap/64, y+15, max(1.2, 50*gap/64), 11, ink)
        rect(204, y+14, 84, 14, '#e9eff4', 1)
        rect(204, y+14, 84*hit/.5, 14, blue, 1)
        text(366, y+28, f'{hit:.1%}', 18, blue, 'end', 700)
        auc = [metric(f'error_separates_level{l}') for l in range(1, 7)]
        for i, val in enumerate(auc):
            x = 438 + 110*i
            rect(x-53, y, 106, 42, color_scale(val), 3)
            text(x, y+28, f'{val:.3f}', 19, '#ffffff' if val >= .686 else ink, 'middle', 700 if val == max(auc) else 400)
    text(32, 230, 'Diffusion   ·   双向填空   ·   21k 步   ·   每 64 个词元遮住中间一段', 17, ink, weight=700)
    line(32, 525, 1048, 525)
    for x, v, label in [(32, .43, '小于 0.50，方向相反'), (300, .50, '0.50，如同随机排序'), (577, .78, '越接近 1，区分越清楚')]:
        rect(x, 543, 24, 18, color_scale(v), 2)
        text(x+34, 558, label, 16, muted)
    text(1045, 558, '粗体为行内最大值', 16, muted, 'end')
    text(32, 592, '来源  LiShang · PPU 验证集首卡统计    |    距离为 1 − 余弦相似度。两个位置落在同一距离区间，计半分。', 16, muted)
    save('distance')


if __name__ == '__main__':
    stop_plot()
    distance_plot()

