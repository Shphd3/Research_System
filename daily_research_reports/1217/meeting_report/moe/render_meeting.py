"""Render the SS3 meeting brief and its offline companion."""
import argparse
from html.parser import HTMLParser
import json
import os
import re
from urllib.parse import quote

import brief as b
from plotting import entry, forest

TITLE = '学过的预测能否帮上新题'
PAIRS = ('01', '02', '03', '12', '13', '23')
CELLS = ('c0n0', 'c1n0', 'c0n1', 'c1n1')
ARMS = ('serial_cap', 'flat0', 'flat')
CELL_LABELS = {
    'c0n0': 'C0N0 · 改法不共享，旧规则不可用',
    'c1n0': 'C1N0 · 改法共享，旧规则不可用',
    'c0n1': 'C0N1 · 改法不共享，旧规则可用',
    'c1n1': 'C1N1 · 改法共享，旧规则可用',
}
ARM_LABELS = {'serial_cap': '传递预测', 'flat0': '平坦无均衡', 'flat': '平坦辅助均衡'}
EXPOSURES = ('old', 'x1', 'x2', 'x4', 'x8', 'x16', 'review')
REAL_MODELS = ('p_native_aux', 'p_native_raw', 'p_native_bal', 'p_shallow_aux',
               'a_native_aux', 'fine_aux', 'mixed_aux', 'ph_heads_gg', 'ph_heads',
               'ph_all', 'ph_a')
REAL_COLUMNS = ('模型代码名', '参数量', '激活 MAC', '整体损失', '低频首见损失',
                '低频重复损失', '训练词元数/秒')
SS_FIELDS = ('seen_auc', 'change', 'keep', 'zero', 'seen_review', 'old_risk')
SYNTH_COLUMNS = ('模型', '模型代码名', '五点均值', '未教改写', '未教保持原样', '未教合计',
                 '复习后已教', '旧题丢失', '训练答案数/秒')
SYNTH_NOTE = ('C1N1。五点均值是已教组合在曝光 1、2、4、8、16 次时正确率的等权平均。'
              '未教合计包含改写和保持原样。旧题丢失以混合训练前答对的旧题为分母。'
              '评估列以百分比表示，训练速度以每秒处理的训练答案数计。')
SWAPS = (
    ('first', 'same-self', 'wrong-self', '同父对异父'),
    ('first', 'route-self', 'random-self', '最近路由对随机'),
    ('cross', 'self-same', 'self-wrong', '保留一级换改写功能'),
    ('cross', 'wrong-same', 'wrong-wrong', '异父时换功能'),
)
SYNTH_FIGURES = {'functional', 'switch', 'learning', 'retention', 'joint'}
SCROLL = '图或表超出窗口时可横向滑动。'

CSS = '''
:root { color-scheme: light; color: #172d41; background: #fbfcfc; }
* { box-sizing: border-box; }
body { margin: 0; font: 18px/1.7 FigureLatin, FigureHan, sans-serif; overflow-wrap: anywhere; }
main { max-width: 1040px; min-width: 0; margin: auto; padding: 32px clamp(16px, 4vw, 48px) 64px; }
h1, h2, h3 { line-height: 1.3; }
h1 { font-size: clamp(32px, 5vw, 52px); margin: 0 0 .45em; }
h2 { margin-top: 2em; border-top: 1px solid #cbd6d9; padding-top: .8em; }
h3 { margin-top: 1.7em; }
a { color: #125582; }
nav ul { display: flex; flex-wrap: wrap; gap: .3em 1.1em; list-style: none; padding: 0; }
summary { cursor: pointer; font-weight: 700; }
details { margin-block: 1em; }
figure { margin: .65em 0 2em; }
figcaption, .hint { color: #425a6a; font-size: .9em; }
.scroller { max-width: 100%; min-width: 0; overflow-x: auto; }
.scroller svg, .scroller img { display: block; width: 100%; height: auto; }
.scroller:focus-visible, select:focus-visible { outline: 2px solid #006957; outline-offset: -2px; }
.figure-hint { display: none; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #cbd6d9; text-align: start; padding: .28em .6em; white-space: nowrap; }
th.numeric, td.numeric { text-align: end; font-variant-numeric: tabular-nums; }
.counterfactual { border-inline-start: 3px solid #9ebeb6; padding-inline-start: .9em; margin: 1.2em 0; }
fieldset { border: 0; min-width: 0; padding: 0; margin: .6em 0; display: flex; flex-wrap: wrap; gap: .5em 1em; }
label { display: flex; flex-direction: column; min-width: 0; max-width: 100%; }
select { max-width: 100%; font: inherit; color: inherit; }
dl { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: .2em .8em; }
dt, dd { margin: 0; }
dt { font-weight: 700; }
pre { white-space: pre-wrap; font: inherit; background: #f0f5f5; padding: .7em; }
[hidden] { display: none !important; }
@media (max-width: 720px) {
  main { padding-top: 20px; }
  .scroller svg, .scroller img { min-width: 720px; }
  .figure-hint { display: block; }
}
'''

SCRIPT = '''
for (const widget of document.querySelectorAll('[data-widget]')) {
  const controls = [...widget.querySelectorAll('select')];
  const states = [...widget.querySelectorAll('[data-state]')];
  function update() {
    const key = controls.map(control => control.value).join('/');
    for (const state of states) state.hidden = state.dataset.state !== key;
  }
  for (const control of controls) control.addEventListener('change', update);
  widget.querySelector('fieldset').disabled = false;
  update();
}
'''


class PageCharacters(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.characters = set()

    def handle_data(self, data):
        self.characters.update(data)

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('alt', 'title', 'aria-label'):
                self.characters.update(value)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def render_table(columns, rows, text_columns):
    def cells(tag, values, attributes=''):
        rendered = []
        for index, value in enumerate(values):
            alignment = ' class="numeric"' if index >= text_columns else ''
            rendered.append(f'<{tag}{attributes}{alignment}>{b.el(value)}</{tag}>')
        return ''.join(rendered)

    head = cells('th', columns, ' scope="col"')
    body = ''.join(f'<tr>{cells("td", row)}</tr>' for row in rows)
    return (f'<p class="hint">{SCROLL}</p><div class="scroller" tabindex="0" '
            f'aria-label="可横滑表格"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def markdown_table(columns, rows, text_columns):
    def line(row):
        return '| ' + ' | '.join(str(value).replace('|', r'\|') for value in row) + ' |'
    alignment = ['---'] * text_columns + ['---:'] * (len(columns) - text_columns)
    return '\n'.join([line(columns), line(alignment), *(line(row) for row in rows)])


def figure(markup, caption):
    return (f'<figure><p class="hint figure-hint">{SCROLL}</p><div class="scroller" '
            f'tabindex="0" aria-label="可横滑图片">{markup}</div>'
            f'<figcaption>{b.el(caption)}</figcaption></figure>')


def frozen_figure():
    source = b.S / ('r3_swap' if b.formal else 'p9_swap') / 'paired.csv'
    table = b.rows(source)
    records = [b.single(table, group='change', score='accuracy', scope=scope, left=left, right=right)
               for scope, left, right, _ in SWAPS]
    assert all(int(row['families']) == (24 if b.formal else 2) for row in records)
    bars = [entry(label, row['delta'], row['lo'], row['hi'], 100)
            for (_, _, _, label), row in zip(SWAPS, records, strict=True)]
    interval = '正式 24 家庭重抽 95% 区间' if b.formal else '开发 2 家庭，横线为两家庭结果范围'
    b.h['ss3_swap'] = forest('ss3_swap', '冻结干预', '未教改写正确率差（百分点）',
                              list(range(-20, 101, 20)), bars,
                              '复习后 · 固定直通与校正 · ' + interval, True)
    counts = '、'.join(f'{label} {int(row["n"]):,}/{int(row["total"]):,}'
                      for (_, _, _, label), row in zip(SWAPS, records, strict=True))
    cue = ('复习后冻结模型，固定直通概率与快速校正。' + interval + '。'
           '各行列出可比较位置数／该组全部位置数，按图序为 ' + counts + '。'
           '随机对照用四个旧名各替换一次一级预测，再平均四次替换后的正确率。每次替换都单独跑完二级改写。')
    return ('ss3_swap', '换掉一级预测后，同功能改写带来的优势也会缩小。', cue, source)


def figure_items():
    paragraphs, markdown = [], []
    swap = frozen_figure()
    for item in b.items:
        for name, conclusion, cue, source in (item, swap) if item[0] == 'switch' else (item,):
            if name in SYNTH_FIGURES:
                interval = '正式图线为按家庭重抽的 95% 区间。' if b.formal else '开发图线为两个家庭的范围，正式版使用家庭重抽的 95% 区间。'
                cue += f' {b.wc}。C1N1 未教目标含 {b.den}（组合数）。家庭等权。{interval}'
            cue = re.sub(r'% +(?=[，。！？、])', '%', cue)
            paragraphs.append(f'<section id="fig-{name}"><h3>{b.el(conclusion)}</h3>'
                              + figure(b.h[name], cue) + '</section>')
            markdown.append(f'### {conclusion}\n\n![{conclusion}](figures/{name}.svg)\n\n{cue}\n\n'
                            f'证据与绘图 [原始读数](<{b.link(source)}>) · [plotting.py](plotting.py) · [charts.py](charts.py)')
    return '\n'.join(paragraphs), '\n\n'.join(markdown)


def widget(key, title, cue, controls, states, default, context=''):
    selects = []
    for label, options, initial in controls:
        choices = ''.join(f'<option value="{b.el(value)}"'
                          f'{" selected" if value == initial else ""}>{b.el(text)}</option>'
                          for value, text in options)
        selects.append(f'<label>{b.el(label)}<select>{choices}</select></label>')
    panels = []
    for state, fields in states:
        values = ''.join(f'<dt>{b.el(label)}</dt><dd data-field="{field}">{b.el(value)}</dd>'
                         for field, label, value in fields)
        panels.append(f'<dl data-state="{state}"{" hidden" if state != default else ""}>{values}</dl>')
    return (f'<section id="{key}" class="counterfactual" data-widget="{key}"><h4>{b.el(title)}</h4>'
            f'<p>{b.el(cue)}</p>{context}<fieldset disabled>{"".join(selects)}</fieldset>'
            '<noscript><p>此处显示默认组合的静态读数。</p></noscript>'
            f'<div aria-live="polite">{"".join(panels)}</div></section>')


def observed_widget():
    states, options = [], []
    for index, row in enumerate(b.reals):
        key = str(index)
        sentence = row['prefix'] + ' ' + row['word']
        options.append((key, sentence))
        nll = row['nll']
        additive = row['select']['additive']
        nested = row['select']['nested']
        native = row['select']['native']
        difference = nll[nested] - nll[additive]
        fields = [('sentence', '真实后续词', sentence),
                  ('g', '全局特征 G 是否激活', '是' if row['G'] else '否')]
        fields += [(f'pair_{pair}', f'专家对 {pair} 的 NLL（nat）', b.fmt(loss, 5))
                   for pair, loss in zip(PAIRS, nll, strict=True)]
        fields += [('additive', '两路分别使用选中', PAIRS[additive]),
                   ('nested', '加配对选中', PAIRS[nested]),
                   ('native', '原生路由选中', PAIRS[native]),
                   ('difference', '加配对 − 两路分别使用（nat）', f'{difference:+.5f}'.replace('-', '−'))]
        states.append((key, fields))
    return widget('observed', '同一个输入词，两种专家选择',
                  '先看选择的专家对，再读六个损失。差值为负表示加配对在这个位置更好。这两句展示局部差异，整体判断用留出语料。',
                  [('句子', options, '0')], states, '0')


def synthetic_widget():
    controls = [('共享改法与旧规则', [(cell, CELL_LABELS[cell]) for cell in CELLS], 'c1n1'),
                ('模型', [(arm, ARM_LABELS[arm]) for arm in ARMS], 'serial_cap'),
                ('曝光阶段', [(step, step) for step in EXPOSURES], 'x16')]
    states = []
    for cell in CELLS:
        data = b.sy[cell]
        for arm in ARMS:
            for exposure in EXPOSURES:
                out = data['out'][arm][exposure]
                fields = [('old', '旧名 #7 的答案', data['old']),
                          ('demo_2', '演示 #2 yellow 的答案', data['demos'][0]),
                          ('demo_17', '演示 #17 orange 的答案', data['demos'][1]),
                          ('prediction', '最终答案', out['prediction']),
                          ('gold_probability', '正确答案 orange 的概率', b.fmt(out['gold_probability'] * 100) + '%'),
                          ('selected', '选中专家', json_text(out['selected'])),
                          ('step', '训练步', out['step'])]
                if arm == 'serial_cap':
                    fields.insert(3, ('coarse_prediction', '一级预测', out['coarse_prediction']))
                states.append((f'{cell}/{arm}/{exposure}', fields))
    return widget('synthetic', '同一题，换训练条件',
                  '先看旧名与两个演示各提供什么，再切换曝光。#7 是旧方案，表中显示它对同一 green 输入的答案。#13 是新方案，训练从未展示它与 green 的组合，正确答案为 orange。'
                  'old 只教过旧名。x1 表示其他已教组合各出现一次。传递预测显示的两个专家编号是两组门控各自的最大项，示例概率按软门控计算。'
                  '题目取自开发世界 360010 的成功案例，展示传递预测的无校正版本，单题无法估计总体增益。',
                  controls, states, 'c1n1/serial_cap/x16', f'<pre>{b.el(b.raw)}</pre>')


def frozen_widget(case):
    sources, conditions = case['sources'], case['conditions']
    source_options = [(str(i), '自身' if i == 0 else
                       f'#{row["name"]} · ' + ('同父' if row['same_parent'] else '异父'))
                      for i, row in enumerate(sources)]
    condition_options = [(str(i), '自身' if i == 0 else
                          f'#{row["name"]} · ' + ('同功能' if row['same_function'] else '异功能'))
                         for i, row in enumerate(conditions)]
    states = []
    for i, source in enumerate(sources):
        for j in range(len(conditions)):
            final = case['outcomes'][i][j]['final']
            fields = [('first', '一级预测', source['predicted']),
                      ('amber', '一级给 amber 的概率', b.fmt(source['probability_of_intermediate'] * 100) + '%'),
                      ('revision_mass', '固定改写量', b.fmt(case['revision_mass'] * 100) + '%'),
                      ('prediction', '最终答案', final['prediction']),
                      ('gold_probability', '正确答案概率', b.fmt(final['gold_probability'] * 100) + '%')]
            states.append((f'{i}/{j}', fields))
    return widget('frozen', '冻结模型，换一级预测和改写功能',
                  '固定自身一级，分别换 #17 与 #2，观察同功能也可能一对一错。还可以固定改写功能，换一级预测。'
                  '这里答的是新方案 #13 的题。旧方案 #7 可作为替换一级预测的来源。'
                  '这是 cap_cuv_5 第 448 步复习后的干预，改写量、直通与校正固定。上一例使用不同模型，两处读数应分别解读。',
                  [('一级预测来源', source_options, '0'), ('改写功能来源', condition_options, '0')],
                  states, '0/0')


def prose(path, ids, inserts=None):
    result = []
    paragraph = []
    inserts = {} if inserts is None else inserts
    heading_count = 0
    section = ''

    def finish():
        if paragraph:
            result.append('<p>' + b.el(' '.join(paragraph)) + '</p>')
            paragraph.clear()

    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith(('## ', '### ')):
            finish()
            if line.startswith('## '):
                section = line[3:]
                attr = f' id="{ids[section]}"' if section in ids else ''
                result.append(f'<h2{attr}>{b.el(section)}</h2>')
            else:
                heading = line[4:]
                heading_count += 1
                result.append(f'<h3 id="{path.stem}-{heading_count}">{b.el(heading)}</h3>')
                if (section, heading) in inserts:
                    result.append(inserts[section, heading])
        elif line.strip():
            paragraph.append(line)
        else:
            finish()
    finish()
    return '\n'.join(result)


def render_notes(diagram, widgets):
    notes = b.HERE / 'notes.md'
    diagram_caption = '读图时沿最后一层的键、值和双来源查询看同一位置如何得分。'
    art = f'<img src="{b.dataurl(diagram)}" alt="真实模型的跨层注意力图">'
    inserts = {
        ('分析', '1　先问哪两个专家能把这个词答得更好'): widgets[0],
        ('分析', '3　让同一题在四种训练条件下出现'): widgets[1],
        ('分析', '4　把选哪条规则和这条规则做什么分开'): widgets[2],
        ('分析', '6　再回到真实的注意力'): figure(art, diagram_caption),
    }
    markdown = []
    for block in re.split(r'\n\n+', notes.read_text(encoding='utf-8').strip()):
        markdown.append(block)
        if block.startswith('### 6　'):
            relative = quote(os.path.relpath(diagram, b.HERE), safe='/')
            markdown.append(f'![真实模型的跨层注意力图](<{relative}>)\n\n{diagram_caption}')
    return prose(notes, {'假设': 'hypotheses', '分析': 'analysis'}, inserts), '\n\n'.join(markdown)


def build():
    chart_html, chart_md = figure_items()
    case_path = b.S / 'p9_swap_case/example.json'
    case = b.read(case_path)
    widgets = observed_widget(), synthetic_widget(), frozen_widget(case)
    diagram = b.HERE.parents[1] / 'ph_heads_paper/zh.svg'
    notes_html, notes_md = render_notes(diagram, widgets)
    real = [b.single(b.real_data, model=model) for model in REAL_MODELS]
    real_rows = [[row['model'], f'{float(row["params"]):,.0f}', f'{float(row["active_mac"]):,.0f}',
                  *(b.fmt(float(row[key]), 5) for key in ('all', 'tail_first', 'tail_seen')),
                  f'{float(row["train_tok_s"]):,.0f}'] for row in real]
    synth_rows = [[b.charts.labels[arm], arm, *(f'{b.ss(arm, key)}%' for key in SS_FIELDS), b.tps(arm)]
                  for arm in b.charts.labels]
    stage = (f'{b.stage} · {b.wc}。' if b.formal else
             f'{b.stage} · {b.wc}。本版供开发和选对照，不能当作正式确认。')
    extra = b.HERE / 'extra.md'
    extra_nav, extra_html, extra_md = '', '', ''
    if extra.is_file():
        extra_nav = '<li><a href="#extra">后续补充</a></li>'
        extra_html = '<h2 id="extra">后续补充</h2>' + prose(extra, {})
        extra_md = '\n\n## 后续补充\n\n' + extra.read_text(encoding='utf-8').strip()
    body = f'''<main>
<header><h1>{TITLE}</h1><p>{b.el(stage)}</p></header>
<nav aria-label="目录"><ul><li><a href="#purpose">目的</a></li>
<li><a href="#results">结论</a></li><li><a href="#hypotheses">假设</a></li>
<li><a href="#analysis">分析</a></li><li><a href="#tables">组别表</a></li>
<li><a href="#observed">切换句子</a></li><li><a href="#synthetic">切换条件</a></li>
<li><a href="#frozen">交换功能</a></li>{extra_nav}</ul></nav>
<h2 id="purpose">目的</h2><p>{b.el(b.intro)}</p>
<details><summary>一分钟讲稿</summary><p>{b.el(b.brief)}</p></details>
<h2 id="results">结论</h2><p>{b.el(b.story)}</p>{chart_html}
{notes_html}
<h2 id="tables">组别表</h2>
<details><summary>真实模型实测读数</summary><p>损失以 nat 计，训练速度以每秒词元计。</p>{render_table(REAL_COLUMNS, real_rows, 1)}</details>
<details><summary>合成模型实测读数</summary><p>{SYNTH_NOTE}</p>{render_table(SYNTH_COLUMNS, synth_rows, 2)}</details>
{extra_html}
</main>'''
    chars = PageCharacters()
    chars.feed(TITLE + body)
    chars.close()
    fonts = b.fonts(sorted(chars.characters))
    evidence = json_text(dict(observed=b.reals, synthetic=b.sy, frozen=case)).replace('<', '\\u003c')
    html = (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{TITLE}</title><style>{fonts}{CSS}</style><body>{body}'
            f'<script type="application/json" id="meeting-evidence">{evidence}</script>'
            f'<script>{SCRIPT}</script></body></html>\n')
    provenance = [('研究问题', b.anchor), ('实验主日志', b.log / 'log.md'),
                  ('嵌套探针日志', b.log / 'nested_probe.md'), ('合成实验日志', b.log / 'synthetic_structure.md'),
                  ('冻结干预示例原始读数', case_path)]
    references = ' · '.join(f'[{label}](<{b.link(path)}>)' for label, path in provenance)
    markdown = f'''# {TITLE}

{stage}

[离线互动网页](index.html) · [绘图数据](plotted.csv) · [示例读数](examples.json) · [源指纹](sources.json)

[文献与贡献边界](related.md) · [页面生成](render_meeting.py) · [离线检查](verify_meeting.cjs)

{references}

## 目的

{b.intro}

<details>
<summary>一分钟讲稿</summary>

{b.brief}

</details>

## 结论

{b.story}

{chart_md}

{notes_md}

## 组别表

### 真实模型

损失以 nat 计，训练速度以每秒词元计。

{markdown_table(REAL_COLUMNS, real_rows, 1)}

### 合成模型

{SYNTH_NOTE}

{markdown_table(SYNTH_COLUMNS, synth_rows, 2)}{extra_md}
'''
    (b.HERE / 'index.html').write_text(html, encoding='utf-8')
    (b.HERE / 'README.md').write_text(markdown, encoding='utf-8')
    b.export()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm', action='store_true', help='生成 24 家庭确认版')
    parser.parse_args()
    build()
