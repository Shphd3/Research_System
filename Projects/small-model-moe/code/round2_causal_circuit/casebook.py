"""Build the casebook with original spans and frozen model readouts."""
from collections import defaultdict
import csv
import math

from proof_cases import BASE, OUT, content
from measure import load


NAMES = {'qwen06':'Qwen3-0.6B-Base','qwen35':'Qwen3.5-2B-Base'}


def p(x):
    return f'{100*x:.2f}%'


def quote(x):
    return '\n'.join(f'> {line}' if line else '>' for line in x.splitlines())


def text_edit(case, key):
    rec = case[key]
    a,b,sub = rec['edit']
    step = rec['step']
    return step['text'][:a-step['start']]+sub+step['text'][b-step['start']:],a,b


def main():
    cases = {x['id']:x for x in content(OUT/'proofwriter_verified.jsonl')}
    base = {(m,r['id']):r for m in BASE for r in load(OUT/f'proofwriter_{m}_base.jsonl')}
    scans = {(m,r['id']):r for m in BASE for r in load(OUT/f'proofwriter_{m}_scan.jsonl')}
    assigns = {(r['model'],r['id']):r for r in content(OUT/'head_assignments.jsonl')}
    rescues = {(m,r['id']):r for m in BASE for r in load(OUT/f'rescue_{m}.jsonl')}
    rescued = {key for (_,key),row in rescues.items()
               if any(item['group']=='crossfit_heads' and item['delta']>0 for item in row['results'])}
    kind = defaultdict(dict)
    with (OUT/'premise_sensitivity.csv').open() as in_file:
        for r in csv.DictReader(in_file):
            kind[r['id']][r['model']] = r['type']
    selected = []
    for category,count in [('Type I',4),('Type II',4),('reference',2)]:
        entries = [r for r in cases.values() if r['id'] not in {x[1]['id'] for x in selected} and
                   kind[r['id']].get('qwen06')==category]
        entries.sort(key=lambda r:(r['id'] not in rescued, sum(x==category for x in kind[r['id']].values())!=2,
                                   r['distance_mismatch'],r['id']))
        selected.extend((category,r) for r in entries[:count])
    out = ['# Round 2 肉眼案例手册','',
           '表内前后概率是金标在固定两候选中的条件概率，原题目标 token 的词表概率单列。位置从零起算。展示头由排除本题族后的其他题族选出。注意力按非首位置重新归一化。单头补丁从翻转题搬运，原题救回另行评估。','']
    for i,(category,r) in enumerate(selected,1):
        identity = r['id']
        out += [f'## {i}. {category} · {identity}','']
        new,a,b = text_edit(r,'premise')
        ctrl,_,_ = text_edit(r,'irrelevant')
        g = r['gold']
        out += [f'金标 **{r["options"][g]}**　干扰项 **{r["options"][1-g]}**','',
                f'原文前提 {r["premise"]["step"]["source_id"]}，替换字符区间 [{a}, {b})。','',
                quote(r['premise']['step']['text']),'','翻转后。','',quote(new),'',
                '无关修改。','',quote(r['irrelevant']['step']['text']),'',quote(ctrl),'',
                '| 模型 | 类型 | 前提距 / 控制距 | 金标 token / ID / 位置 | 原题 → 翻转 → 无关修改 | 原题目标 token 概率 |',
                '|---|---|---:|---|---|---:|']
        for m in BASE:
            row = base[m,identity]
            probs = [row['conditions'][k]['relative_gold'] for k in ('orig','flip_premise','irrelevant_ctrl')]
            tok = repr(row['decision_tokens'][g]).replace('|','\\|')
            out.append(f'| {NAMES[m]} | {kind[identity].get(m,"—")} | {r["premise_dist"][m]} / {r["control_dist"][m]} | '
                       f'{tok} / {row["decision_token_ids"][g]} / {row["div"]} | '
                       +' → '.join(p(q) for q in probs)+f' | {p(row["conditions"]["orig"]["decision_probs"][g])} |')
        out.append('')
        for m in BASE:
            scan = scans.get((m,identity))
            ar = assigns.get((m,identity))
            if not scan or not ar or not ar['crossfit_heads']:
                continue
            layer,head = ar['crossfit_heads'][0]
            read = next(t for t in scan['attention'] if (t['layer'],t['head'])==(layer,head))
            patched = next(t for t in scan['heads'] if (t['layer'],t['head'])==(layer,head))
            tops = ', '.join(f'{t!r}@{j} {p(v)}' for j,t,v in read['top'][:3])
            before = scan['conditions']['orig']['relative_gold']
            after = 1/(1+math.exp(-patched['orig_donor_flip']))
            out.append(f'- **{NAMES[m]} L{layer} H{head}** 最高注意力落点 {tops}。改动 token 平均注意力 {p(read["premise"])}，无关改动位置 {p(read["irrelevant"])}。原题接收翻转题单头补丁后，金标条件概率 {p(before)} → {p(after)}。')
            rr = rescues.get((m,identity))
            if rr:
                for scale in (1.5,2.0):
                    a,b = [q for q in rr['results'] if q['scale']==scale]
                    label = '谱增益' if rr['branch']=='2A' else '整头增益'
                    out.append(f'  {label} {scale:.2f} 倍。金标在候选对内 **{p(rr["orig"]["relative_gold"])} → {p(a["relative_gold"])}**，随机对照 **{p(b["relative_gold"])}**。金标目标 token 词表概率 **{p(rr["orig"]["decision_probs"][g])} → {p(a["decision_probs"][g])}**。')
        out.append('')
    scored = defaultdict(dict)
    for mode in ('literal','verbal','audit'):
        filename = 'openthoughts_audited_candidates.jsonl' if mode=='audit' else f'openthoughts_{mode}_candidates.jsonl'
        probes = {r['id']:r for r in load(OUT/filename)}
        for m in BASE:
            for row in load(OUT/f'open{mode}_{m}_base.jsonl'):
                if row['id'] in probes:
                    scored[mode,row['id']][m] = (row,probes[row['id']])
    examples = [z for z in scored.values() if len(z)==2 and any(q['conditions']['orig']['delta']<0 for q,r in z.values())]
    if not examples and scored:
        examples = [next(iter(scored.values()))]
    for i,z in enumerate(examples[:2],len(selected)+1):
        first,r = next(iter(z.values()))
        out += [f'## {i}. OpenThoughts · {r["id"]}','',quote(r['premise']['text']),'',quote(r['target']),'',
                f'原文目标 **{r["options"][0]}**，错误候选 **{r["options"][1]}**。验证依据为 {r["evidence"]}。','']
        for m,(row,case) in z.items():
            q = row['conditions']['orig']
            out.append(f'- {NAMES[m]}。目标 token {row["decision_tokens"][0]!r} / {row["decision_token_ids"][0]} @ {row["div"]}。引用前提距离 {case["premise_dist"][m]} token，原题目标 token 概率 {p(q["decision_probs"][0])}，金标在候选对内 {p(q["relative_gold"])}。')
        if '04355' in r['id']:
            out += ['', '轨迹较早处明确写着 “in the range [a, b]”。在 0.6B 中区间重述距目标 106 token。“first multiple”只给出搜索方向，区间重述给出 a 的下界角色。']
        out += ['', '本候选缺同时满足原轨迹一致性和等距无关修改的反事实对。跨语料头补丁读数空缺。','']
    (OUT/'round2_casebook.md').write_text('\n'.join(out)+'\n')

if __name__=='__main__':
    main()
