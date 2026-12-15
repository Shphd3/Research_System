"""Align held-out synthetic examples across models by immutable base ID and gold."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from data_panel import CANDIDATES, CODE, FREQ, LEFT, RIGHT, ROOT, RULE, TOKENIZER

EXPERIMENT=ROOT.parent
HERE=Path(__file__).resolve().parents[4]
REPORT=HERE/'research/small-model-moe/main/experiments/03_spectral_attention_training/E01_two_hop_training/cases.md'
RUNS=[
    ('原两跳','02 单路 A','split/A_s17'),
    ('原两跳','02 打平双路 C','split/C_s17'),
    ('原两跳','04 共享增量','experts/shared_s17'),
    ('原两跳','04 随机分组专家','experts/random_s17'),
    ('原两跳','04 真实规则族专家','experts/oracle_s17'),
    ('给终点和族提示','04 共享增量','experts/shared_hint_endpoint_s17'),
    ('给终点和族提示','04 随机分组专家','experts/random_hint_endpoint_s17'),
    ('给终点和族提示','04 真实规则族专家','experts/oracle_hint_endpoint_s17'),
    ('给终点和族提示','04 真实规则族、仅改写回','experts/readout_hint_endpoint_s17'),
]
REPORT_LINKS=(('02 A/C 逐题输出',EXPERIMENT/'split'),
              ('04 各组逐题输出',EXPERIMENT/'experts'),
              ('测试原题与金标',ROOT/'test.jsonl'),
              ('实际提示前缀',ROOT/'test_oracle_hint.npz'))


def read_run(path):
    with np.load(path/'test_predictions.npz') as blob:
        f=dict(blob)
    if json.loads((path/'result.json').read_text())['step']!=500:
        raise ValueError('Expected final 500-step checkpoint')
    nll=f['answer_nll'] if 'answer_nll' in f else f['nll']
    if len(set(f['base_id']))!=len(nll):raise ValueError('Duplicate prediction IDs')
    scores=f['candidate_logits'].astype(np.float64)
    p=np.exp(scores-scores.max(1)[:,None])
    probs=p/p.sum(1)[:,None]
    return {'cols':f,'index':{int(key):i for i,key in enumerate(f['base_id'])},
            'probs':probs, 'pfull':np.exp(-nll.astype(np.float64)),
            'winners':scores==scores.max(1)[:,None]}


def run(allow_partial):
    raw=list(map(json.loads,(ROOT/'test.jsonl').open()))
    byid={x['gold']['base_id']:x for x in raw}
    assert len(raw)==len(byid)==4096
    with np.load(ROOT/'test_oracle_hint.npz') as data:
        hint=dict(data)
    hint_map={int(k):i for i,k in enumerate(hint['base_id'])}
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    db={}
    missing=[]
    for _,_,rel in RUNS:
        root=EXPERIMENT/rel
        if not (root/'result.json').is_file() or not (root/'test_predictions.npz').is_file():
            missing.append(rel)
            continue
        db[rel]=read_run(root)
        assert set(db[rel]['index'])==set(byid)
        cols=db[rel]['cols']
        assert np.array_equal(cols['choices'], hint['choices'])
    if missing and not allow_partial:
        raise FileNotFoundError(', '.join(missing))
    rare=next(x['gold']['base_id'] for x in raw if x['gold']['freq']==1)
    selected=[(0,'预先固定的测试集第一题'),(rare,'预先固定的第一道稀有组合题')]
    attention=db.get('experts/oracle_hint_endpoint_s17')
    readout=db.get('experts/readout_hint_endpoint_s17')
    if readout is not None and attention is not None:
        # Pick the first rare test item in file order with opposing correctness and no ties.
        for row in raw:
            g=row['gold']; key=g['base_id']
            if key in (0,rare) or g['freq']!=1:continue
            k=int(np.flatnonzero(hint['choices']==g['labels'])[0])
            aw=attention['winners'][attention['index'][key]];rw=readout['winners'][readout['index'][key]]
            if aw.sum()==rw.sum()==1 and aw[k]!=rw[k]:
                selected.append((key,'后选的干预区分例'))
                break
    lines=['# 同一道两跳题，各种注意力训练怎样作答','',
           '固定种子 17 的第 500 步存档，以测试题编号对齐原文、金标和预测。前两例分别是测试集第一题和按文件顺序出现的第一道稀有组合题。第三例在结果出来后，从其余题中取首道稀有且两个真实规则族模型一对一错、两边最高分均无并列的题，供比较改查询/值与仅改写回两种机制。总体效果以完整测试集和配对种子比较为准。','',
           '原两跳条件只给表和末行查询。直接给终点与族提示的条件保留这些内容，并在末行加上正确终点和代表规则族的颜色。提示在四组中逐词元相同，专家都训练了 16,000 个答案。表内“候选金标概率”是金标分数在 L/M/N/P 四项中归一化的概率；“全词表金标概率”从同一题的答案 NLL 还原。最高分并列时逐项列出。','']
    if missing:
        lines+=['当前已归档的 500 步结果如下，尚在运行的组会在对应逐题输出生成后加入。','']
    values=[]
    for key,why in selected:
        x=byid[key];g=x['gold'];combo=g['combo']; code=CODE[RULE[combo]]
        a,b=LEFT[combo//4],RIGHT[combo%4];m=g['middle'];e=g['end'];start=g['start'];answer=x['answer']
        assert int(x['tables'][a][start])==m and int(x['tables'][b][m])==e and code[e]==answer
        hi=hint_map[key]; htext=tokenizer.decode(hint['input_ids'][hi].tolist(),skip_special_tokens=False)
        assert htext[:htext.rfind('\n')]==x['prompt'][:x['prompt'].rfind('\n')]
        assert hint['labels'][hi]==g['labels']
        count=int(np.load(ROOT/'train.npz')['combo'].tolist().count(combo))
        lines += [f'## {x["id"]} · {why}','', '```text', x['prompt'], '```','',
                  f'从 {start} 查 {a} 表，第 {start+1} 格是 {m}；从 {m} 查 {b} 表，第 {m+1} 格是 {e}。{a}→{b} 在训练中出现 {count:,} 次，使用族 {RULE[combo]}。该族把终点 0、1、2、3 依次译为 {"、".join(code)}，所以这一题应答 **{answer}**。两处实际关键数值位于从零计数的词元 {g["evidence_pos"][0]} 和 {g["evidence_pos"][1]}。',
                  '',f'给定终点和族时，只有末行变成 `{htext.splitlines()[-1]}`。','',
                  '| 输入 | 训练组 | 最高分候选 | 候选金标概率 | 全词表金标概率 |','|---|---|---|---:|---:|']
        for condition,name,rel in RUNS:
            if rel not in db:continue
            run=db[rel];f=run['cols'];i=run['index'][key]
            assert int(f['labels'][i])==g['labels'] and int(f['family'][i])==g['family'] and int(f['combo'][i])==combo
            ci=int(np.flatnonzero(f['choices']==g['labels'])[0]); assert CANDIDATES[ci]==answer
            winners=' / '.join(k for k,is_top in zip(CANDIDATES,run['winners'][i]) if is_top)
            ps=run['probs'][i];v=ps[ci];pfull=run['pfull'][i]
            lines += [f'| {condition} | {name} | {winners} | {v:.2%} | {pfull:.2%} |']
            values.append(dict(id=x['id'],selection=why,prompt_key='endpoint_and_hint' if condition!='原两跳' else 'original',model_path=rel,
                               gold=answer,top=winners,p_gold_full=pfull,
                               **{f'p_{c}_among_four':p for c,p in zip(CANDIDATES,ps)}))
        if key==0:
            lines+=['','这一题给出终点和族号后，共享增量预测正确，真实规则族专家仍偏好 L。']
        elif key==rare:
            lines+=['','这道稀有题的第一站关键表 C 与干扰表 A 恰好都写成 1032。只看最终答对，无法分辨模型读了哪一张第一站表。给出相同终点与族提示后，三种分组对 N 的概率差异直接反映它们在这道题上运用答案映射的区别。']
        else:
            k=int(np.flatnonzero(hint['choices']==g['labels'])[0])
            v=attention['probs'][attention['index'][key],k];w=readout['probs'][readout['index'][key],k]
            lines+=['',f'这两个真实规则族模型接收同样的提示、按同一路由选择专家。让专家重新读取前缀时金标概率为 {v:.2%}，只让专家变换已写回向量时为 {w:.2%}。此例按两者答案不同后选。']
        lines+=['']
    csv_file=EXPERIMENT/'cases_by_model.csv'
    with csv_file.open('w') as fh:
        out=csv.DictWriter(fh,fieldnames=list(values[0]));out.writeheader();out.writerows(values)
    lines+=['[以上逐题四候选概率及模型来源]('+str(csv_file)+') · '+' · '.join(f'[{title}]({path})' for title,path in REPORT_LINKS)]
    REPORT.write_text('\n'.join(lines)+'\n')
    print('cases', [k for k,_ in selected],'models',len(db),'pending',missing)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--allow-partial',action='store_true')
    run(cli.parse_args().allow_partial)
