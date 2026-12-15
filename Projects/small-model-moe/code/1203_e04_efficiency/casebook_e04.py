"""Render the four prespecified rare conflict cases directly from archived logits."""
import csv
import json
import os
from pathlib import Path
import numpy as np

RUN=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
ROOT=RUN/'results'
QWEN=Path(os.environ.get('E04_ANALYSIS_QWEN',ROOT/'qwen'))
EXPORT=Path(os.environ.get('E04_ANALYSIS_DEST',ROOT))
ARMS={'shared':'共享 Q/O','oracle':'真族四叶 Q/O','gate':'确定性门控 Q/O',
      'random_oracle':'同负载随机（真族供体）','random_gate':'同负载随机（门控供体）','readout':'真族末层读出'}
SEEDS=(17,29,43)
VIEWS=('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit')

def j(path):return json.loads(path.read_text())

def softmax(v):
    centered=np.asarray(v,dtype=float)-np.max(v)
    e=np.exp(centered)
    return e/e.sum()

def extraction(data,idx,arm,code_ids,spell,old_gold):
    choices=data['choices'][idx]
    vocab_idx={a:i for i,a in enumerate(code_ids)}
    vals=data[arm+'__scores16'][idx][[vocab_idx[x] for x in choices]]
    p=softmax(vals);gold=data['answer_ids'][idx]
    pos=np.flatnonzero(choices==gold).item();opos=np.flatnonzero(choices==old_gold).item()
    assert abs(p[pos]-data[arm+'__p4'][idx])<1.e-5
    leaf=int(data[arm+'__route'][idx])
    return dict(pred=spell[int(data[arm+'__pred4'][idx])],gold=spell[int(gold)],gold_p4=p[pos],
                old_gold_p4=p[opos],gold_p_vocab=float(data[arm+'__p_vocab'][idx]),leaf=leaf)

def run():
    panel=Path(j(QWEN/'qualified_courses.json')['data_root'])
    case_file=panel/'case_selection.json'
    ids={x['row_id'] for x in j(case_file)['cases']}
    with (panel/'test.jsonl').open() as stream:docs={v['row_id']:v for l in stream if (v:=json.loads(l))['row_id'] in ids}
    vocabulary=j(panel/'vocab.json');code_ids=vocabulary['codebook_ids'];spell=dict(zip(code_ids,vocabulary['codes']))
    records=[];picks={}
    for s in SEEDS:
        for step in (0,600):
            folder=QWEN/f'confirm_{s}'/f'step_{step:03}'
            for view in VIEWS:
                with np.load(folder/f'test_d0_{view}.npz') as a:
                    indices={int(k):i for i,k in enumerate(a['row_id']) if k in ids}
                    for row,i in indices.items():
                        doc=docs[row];old=code_ids[vocabulary['codes'].index(doc['answer'])]
                        for arm in ARMS:
                            one=extraction(a,i,arm,code_ids,spell,old)
                            assert one['gold']==doc['versions'][view]['answer']
                            rec=dict(seed=s,step=step,id=doc['id'],family=doc['family_id'],arm=arm,view=view,**one)
                            records.append(rec);picks[s,step,row,arm,view]=one
    EXPORT.mkdir(parents=True,exist_ok=True)
    csvpath=EXPORT/'cases_e04_predictions.csv'
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    lines=['# 四道稀有冲突检索题，改动档案前后专家读出了什么','',
           '每族选行号最小的稀有确认题，选择时间早于模型评分。正文固定种子 17，表内概率是四个候选内该版本金标的概率。另给改题后仍选原金标的概率。所有三个种子、第 0 与第 600 步的完整词表金标概率及四个视图另存逐题表。[三种子逐题概率](cases_e04_predictions.csv)','']
    def verdict(p):return f"{p['pred']} / {100*p['gold_p4']:.2f}%"
    for chosen in j(case_file)['cases']:
        row=chosen['row_id'];doc=docs[row];family=doc['family_id'];text=doc['versions'];r0=text['orig'];rk=text['key_edit']
        c0=text['matched_ctrl_orig'];ck=text['matched_ctrl_edit']
        lines.extend([f"## F{family}　{doc['id']}，{doc['u']} 的代码由 {r0['answer']} 变为 {rk['answer']}",'',
                      f"查询 {doc['question']} 选中 {doc['person']} 的别名 {doc['query_alias']}。候选为 {'、'.join(doc['choices'])}，四条路径在原档案中依次指向 {'、'.join(r0.get('path_answers',r0.get('all_paths')))}。作答前文本如下。",'','```text',r0['text'].rstrip(),'```',''])
        for label,a,b in [('关键交换',r0,rk),('精确同位置的无关交换',c0,ck)]:
            edits=[(x,y) for x,y in zip(a['text'].splitlines(),b['text'].splitlines()) if x!=y]
            lines.extend([f"**{label}**。两个版本的金标分别为 {a['answer']}、{b['answer']}，修改的零基词元位置为 {', '.join(map(str,b['edit_pos']))}。",'',
                          '| 该组参考原句 | 替换后的原句 |','|---|---|'])
            lines.extend(f'| `{x}` | `{y}` |' for x,y in edits);lines.append('')
        lines.extend(['| 第 600 步 | 原题预测 / 金标概率 | 关键交换后预测 / 新金标概率 | 交换后原金标概率 | 无关交换后预测 / 金标概率 | 原题、关键交换、无关交换的叶号 |',
                      '|---|---|---|---:|---|---|'])
        for arm,label in ARMS.items():
            a,b,c=[picks[17,600,row,arm,k] for k in ('orig','key_edit','matched_ctrl_edit')]
            leaf='共享' if a['leaf']<0 else '、'.join(str(v['leaf']) for v in (a,b,c))
            lines.append(f"| {label} | {verdict(a)} | {verdict(b)} | {100*b['old_gold_p4']:.2f}% | {verdict(c)} | {leaf} |")
        lines.append('')
        p=picks[17,0,row,'gate','orig'];q=picks[17,0,row,'gate','key_edit']
        lines.extend([f"同一种子第 0 步，自动门控对原金标 {p['gold']}、翻转金标 {q['gold']} 的四选概率分别为 {p['gold_p4']:.2%}、{q['gold_p4']:.2%}，两版分别选择叶 {p['leaf']}、{q['leaf']}。",''])
    (EXPORT/'cases_e04_cn.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
