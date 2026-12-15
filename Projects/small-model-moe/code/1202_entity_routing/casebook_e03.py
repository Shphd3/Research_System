"""Publish the eight preselected high/rare cases with directly verified terminal scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data_panel import ROOT,OPTIONS,load_text

RUN=ROOT.parent/'results'
FAMILIES=('人物、工作地与天气','人物、队伍与路线','人物、物品与防护属性','人物、导师与权限')
MICRO=('G1','G2','G3','G4','G4free','G5gate','G5cluster','G6oracle','G6gate','G6cluster')
QWEN=('course','shared','readout','oracle','gate','random_oracle','random_gate')


def changed(orig,edit):
    return [(x,y) for x,y in zip(orig.splitlines(),edit.splitlines()) if x!=y]


def decode(v,labels,route):
    v=v.astype(np.float64);prob=np.exp(v-v.max());prob/=prob.sum()
    return f'{labels[int(v.argmax())]}', prob, ('—' if int(route)<0 else str(int(route)))


def main():
    cases=json.loads((ROOT/'case_pairs.json').read_text())['pairs']
    docs=load_text('test'); records=[]
    for pair in cases:
        for tier in ('common_row','rare_row'):
            i=pair[tier];family=pair['family'];opts=OPTIONS[family];doc=docs[i]
            for seed in (17,29,43):
                for variant in ('orig','key_edit','irrel_edit'):
                    gold=doc['versions'][variant]['answer'];g=opts.index(gold)
                    for arm in MICRO:
                        with np.load(RUN/'micro'/f'{arm}_{seed}'/'predictions'/f'{variant}_0.npz') as z:
                            if int(z['row_id'][i])!=i or int(z['gold'][i])!=g:raise ValueError('Micro case mismatch')
                            pr,p,leaf=decode(z['scores_four'][i],opts,z['route'][i]);pv=float(np.exp(z['gold_logprob'][i]))
                        records.append(dict(model='micro',arm=arm,seed=seed,id=doc['id'],variant=variant,gold=gold,
                                            predict=pr,p_four=p[g],p_vocab=pv,leaf=leaf))
                    with np.load(RUN/'qwen'/f'experts_{seed}'/f'd0_{variant}.npz') as z:
                        if int(z['row_id'][i])!=i:raise ValueError('Qwen index mismatch')
                        for arm in QWEN:
                            vec=z[arm+'__scores16'][i][4*family:4*family+4]
                            pr,p,leaf=decode(vec,opts,z[arm+'__route'][i]);pv=float(z[arm+'__p_vocab'][i])
                            if abs(float(z[arm+'__p4'][i])-p[g])>.00002:raise ValueError('Qwen case mismatch')
                            records.append(dict(model='qwen',arm=arm,seed=seed,id=doc['id'],variant=variant,gold=gold,
                                                predict=pr,p_four=p[g],p_vocab=pv,leaf=leaf))
    out=pd.DataFrame(records);out.to_csv(RUN/'case_predictions.csv',index=False)
    lines=['# 八道实体检索题中的路由与答案','',
           '下列四组配对在看模型输出前固定。每对高频与稀有题共享目标人物、中间实体、原答案和翻转答案，背景档案独立重抽。两道题的第二跳距离、随机句序和干扰实体可能不同。案例表显示种子 17；完整十七组、三个种子的预测与全词表金标概率见[逐题表](case_predictions.csv)。','',
           '答案后的百分数为四个候选中分给该版本正确答案的概率。叶号是模型实际选择的原始编号，跨种子可以置换。共享组只有一个分支。']
    for pair in cases:
        f=pair['family']
        lines+=['',f'## F{f}　{FAMILIES[f]}','',f"两题均从 {pair['person']} 找到 {pair['u']}，原答案为 {pair['orig']}，更改第二跳后为 {pair['flip']}。"]
        for label,v in [('高频','common_row'),('稀有','rare_row')]:
            i=pair[v];d=docs[i];vs=d['versions'];orig=vs['orig']['text']
            lines+=['',f"### {label}　{d['id']}",'','`'+d['question']+'`','',
                f"两跳证据的零基词元位置为 {vs['orig']['evidence_pos']}，第二跳距作答位置 {pair['common_distance'] if v=='common_row' else pair['rare_distance']} 个词元。四个候选为 {', '.join(d['choices'])}。",'','```text',orig,'```']
            for variant,title in [('key_edit','改关键事实'),('irrel_edit','改无关事实')]:
                edits=changed(orig,vs[variant]['text'])
                lines+=['',f"**{title}**，按规则应答 **{vs[variant]['answer']}**。"]
                for old,new in edits:lines+=['',f'- `{old}` → `{new}`']
            lines+=['','| 底座与训练 | 原题预测 · 金标概率 · 叶 | 改关键预测 · 新金标概率 · 叶 | 改无关预测 · 金标概率 · 叶 |','|---|---|---|---|']
            for model,arms in [('micro',('G1','G2','G3','G4','G5gate','G5cluster','G6gate')),('qwen',('course','shared','readout','oracle','gate','random_gate'))]:
                for a in arms:
                    cells=[]
                    for var in ('orig','key_edit','irrel_edit'):
                        row=out[(out.model==model)&(out.arm==a)&(out.seed==17)&(out.id==d['id'])&(out.variant==var)].iloc[0]
                        cells.append(f'{row.predict} · {row.p_four:.1%} · {row.leaf}')
                    lines+=['| '+' | '.join([('微型 ' if model=='micro' else 'Qwen ')+a,*cells])+' |']
    (RUN/'cases_1203_cn.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
