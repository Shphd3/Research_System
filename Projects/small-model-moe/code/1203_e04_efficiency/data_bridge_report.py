"""Summarize the independent pretrained 32-dossier bridge test, paired by source and family."""
import csv
import json
from pathlib import Path

import numpy as np

from data_control_sources import RUN,write_rows

BASE=RUN/'results'/'independent_controls'/'bridge_probe'
CONDITIONS=('opaque','signpost','natural');MODES=('single','generated','unrelated','given_gold_u')
METRICS={'orig':('orig',),'second_pair':('orig','key_edit'),'first_pair':('orig','hop1_edit'),'all_three':('orig','hop1_edit','key_edit'),
         'unrelated_first_stable_correct':('orig','hop1_irrel'),'unrelated_second_stable_correct':('matched_ctrl_orig','matched_ctrl_edit')}


def main():
    with (BASE/'raw_scores.csv').open() as f:data=list(csv.DictReader(f))
    x={(r['condition'],r['mode'],int(r['row']),r['view']):r for r in data}
    strict=[];results=[];points={};seed=12030499;replicates=1000
    for frequency in (0,16,1):
        ids=sorted({int(r['row']) for r in data if not frequency or int(r['frequency'])==frequency});n=len(ids);index={r:j for j,r in enumerate(ids)}
        cells={}
        for i in ids:
            r=x['natural','single',i,'orig'];cells.setdefault((int(r['family']),int(r['frequency'])),[]).append(index[i])
        rng=np.random.default_rng(seed);draw=np.empty((replicates,n),int)
        for j in range(replicates):
            sample=[]
            for family in rng.integers(4,size=4):
                for f in ((16,8,3,1) if frequency==0 else (frequency,)):
                    pool=cells[family,f];sample.extend(rng.choice(pool,len(pool),replace=True))
            draw[j]=sample
        for condition in CONDITIONS:
            for name,vs in METRICS.items():
                for scope,pred in [('four','pred4'),('full_vocabulary','pred_vocab')]:
                    both=np.array([all(x[condition,'generated',i,v]['first_generated_id']==x[condition,'generated',i,v]['gold_u'] and
                        x[condition,'generated',i,v][pred]==x[condition,'generated',i,v]['gold'] for v in vs) for i in ids])
                    lo,hi=np.quantile(both[draw].mean(1),[.025,.975])
                    strict.append(dict(condition=condition,frequency=frequency,criterion=name,vocabulary=scope,n=n,
                        both_stages_all_views=int(both.sum()),fraction=float(both.mean()),low95=float(lo),high95=float(hi),
                        full_correct_row_ids=','.join(str(i) for i,yes in zip(ids,both) if yes)))
            for m in MODES:
                for name,vs in METRICS.items():
                    val=np.array([all(x[condition,m,i,v]['pred4']==x[condition,m,i,v]['gold'] for v in vs) for i in ids],float)
                    points[condition,m,frequency,name]=int(val.sum())
                    for other in ((m,) if m!='generated' else ('generated','single','unrelated','given_gold_u')):
                        if other==m:variable=val;comparison='absolute'
                        else:
                            ref=np.array([all(x[condition,other,i,v]['pred4']==x[condition,other,i,v]['gold'] for v in vs) for i in ids],float)
                            variable=val-ref;comparison=m+' minus '+other
                        boot=variable[draw].mean(1);lo,hi=np.quantile(boot,[.025,.975]);results.append(dict(condition=condition,mode=m,frequency=frequency,metric=name,comparison=comparison,
                            n=n,correct=int(val.sum()),value=float(variable.mean()),low95=float(lo),high95=float(hi),paired_replicates=replicates))
    write_rows(BASE/'paired_bootstrap.csv',results)
    write_rows(BASE/'independent_two_stage_success.csv',strict)
    first=lambda c:sum(r['first_generated_id']==r['gold_u'] for r in data if r['condition']==c and r['mode']=='generated' and r['view']=='orig')
    table=['| 题面 | 全词表第一跳 | 单遍关键双对 | 自产关键双对 | 无关词关键双对 | 正确桥关键双对 | 自产三题全对 |','|---|---:|---:|---:|---:|---:|---:|']
    cn={'opaque':'不透明码','signpost':'逐题给出两张文件名','natural':'行内码和真实姓名'}
    for c in CONDITIONS:
        table.append(f"| {cn[c]} | {first(c)}/32 | "+' | '.join(f'{points[c,m,0,"second_pair"]}/32' for m in MODES)+f' | {points[c,"generated",0,"all_three"]}/32 |')
    delta=[r for r in results if r['condition']=='natural' and r['metric']=='second_pair' and r['comparison']=='generated minus unrelated' and r['frequency']==0][0]
    cases=[]
    with (RUN/'data_qwen_readable_diagnostic'/'diagnostic.jsonl').open() as f:docs=[json.loads(l) for l in f]
    for i in (36,27,21):
        d=docs[i];dist=[]
        for v in ('orig','key_edit','hop1_edit'):
            r=x['natural','generated',i,v];ref=x['natural','given_gold_u',i,v];record=d['versions'][v]
            dist.append(f"| `{v}` | {record['u']} | `{r['first_generated_piece']}` | {record['answer']} | {float(r['p_gold4']):.1%} | {float(ref['p_gold4']):.1%} |")
        cases+=['### '+d['id'],f"原问句是 `{d['question']}`。同题四个候选为 {', '.join(d['choices'])}。",'\n'.join(['| 变体 | 真实中间实体 | 原生模型生成词元 | 金标代码 | 自产后金标四选概率 | 给正确桥后金标四选概率 |','|---|---|---|---|---:|---:|',*dist])]
    body=['# 冻结原生 Qwen 自产桥的两跳检索诊断',
          '在使用可读人名且把查询码印在事实行上的条件下，官方原生 Qwen3-0.6B-Base 从完整词表自己写对第一跳 19/32。把模型实际写出的单个词元传给第二跳后，五个档案在原题与第二跳换值题上都答对，两个档案还能同时答对第一跳换桥题。',
          '\n'.join(table),
          '进一步要求同一次作答的第一跳实体与最终代码均正确，并且原题、第一跳换桥、第二跳换值三个版本全部过关。自然版本有 1/32 份，唯一通过者是下文第 36 号档案；这里把最终代码的四选读出换成全词表最高分，也只有同一份。另一份最终代码三题都对的档案是第 27 号，改动第一跳后它写出的中间实体错了。带逐题文件提示的版本也有 1/32 份严格通过，纯不透明码版本为 0/32。[逐题两跳联合判据](independent_two_stage_success.csv)',
          f"自然条件下，自产相对等长无关桥的关键双对差为 {100*delta['value']:+.1f} 个百分点，配对 95% 区间 [{100*delta['low95']:+.1f}, {100*delta['high95']:+.1f}]。其中高频组仅八个档案，自产和无关桥都为 1/8。直接给正确实体后全部档案的关键双对由 5/32 到 8/32，留下了第一跳和第二跳两种误差。32 题的结果支持它能在个别题面连用两条事实；尚未观察到高频新档案上的稳定检索。",
          '每族每种频次取新诊断数据行号最小的两题，三个条件共用相同32个档案。第一跳用完整151,936词表的最高分词元，不给候选。普通两次前向只从可见文本提取人物与两个代码，把实际产出的词元原样写回，第二问要求返回该文件中此实体的代码。无关桥来自同一档案中其他人的地点，排除了目标人物在两份文件中的两种可能地点，也是单个词元。教师诊断才单独插入真实中间实体。四种作答方式均报告最终四选准确率和完整词表准确率，分组和分母在原表中标明。',
          '不透明码和公开两文件名版本保留代码别名问句。自然版本还公开了每份文件的码，并使用姓名和英语问句，这两项变化一起作用。跨题面比较同时受到问法和标记影响。同题的自产／无关／教师桥用于比较中间词本身。区间用 1,000 次配对抽样，在规则族层面重抽，并在每个族的频率档内重抽相同档案。本诊断使用单一预训练权重。',
          *cases,'[完整逐题评分](raw_scores.csv) · [生成的完整输入与实际词元](prompt_witness.jsonl) · [逐族和频率整数](paired_counts.csv) · [配对区间](paired_bootstrap.csv) · [模型与代码哈希](run.json)']
    (BASE/'bridge_probe_cn.md').write_text('\n\n'.join(body)+'\n')
    print(json.dumps(delta),flush=True)


if __name__=='__main__':main()
