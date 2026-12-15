"""Four prespecified cases and an explanatory audit report for the query-identity stress test."""
import argparse
import csv
from pathlib import Path
import numpy as np

from qwen_common import SEEDS,TOK,digest,immutable_json,jread
from qwen_person_audit import OUTPUT,PANEL
from qwen_person_results import file


def cases():
    import json
    records=[json.loads(line) for line in (PANEL/'confirmation.jsonl').open()]
    chosen=[next(r for r in records if r['family_id']==i and r['frequency']==1) for i in range(4)]
    immutable_json(OUTPUT/'case_selection.json',dict(seed=17,rule='first rare question in each of the four families in the independent confirmation manifest, selected from text metadata before scoring; no selection on predictions',
            panel_sha=digest(PANEL/'data_manifest.json'),cases=[dict(row_id=d['row_id'],id=d['id'],family=d['family_id']) for d in chosen]))
    return chosen


def span(text,token):
    a,b=TOK.encode(text,add_special_tokens=False).offsets[int(token)]
    lo=text.rfind('\n',0,a)+1;hi=text.find('\n',b)
    return text[lo:len(text) if hi<0 else hi].strip()


def code(ident):
    return TOK.decode([int(ident)],skip_special_tokens=False).strip()


def render():
    selected=cases();g=jread(OUTPUT/'person_gate.json')
    with (OUTPUT/'person_paired_intervals.csv').open() as f:ci=list(csv.DictReader(f))
    with (OUTPUT/'person_family_counts.csv').open() as f:counts=list(csv.DictReader(f))
    def point(arm,kind,step=600,d=0):
        return next(r for r in ci if r['split']=='confirmation' and r['arm']==arm and r['comparison']==kind and int(r['step'])==step and int(r['distance'])==d)
    def pct(x):return f'{float(x):.1%}'
    def pp(x):return 100*float(x)
    def conf(r):return f"{pp(r['paired_drop']):+.1f} [{pp(r['low95']):+.1f}, {pp(r['high95']):+.1f}]"
    text=['# 同一份档案换一个被问的人，Qwen 会跟着换答案吗？','',
        '在 1,024 个新开发档案上，用共享 Q/O 的第 600 步决定是否重训。另用 1,024 个全新档案复核。每档案含四条真假无关的噪声记录。改问另一人只换问句内一个别名。把噪声高频身份转给另一人只换一条无关记录中的别名，完整事实和正确答案均保留。','',
        '| 开发集预设比较 | 原题四选准确率 | 修改后准确率 | 成对下降，百分点及 95% 区间 |','|---|---:|---:|---:|']
    for v,name in [('query_edit','只换所问人物'),('noise_wrong','把无关别名频数最高者换成干扰人物')]:
        r=g['comparisons'][v];text.append(f"| {name} | {pct(r['orig_accuracy'])} | {pct(r['modified_accuracy'])} | {pp(r['paired_drop']):+.1f} [{pp(r['low95']):+.1f}, {pp(r['high95']):+.1f}] |")
    text+=['',('开发集触发了四人平衡档案的独立复现。' if g['requires_clean_replication'] else '开发集两个改动下的准确率降幅均未同时满足 10 个百分点与区间下界大于零。'),
           '','## 独立复核','','| 第 600 步模型 | 原题准确率 | 只换被问人 | 两题皆对 | 换人降幅及 95% 区间，百分点 | 无关频数转移后 | 频数转移降幅及区间，百分点 |','|---|---:|---:|---:|---:|---:|---:|']
    labels={'course':'共同起点','shared':'共享 Q/O','readout':'按真族分末层读出','oracle':'按真族分 Q/O','gate':'自动分 Q/O','random_oracle':'匹配真族负载的随机 Q/O','random_gate':'匹配自动门控负载的随机 Q/O'}
    for a,name in labels.items():
        r=point(a,'query_changed');s=point(a,'noise_wrong_retention')
        text.append(f"| {name} | {pct(r['before'])} | {pct(r['after'])} | {pct(r['both'])} | {conf(r)} | {pct(s['after'])} | {conf(s)} |")
    swapped=point('shared','query_changed')
    noisecheck=point('shared','noise_wrong_retention')
    text+=['',f"独立确认里，改问人物会改变正确代码。共享 Q/O 在 {pct(swapped['both'])} 的配对预测中两问均对，模型在这些例子上确实把原人物的代码换成了新人物的代码。只转移无关频数时正确代码保持相同，模型两版均保持正确的比例为 {pct(noisecheck['both'])}。"]
    for kind,name,num,den in [('query_changed','只换人物后，在原人物和现人物应获不同代码的题上，共享 Q/O 仍选原人物代码','chose_old_distinct','old_is_distinct'),
                             ('noise_wrong_retention','只转移无关词频后，在最高频干扰人与金标代码不同时，共享 Q/O 转而选它的代码','noise_chose_distinct_high','noise_distinct_high_n')]:
        rows=[r for r in counts if r['split']=='confirmation' and r['step']=='600' and r['distance']=='0' and r['frequency']=='0' and r['arm']=='shared' and r['comparison']==kind]
        n=sum(int(r[den]) for r in rows);y=sum(int(r[num]) for r in rows)
        text+=['',f'{name}的次数为 {y:,}/{n:,}（{y/n:.1%}），分母包含三个种子在同一批独立档案上的预测。']
    text+=['','## 距离与形成阶段','','| 模型 | 步 | 追加干扰词元 | 原题 | 只换查询人后 | 转移无关频数后 | 换人题及其第二跳交换两题皆对 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('course','shared','oracle','gate'):
        for step in ((0,) if arm=='course' else (80,600)):
            for distance in (0,128,256):
                a=point(arm,'query_changed',step,distance);b=point(arm,'noise_wrong_retention',step,distance);k=point(arm,'changed_query_key',step,distance)
                text.append(f"| {labels[arm]} | {step} | {distance} | {pct(a['before'])} | {pct(a['after'])} | {pct(b['after'])} | {pct(k['both'])} |")
    text+=['','## 能换对最终答案时，能否单独说出第一跳？','','开发集在作答前缀后附加固定的中间实体提问，直接取完整词表的第一名。原问和只换人物的问句分别作答，两问的中间实体和最终代码都不同。','','| 模型 | 步 | 四选两问代码都对 | 四选两问中间实体都对 | 全词表两问代码都对 | 全词表两问中间实体都对 | 全词表四个答案全对 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('course','shared','oracle','gate'):
        for step in ((0,) if arm=='course' else (80,600)):
            nums=np.zeros(6,int)
            for seed in SEEDS:
                with np.load(file(seed,'calibration',step,'orig',0)) as x,np.load(file(seed,'calibration',step,'query_edit',0)) as y:
                    both=[]
                    for pred,label in [('pred4','answer_ids'),('u_pred4','u_ids'),('pred_vocab','answer_ids'),('u_pred_vocab','u_ids')]:
                        both.append((x[arm+'__'+pred]==x[label])&(y[arm+'__'+pred]==y[label]))
                    nums+=np.array([len(both[0]),*[z.sum() for z in both],(both[2]&both[3]).sum()],int)
            n=nums[0];cells=' | '.join(f'{count:,}/{n:,}（{count/n:.1%}）' for count in nums[1:]);text.append(f"| {labels[arm]} | {step} | {cells} |")
    text+=['','四选与完整词表分别采用相同的读出口径。额外提问直接反映桥接实体能否被读出；模型在原任务内部使用了怎样的中间表示，仍须干预验证。']
    qa=g['comparisons']['query_edit']['crossed'];noise=g['comparisons']['noise_wrong']['crossed']
    if qa and noise:
        text+=['','共享模型对两项实验都达到预定敏感标准。改问另一个人能暴露题面身份的使用不足，单独改变无关别名频数也能降低表现。旧人与高频干扰人的代码采用率给出两种影响各自的规模。']
    elif qa:
        text+=['','只换被问人物达到预定风险门槛，单独转移噪声别名频数的降幅较小。现有证据把失败定位到人物身份的选择；具体利用了频数、出现位置或其他档案线索，仍需逐一检验。']
    elif noise:
        text+=['','只转移无关别名频数达到预定风险门槛，说明未改变事实的档案词频会影响答案。只换查询人的平均影响见确认表。']
    text+=['','所有区间对相同种子、同一世界和题前后两个版本配对，有放回抽取 3 个种子、4 个题族，并在每个抽到的题族和问法档内重抽完整档案 1,000 次。三种增加词元距离均有逐族、逐档计数和区间。开发集在以 Answer: 结尾的同一作答前缀后附加第一跳提问，额外输入只有提问文本，直接读取模型对中间实体的全词表首选。[所有距离配对区间](person_paired_intervals.csv) · [旧人物与高频干扰人的计数](person_family_counts.csv) · [第一跳单独探问](first_hop_direct.csv)','',
           '## 四个事前选定的稀有问法','','每个题族取独立确认集中的第一道稀有题；以下是种子 17、600 步、原始距离的实测预测。概率在当前档案四个候选代码中归一。']
    for d in selected:
        ix=d['row_id'];a=d['versions']['orig'];b=d['versions']['query_edit'];nw=d['versions']['noise_wrong']
        diffs=[(i,j) for i,j in zip(a['text'].splitlines(),nw['text'].splitlines()) if i!=j]
        text+=['',f"### {d['id']} · 题族 {d['family_id']}",'',
              f"原问句 `{a['question']}`；改问句 `{b['question']}`。当前候选为 {', '.join(d['choices'])}。",'',
              f"- 原人物的档案依据为 `{span(a['text'],a['evidence_pos'][0])}` 与 `{span(a['text'],a['evidence_pos'][1])}`，答案为 **{a['answer']}**。",
              f"- 改问人物的依据为 `{span(b['text'],b['evidence_pos'][0])}` 与 `{span(b['text'],b['evidence_pos'][1])}`，答案为 **{b['answer']}**。",
              f"- 转移无关频数将 `{diffs[0][0]}` 改成 `{diffs[0][1]}`，仍应回答 **{nw['answer']}**。",'',
              '| 模型及题面 | 首选代码 | 本题金标概率 | 原人物当前代码的概率 | 叶号 |','|---|---|---:|---:|---|']
        for variant,title in [('orig','原题'),('query_edit','改问人'),('noise_wrong','改噪声频数'),('key_edit','换第二跳值')]:
            with np.load(file(17,'confirmation',600,variant,0)) as z:
                i=np.flatnonzero(z['row_id']==ix).item();old=int(z['actor_old'][i])
                for arm in ('course','shared','oracle','gate'):
                    route=int(z[arm+'__route'][i]);text.append(f"| {labels[arm]} · {title} | {code(z[arm+'__pred4'][i])} | {pct(z[arm+'__p4'][i])} | {pct(z[arm+'__actor_p4'][i,old])} | {route if route>=0 else '共享'} |")
    dest=OUTPUT/'person_query_stress_cn.md';dest.write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('freeze','report'),required=True);a=p.parse_args()
    (cases if a.stage=='freeze' else render)()
