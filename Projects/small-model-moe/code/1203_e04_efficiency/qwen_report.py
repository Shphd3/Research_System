"""Chinese transfer synthesis from the archived, independently confirmed E04 predictions."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np

from qwen_common import ARMS,OUT,SEEDS,STEPS,digest

NAME={'course':'共同起点','shared':'共享 Q/O','readout':'真族末层读出','oracle':'真族 Q/O','gate':'自动 Q/O',
      'random_oracle':'与真族同负载的随机 Q/O','random_gate':'与自动门控同负载的随机 Q/O'}
NAMES=('course',*ARMS)


def rows(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))


def seed_family_interval(values):
    # The same bootstrap draw applies to both arms, the two versions, and all comparisons.
    r=np.random.default_rng(12030117);s=r.integers(0,3,(1000,3));f=r.integers(0,4,(1000,4))
    sampled=values[s[:,:,None],f[:,None,:]].mean((1,2));return np.quantile(sampled,[.025,.975])


def rates(data,a,variant='key_edit',dist=0,step=600,frequency=1,score='both_correct'):
    t=np.full((3,4),np.nan);cols=[str(step),str(frequency),str(dist)]
    for r in data:
        if r['split']=='test' and r['arm']==a and r['variant']==variant and [r[k] for k in ('step','frequency','distance')]==cols:
            t[SEEDS.index(int(r['seed'])),int(r['family'])]=int(r[score])/int(r['n'])
    if not np.isfinite(t).all():raise ValueError((a,variant,dist,step,frequency,score))
    return t


def endpoint_intervals(scores,wiki):
    rows_out=[]
    def emit(domain,metric,left,right,distance,frequency,num,den):
        obs=num-den
        if domain=='entity':ci=seed_family_interval(obs)
        else:
            r=np.random.default_rng(12030217);ss=r.integers(0,3,(1000,3));dd=r.integers(0,9,(1000,9))
            ci=np.quantile(obs[ss[:,:,None],dd[:,None,:]].mean((1,2)),[.025,.975])
        rows_out.append(dict(domain=domain,metric=metric,arm=left,control=right,distance=distance,frequency=frequency,
            arm_estimate=float(num.mean()),control_estimate=float(den.mean()),delta=float(obs.mean()),low95=float(ci[0]),high95=float(ci[1]),paired_replicates=1000))
    contrasts=[('oracle','shared'),('oracle','readout'),('oracle','random_oracle'),('gate','shared'),('gate','random_gate'),('gate','oracle')]
    for a,b in contrasts:
        for freq in (1,16):
            for distance in (0,128,256):
                for view,col in [('orig','correct'),('key_edit','both_correct'),('key_edit','both_correct16'),('matched_ctrl_edit','both_correct')]:
                    p=rates(scores,a,view,distance,frequency=freq,score=col);q=rates(scores,b,view,distance,frequency=freq,score=col)
                    emit('entity',view+'_'+col,a,b,distance,freq,p,q)
        values={}
        for arm in (a,b):
            w=np.full((3,9),np.nan)
            for v in wiki:
                if v['split']=='test' and v['step']=='600' and v['arm']==arm:
                    w[SEEDS.index(int(v['seed'])),int(v['domain'])]=float(v['delta_nll_sum'])/int(v['n'])
            if not np.isfinite(w).all():raise ValueError('Incomplete independent Wikipedia cells')
            values[arm]=w
        emit('wiki','delta_nll_nat_per_target',a,b,'','',values[a],values[b])
    path=OUT/'paired_endpoint_ci.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows_out[0]);w.writeheader();w.writerows(rows_out)


def family_routing(source):
    """Fit leaf labels using validation high-frequency rows, then compare held-out shells."""
    key={}
    for row in source:
        if row['distance']!='0' or row['arm'] not in ('oracle','gate','random_gate','random_oracle'):continue
        k=(row['split'],int(row['seed']),int(row['step']),row['arm'],int(row['frequency']))
        if k not in key:key[k]=np.zeros((4,4),int)
        key[k][int(row['family']),int(row['leaf'])]=int(row['count'])
    records=[]
    for seed in SEEDS:
        for step in STEPS:
            for arm in ('oracle','gate','random_gate','random_oracle'):
                training=key['validation',seed,step,arm,16]+key['validation',seed,step,arm,8]
                permutation=max(itertools.permutations(range(4)),key=lambda p:training[np.arange(4),p].sum())
                high=key['test',seed,step,arm,16];rare=key['test',seed,step,arm,1]
                h=high/high.sum(1,keepdims=True);r=rare/rare.sum(1,keepdims=True);probability=h@r.T
                for f in range(4):
                    within=probability[f,f];across=np.mean(np.delete(probability[f],f))
                    records.append(dict(seed=seed,step=step,arm=arm,family=f,validation_assigned_leaf=permutation[f],
                       high_mapped_fraction=h[f,permutation[f]],rare_mapped_fraction=r[f,permutation[f]],
                       same_family_cross_shell=within,different_family_cross_shell=across,selectivity=within-across,
                       rare_n=int(rare[f].sum()),high_n=int(high[f].sum())))
    with (OUT/'family_routing_transfer.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    final=[r for r in records if r['step']==600 and r['arm']=='gate']
    return np.mean([r['rare_mapped_fraction'] for r in final]),np.mean([r['same_family_cross_shell'] for r in final]),np.mean([r['different_family_cross_shell'] for r in final])


def run():
    scores=rows('checkpoint_metrics');wiki=rows('wiki_by_domain');ent=rows('routing_entropy');p32=rows('fp32_audit')
    endpoint_intervals(scores,wiki)
    mapped,same,other=family_routing(rows('routing_counts'))
    reg=json.loads((OUT/'qualified_courses.json').read_text());select=json.loads((OUT/'selection.json').read_text())
    text=['# Qwen3-0.6B-Base 的稀有两跳检索与通用语言损失','','每个稀有问法族含 256 道独立确认题，每题同时测原档案与交换关键值后的档案。同一题的两次答案均须正确。每个种子都从同一个通过起点门槛的本种子检查点派生六组，正式适配每题实际启用 155,692 个参数。','',
          f"正式数据使用 `{Path(reg['data_root']).name}`，确认时采用 `{reg.get('deployment','single_native_forward')}`。",'','## 三个共同起点','','| 种子 | 课程步骤 | 校准双对 | 全新资格题双对 | 每词元开发 Wiki ΔNLL |','|---:|---:|---:|---:|---:|']
    if 'balanced_people' in reg['data_root']:
        text[2]='每个稀有问法族含 256 道独立确认题，每个可见档案问遍四个人。档案的四种码表排列属于同一实体世界，训练、调校与确认按整组隔离。双对率要求同一问句在原档案与关键码交换后均答对。每个种子的六组适配共享通过门槛的起点，每个答前位置启用 155,692 个适配参数。'
    else:
        text[2]+=' 原档案中被问人物的别名在无关记录里最常出现；只换被问人或只转移无关姓名频数的独立检验见人物复核。'
    for s in SEEDS:
        record=reg['seeds'][str(s)];cal=record['calibration']
        text.append(f"| {s} | {cal['step']} | {cal['rare_both']:.2%} | {record['independent']['confirmed']:.2%} | {cal['wiki_delta']:+.4f} |")
    text+=['','## 六组怎样改变检索','','| 第 600 步 | 原题正确率 | 原题与关键交换双对 | 与严格同距无关交换双对 | +128 双对 | +256 双对 | 测试 Wiki ΔNLL |','|---|---:|---:|---:|---:|---:|---:|']
    for a in NAMES:
        w=[v for v in wiki if v['split']=='test' and v['arm']==a and v['step']=='600']
        dw=sum(float(v['delta_nll_sum']) for v in w)/sum(int(v['n']) for v in w)
        vv=[rates(scores,a,'orig',score='correct').mean(),rates(scores,a).mean(),rates(scores,a,'matched_ctrl_edit').mean(),
            rates(scores,a,dist=128).mean(),rates(scores,a,dist=256).mean()]
        text.append('| '+NAME[a]+' | '+' | '.join(f'{v:.2%}' for v in vv)+f' | {dw:+.4f} |')
    text+=['','| 同题配对的第 600 步稀有双对差值 | 差值及 95% 区间，百分点 |','|---|---:|']
    for a,b in [('oracle','shared'),('oracle','readout'),('oracle','random_oracle'),('gate','shared'),('gate','random_gate'),('gate','oracle')]:
        d=100*(rates(scores,a)-rates(scores,b));lo,hi=seed_family_interval(d)
        text.append(f'| {NAME[a]} 减 {NAME[b]} | {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |')
    text+=['','区间将 3 个种子与 4 个题族分别有放回配对抽取 1,000 次。75% 的首次达标以预订的十个检查点为准。若任何一组到 600 步仍未越线，其准确率仍进入均值与删失重采样。[到达成本与删失规则](../qwen_threshold_costs.csv) · [各距离、16 候选与语言损失的配对区间](paired_endpoint_ci.csv)','','## 部署门控、语言预算与精度复核','',
        '155,692 为每个答前位置在任务前向计算中启用的适配参数。真族与自动 Q/O 每层读取共享根及一个叶，四叶共有额外的存储参数。训练的子空间正交项可对当题未选中的叶产生梯度，普通任务误差只沿本题选定的叶回传。','']
    for s in SEEDS:
        e=[float(v['entropy_bits']) for v in ent if v['split']=='test' and v['arm']=='gate' and v['scope']=='all' and v['distance']=='0' and int(v['seed'])==s]
        if len(e)!=len(STEPS):raise ValueError('Missing entropy trajectory')
        n=int(np.sum(np.array(e)>1.5))
        text.append(f'- 种子 {s} 的 10 个原题快照有 {n} 个路由熵超过 1.5 bits，范围 {min(e):.3f}–{max(e):.3f} bits。')
    text+=['',f'按每个种子的独立验证高频题给四个叶标记规则族，第 600 步在全新稀有问法上能按此标签复原规则族的比例为 {mapped:.2%}。随机配对一条高频与一条稀有问法，同族落同叶 {same:.2%}，异族落同叶 {other:.2%}。这项读数直接检验门控是否按算子合并跨外壳样本。[各族与四叶选择性](family_routing_transfer.csv)']
    n=sum(int(v['n']) for v in p32 if v['split']=='test');m=sum(int(v['mismatches']) for v in p32 if v['split']=='test')
    text.extend(['',f'每个模型快照用相同的 72 段、9 个细域共 13,824 个独立 Wikipedia 词元与原始预训练 Qwen 配对。真族模型在一般文本中采用同种子自动门控作部署代理。训练矩阵、强制四叶和每个细域负对数似然分别保存。所有测试变体累计 {n:,} 个“模型×题目×测点”四候选读数，有 {m:,} 个完整词表 FP32 投影结果与直接候选点积的首选词不同。本文统一采用前者。',
       '',f'本报告对应独立确认选择文件 SHA256 `{digest(OUT/"selection.json")}`。逐题完整词表金标概率、候选四选与十步路由可以回查。[逐题概率](case_probabilities.csv) · [每族每档整数表](checkpoint_metrics.csv) · [逐域 Wiki](wiki_by_domain.csv) · [FP32 复核](fp32_audit.csv)',''])
    (OUT/'qwen_transfer_e04_cn.md').write_text('\n'.join(text))


if __name__=='__main__':run()
