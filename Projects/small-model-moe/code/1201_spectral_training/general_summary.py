"""Pair Wiki next-token losses by excerpt, with nine balanced coarse/fine cells."""
import csv
import json
import numpy as np
from split_analysis import ROOT,SEEDS,ARMS,PAIRS,bootstrap,csv_rows


def summarize(panel):
    official=panel=='nine_domains'
    expected_domains=9 if official else 3
    filename='wikipedia_nll_9domains.csv' if official else 'wikipedia_nll.csv'
    prefix='wikipedia_9domains_' if official else 'wikipedia_'
    data={};index=None;domain=None;averages=[];contrasts=[];domains_table=[]
    for arm in ARMS:
        for seed in SEEDS:
            path=ROOT/'split'/f'{arm}_s{seed}'/filename
            with path.open() as f:rows=list(csv.DictReader(f))
            for step in (0,500):
                r=sorted((x for x in rows if int(x['step'])==step),key=lambda x:int(x['index']))
                ix=[(int(x['index']),x['source_id'],int(x['domain'])) for x in r]
                dom=np.array([q[2] for q in ix]);u,n=np.unique(dom,return_counts=True)
                if len(u)!=expected_domains or np.any(n!=8):raise ValueError(f'Wrong number of windows per domain: {path}')
                if any(int(row['target_tokens'])!=192 for row in r) or len({q[1] for q in ix})!=len(ix):raise ValueError('Unexpected target count or duplicate window')
                if index is None:index=ix;domain=dom
                if ix!=index:raise ValueError('Windows or domain assignments do not align')
                a=np.array([float(x['mean_nll']) for x in r])
                if not np.isfinite(a).all():raise ValueError('Nonfinite Wikipedia NLL')
                data[arm,seed,step]=a
                averages.append(dict(arm=arm,seed=seed,step=step,excerpts=len(a),targets=len(a)*192,nll=float(a.mean())))
                for d in u:domains_table.append(dict(arm=arm,seed=seed,step=step,cell=int(d),windows=8,nll=float(a[domain==d].mean())))
    def record(comp,dx):
        a=np.stack(dx).mean(0)
        lo,hi=bootstrap(a[:,None],domain,np.random.default_rng(1201),1000)
        row=dict(comparison=comp,excerpts=len(a),domains=len(set(domain)),seeds=len(dx),
                 mean_nll_difference=float(a.mean()),lo95=float(lo[0]),hi95=float(hi[0]))
        contrasts.append(row)
        return row
    paired={}
    for arm in ARMS:paired[arm]=record(arm+'_500_minus_0',[data[arm,s,500]-data[arm,s,0] for s in SEEDS])
    for a,b in PAIRS:
        for step in (0,500):record(f'{a}_minus_{b}_step_{step}',[data[a,s,step]-data[b,s,step] for s in SEEDS])
    out=ROOT/'split_analysis'
    csv_rows(out/(prefix+'by_seed.csv'),averages);csv_rows(out/(prefix+'paired_by_excerpt.csv'),contrasts)
    if official:
        csv_rows(out/(prefix+'by_cell.csv'),domains_table)
        summary=[]
        for arm in ARMS:
            b=np.stack([data[arm,s,0] for s in SEEDS]).mean()
            a=np.stack([data[arm,s,500] for s in SEEDS]).mean()
            summary.append(dict(arm=arm,init_nll=float(b),final_nll=float(a),**paired[arm]))
        csv_rows(out/(prefix+'summary.csv'),summary)
        lines=['# 双路注意力在 Wikipedia 留出文本上的损失','',
            '正式面板覆盖 Wikipedia 三个粗类，各有三个子类。每个粗细类组合固定抽取八个互异文本窗口，共 72 个。每个 256 词元窗口用前 64 个词元提供上下文，对其后 192 个目标计算全词表下一词元损失。每种设置评估同一批 13,824 个目标词元。','',
            '| 架构 | 训练前 NLL | 500 步 NLL | 变化及 95% 配对区间（nat/词元） |','|---|---:|---:|---:|']
        for row in summary:
            lines.append(f"| {row['arm']} | {row['init_nll']:.3f} | {row['final_nll']:.3f} | {row['mean_nll_difference']:+.3f} [{row['lo95']:+.3f}, {row['hi95']:+.3f}] |")
        lines+=['','各数先按窗口再按三个配对种子取平均。区间在九个组合内分别对文本窗口重抽 1,000 次，同一窗口在两个检查点、所有架构和种子中成对保留。区间适用于这组固定来源与训练种子。','',
            '[72 窗口逐种子结果](wikipedia_9domains_by_seed.csv) · [72 窗口配对差值与区间](wikipedia_9domains_paired_by_excerpt.csv) · [九个组合分别计分](wikipedia_9domains_by_cell.csv)','',
            '早期 24 窗口面板按复用的局部子类编号 0、1、2 抽样，分别包含八段。旧读数作为抽样口径的补充记录。','',
            '[早期 24 窗口逐种子结果](wikipedia_by_seed.csv) · [早期 24 窗口区间](wikipedia_paired_by_excerpt.csv)','']
        (out/'wikipedia_generalization.md').write_text('\n'.join(lines))
        print(json.dumps(summary))


if __name__=='__main__':summarize('nine_domains')
