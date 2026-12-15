"""Quantify BF16 candidate ties and the sensitivity of paired architecture contrasts to readout precision."""
import argparse
import json
from pathlib import Path
import numpy as np
from split_analysis import SEEDS,ARMS,PAIRS,ROOT,arrays,bootstrap,csv_rows


def scoring(logits,panel):
    top=logits==logits.max(1,keepdims=True);counts=top.sum(1)
    gold=panel['choices'][None,:]==panel['labels'][:,None]
    return dict(candidate_accuracy=gold[np.arange(len(gold)),logits.argmax(1)].astype(float),
        tied_first_fraction=(counts>1).astype(float),tie_adjusted_accuracy=(top&gold).sum(1)/counts)


def main(root,partial):
    out=root/'split_analysis';keep={};rows=[];deltas=[];self_deltas=[]
    for arm in ARMS:
        for seed in SEEDS:
            d=out/'fp32_readout'/f'{arm}_s{seed}'
            if not (d/'result.json').exists():
                if partial:continue
                raise FileNotFoundError(d/'result.json')
            original=arrays(root/'split'/f'{arm}_s{seed}','test');fp32=arrays(d,'test')
            for k in ('labels','choices','combo','base_id','freq'):
                if not np.array_equal(original[k],fp32[k]):raise ValueError('Lost question alignment')
            scores={'original_bf16':scoring(original['candidate_logits'],original),
                'reread_fp32':scoring(fp32['candidate_logits'],original)}
            with np.load(d/'test_native_candidates.npz') as native:
                scores['reread_bf16']=scoring(native['candidate_logits'],original)
            keep[arm,seed]=scores
            strata={'all':np.ones(len(original['labels']),dtype=bool)}
            strata.update({str(f):original['freq']==f for f in np.unique(original['freq'])})
            for name,metrics in scores.items():
                for group,mask in strata.items():
                    rows.append(dict(arm=arm,seed=seed,scoring=name,frequency=group,n=int(mask.sum()),
                        **{k:float(v[mask].mean()) for k,v in metrics.items()}))
            meta=original
    if not keep:raise ValueError('No final-head reread available')
    metrics=('candidate_accuracy','tie_adjusted_accuracy','tied_first_fraction')
    def paired_record(data, comparison, seeds, extra, dest):
        for group,mask in strata.items():
            x=np.stack([np.column_stack([row[k][mask] for k in metrics]) for row in data]).mean(0)
            lo,hi=bootstrap(x,meta['combo'][mask],np.random.default_rng(4352),1000)
            for i,k in enumerate(metrics):
                dest.append(dict(comparison=comparison,seeds='_'.join(map(str,seeds)),frequency=group,n=int(mask.sum()),
                    metric=k,difference=float(x[:,i].mean()),lo95=float(lo[i]),hi95=float(hi[i]),**extra))
    for a,b in PAIRS:
        seeds=[s for s in SEEDS if (a,s) in keep and (b,s) in keep]
        if not seeds:continue
        for mode in ('original_bf16','reread_bf16','reread_fp32'):
            diffs=[{k:keep[a,s][mode][k]-keep[b,s][mode][k] for k in metrics} for s in seeds]
            paired_record(diffs,a+'-'+b,seeds,dict(scoring=mode),deltas)
    for arm in ARMS:
        seeds=[s for s in SEEDS if (arm,s) in keep]
        if not seeds:continue
        for comp,donor,base in [('FP32_minus_BF16_same_forward','reread_fp32','reread_bf16'),('native_reread_minus_saved','reread_bf16','original_bf16')]:
            diff=[{k:keep[arm,s][donor][k]-keep[arm,s][base][k] for k in metrics} for s in seeds]
            paired_record(diff,comp,seeds,dict(arm=arm),self_deltas)
    means=[]
    for arm in ARMS:
        for group in strata:
            for mode in ('original_bf16','reread_bf16','reread_fp32'):
                r=[x for x in rows if x['arm']==arm and x['frequency']==group and x['scoring']==mode]
                if r:means.append(dict(arm=arm,seeds=len(r),frequency=group,scoring=mode,n_per_seed=r[0]['n'],
                    **{k:float(np.mean([x[k] for x in r])) for k in metrics}))
    csv_rows(out/'readout_precision_per_seed.csv',rows);csv_rows(out/'readout_precision_means.csv',means)
    csv_rows(out/'readout_precision_architecture_contrasts.csv',deltas);csv_rows(out/'readout_precision_within_arm.csv',self_deltas)
    lines=['# 答案投影精度复核','',f'共复读 {len(keep)} 个最终检查点，数据为同一批独立测试题。训练和原始评估记录保留。冻结模型到末层归一化的全部计算使用 BF16；同一末层向量分别以 BF16 和 FP32 投影到词表，FP32 关闭 TF32。','',
        '| 架构 | 原始 BF16 并列率 | 原始四选一 | 并列均分 | FP32 四选一 | FP32 并列率 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        m={r['scoring']:r for r in means if r['arm']==arm and r['frequency']=='all'}
        if m:
            bf=m['original_bf16'];fp=m['reread_fp32']
            lines.append('| '+arm+' | '+' | '.join(f'{v:.2%}' for v in (bf['tied_first_fraction'],bf['candidate_accuracy'],bf['tie_adjusted_accuracy'],fp['candidate_accuracy'],fp['tied_first_fraction']))+' |')
    lines+=['','并列均分是正确选项与其他选项同为最高分时，按最高分选项数平均给分。全部频次档、逐种子结果及架构差值见同目录 readout_precision_*.csv。区间按组合内基础题成对重抽 1,000 次，同一道题在所有架构和种子中同步重抽。','']
    (out/'readout_precision.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--partial',action='store_true')
    a=p.parse_args();main(a.root,a.partial)
