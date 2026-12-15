"""Summarise matched spectral-adapter runs with paired, within-composition question resampling."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from train_split import ROOT

ARMS='ABCD'
SEEDS=(17,29,43)
PAIRS=(('B','A'),('C','A'),('C','B'),('C','D'),('D','A'))


def read_json(path):return json.loads(path.read_text())


def csv_rows(path, rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def arrays(run,split):
    with np.load(run/(split+'_predictions.npz')) as f:return {k:f[k] for k in f.files}


def question_metrics(run):
    o=arrays(run,'test');f=arrays(run,'test_flip');c=arrays(run,'test_ctrl');l=arrays(run,'test_long')
    for edit in (f,c,l):
        if not np.array_equal(o['base_id'],edit['base_id']):raise ValueError('Unpaired edits')
    ok=o['candidate_pred']==o['labels'];fl=f['candidate_pred']==f['labels'];co=c['candidate_pred']==c['labels'];lg=l['candidate_pred']==l['labels']
    ties=o['candidate_logits']==o['candidate_logits'].max(axis=1,keepdims=True)
    gold_column=np.arange(len(ok)),(o['choices'][None,:]==o['labels'][:,None]).argmax(axis=1)
    tied_gold_probability=ties[gold_column]/ties.sum(axis=1)
    m=dict(short_acc=ok,long_acc=lg,long_minus_short=lg.astype(float)-ok,short_nll=o['answer_nll'],long_nll=l['answer_nll'],
        candidate_top_tie_rate=ties.sum(axis=1)>1,random_tiebreak_expected_acc=tied_gold_probability,
        short_full_acc=o['full_pred']==o['labels'],long_full_acc=l['full_pred']==l['labels'],
        flip_both_correct=ok&fl,ctrl_both_correct=ok&co,ctrl_preference_stable=o['candidate_pred']==c['candidate_pred'],
        flip_preference_changed=o['candidate_pred']!=f['candidate_pred'],flip_acc=fl,ctrl_acc=co)
    return o,m


def strata(meta):
    f=meta['freq'];d=meta['distance']
    return {'all':np.ones(len(f),dtype=bool),'rare':f==1,'freq_3':f==3,'freq_8':f==8,'high':f==16,
        **{f'distance_{v}':d==v for v in sorted(np.unique(d))},
        **{f'freq_{v}_distance_{dist}':(f==v)&(d==dist) for v in sorted(np.unique(f)) for dist in sorted(np.unique(d)) if np.any((f==v)&(d==dist))}}


def bootstrap(x,combo,rng,reps):
    # x is per-base-question difference averaged over the same fixed set of paired seeds.
    # Split sample count is preserved within each composition, pairs stay linked.
    vals=np.zeros((reps,x.shape[1]))
    for c in np.unique(combo):
        v=x[combo==c]
        for start in range(0,reps,100):
            n=min(100,reps-start)
            samples=rng.integers(len(v),size=(n,len(v)))
            vals[start:start+n]+=v[samples].sum(1)
    return np.percentile(vals/len(combo),[2.5,97.5],axis=0)


def plot(curves, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    labels=dict(A='A  Native',B='B  Spectral split',C='C  Spectral + flat',D='D  Random + flat')
    colors=dict(A='#293e60',B='#1d8c72',C='#c6592d',D='#8667a8')
    fig,axes=plt.subplots(1,2,figsize=(8,3.45),sharey=True)
    handles=[]
    for ax,category in zip(axes,['rare','high']):
        for arm in ARMS:
            seedcurves=[]
            for seed in SEEDS:
                a=[r for r in curves if r['arm']==arm and r['seed']==seed]
                if a:seedcurves.append(a)
            if not seedcurves:continue
            x=np.array([r['supervised'] for r in seedcurves[0]])/1000
            y=np.array([[r[category+'_acc'] for r in run] for run in seedcurves])
            if len(y)>1:ax.fill_between(x,y.min(0),y.max(0),color=colors[arm],alpha=.10,linewidth=0)
            line,=ax.plot(x,y.mean(0),color=colors[arm],label=labels[arm],lw=1.65,marker='o',ms=2.5)
            if category=='rare':handles.append(line)
        ax.axhline(.25,ls=':',lw=1,color='.45')
        ax.axhline(.70,ls='--',lw=.8,color='.7')
        ax.set_title('Rare compositions' if category=='rare' else 'Frequent compositions',fontsize=11)
        ax.set_xlabel('Training questions (thousands)');ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.14)
    axes[0].set_ylabel('Held-out four-choice accuracy')
    vals=[r[k] for r in curves for k in ('rare_acc','high_acc')]
    lower=max(0,np.floor((min(vals)-.0125)/.025)*.025)
    upper=min(1,np.ceil((max(vals)+.0125)/.025)*.025)
    axes[0].set_ylim(lower,upper)
    fig.legend(handles=handles,loc='upper center',ncol=4,frameon=False,fontsize=8.5)
    fig.subplots_adjust(left=.09,bottom=.17,right=.99,top=.80,wspace=.17)
    fig.savefig(out/'split_learning_curves.png',dpi=300,bbox_inches='tight');fig.savefig(out/'split_learning_curves.pdf',bbox_inches='tight');plt.close(fig)


def main(root,partial=False,reps=1000):
    out=root/'split_analysis';out.mkdir(parents=True,exist_ok=True)
    samples={};meta=None;curves=[];summ=[];cuts=[];detailed=[];diffs=[];write_norms=[]
    for arm in ARMS:
        for seed in SEEDS:
            run=root/'split'/f'{arm}_s{seed}'
            if not (run/'result.json').exists():
                if partial:continue
                raise FileNotFoundError(run/'result.json')
            cf=read_json(run/'config.json');g=read_json(run/'result.json');h=read_json(run/'validation.json')
            initial_write=read_json(run/'init_writes.json')
            write_norms.append(dict(arm=arm,seed=seed,validation_examples=32,head_out_mean_l2=initial_write.get('head_write',{}).get('mean_l2'),tail_out_mean_l2=initial_write['tail_write']['mean_l2'],stage='last_valid_answer_cue_post_output_projection'))
            data,m=question_metrics(run)
            if meta is None:meta=data
            elif any(not np.array_equal(meta[k],data[k]) for k in ('base_id','freq','combo','distance','labels')):raise ValueError('Runs are not paired')
            samples[arm,seed]=m
            for r in h:
                curves.append(dict(arm=arm,seed=seed,step=r['step'],supervised=r['supervised'],input_tokens=r['input_tokens'],
                    rare_examples=r['rare_examples'],train_s=r['train_s'],rare_acc=r['rare']['acc'],high_acc=r['high']['acc'],
                    rare_nll=r['rare']['nll'],high_nll=r['high']['nll'],rare_full_acc=r['rare']['full_acc'],high_full_acc=r['high']['full_acc']))
            t=g['threshold'] or {}
            summ.append(dict(arm=arm,seed=seed,gpu=cf['gpu'],torch=cf['torch_version'],trainable=cf['trainable'],supervised=g['supervised'],input_tokens=g['input_tokens'],
                rare_examples=g['rare_examples'],validation_checkpoints=len(h),first_sustained_70pct_step=t.get('step'),
                first_sustained_70pct_input_tokens=t.get('input_tokens'),first_sustained_70pct_rare_examples=t.get('rare_examples'),
                train_s=g['training_s'],input_tok_s=g['input_tokens_per_s'],peak_gpu_gib=g['peak_gpu_bytes']/2**30,
                init_rare_acc=h[0]['rare']['acc'],init_high_acc=h[0]['high']['acc'],init_nll=h[0]['overall']['nll'],
                test_rare_acc=g['test']['test']['rare']['acc'],test_high_acc=g['test']['test']['high']['acc'],
                test_rare_nll=g['test']['test']['rare']['nll'],test_high_nll=g['test']['test']['high']['nll']))
            for name,mask in strata(data).items():
                detailed.append(dict(arm=arm,seed=seed,stratum=name,n=int(mask.sum()),**{k:float(np.mean(x[mask])) for k,x in m.items()}))
    if not samples:raise ValueError('No complete run')
    for a,b in PAIRS:
        seeds=[s for s in SEEDS if (a,s) in samples and (b,s) in samples]
        if not seeds:continue
        strata_keys=('all','rare','freq_3','freq_8','high')
        for subset in ([s] for s in seeds):
            for name in strata_keys:
                mask=strata(meta)[name];keys=list(samples[a,subset[0]])
                x=np.column_stack([samples[a,subset[0]][k][mask].astype(float)-samples[b,subset[0]][k][mask].astype(float) for k in keys])
                lo,hi=bootstrap(x,meta['combo'][mask],np.random.default_rng(701),reps)
                for j,k in enumerate(keys):
                    diffs.append(dict(comparison=a+'-'+b,seeds=str(subset[0]),stratum=name,n=int(mask.sum()),metric=k,
                        difference=float(x[:,j].mean()),lo95=lo[j],hi95=hi[j]))
        if len(seeds)==1:continue
        for name in strata_keys:
            mask=strata(meta)[name];keys=list(samples[a,seeds[0]])
            x=np.stack([np.column_stack([samples[a,s][k][mask].astype(float)-samples[b,s][k][mask].astype(float) for k in keys]) for s in seeds])
            lo,hi=bootstrap(x.mean(0),meta['combo'][mask],np.random.default_rng(701),reps)
            for j,k in enumerate(keys):
                diffs.append(dict(comparison=a+'-'+b,seeds='paired_mean_'+'_'.join(map(str,seeds)),stratum=name,n=int(mask.sum()),metric=k,
                    difference=float(x[:,:,j].mean()),lo95=lo[j],hi95=hi[j]))
    for arm in ARMS:
        r=[z for z in summ if z['arm']==arm]
        if not r:continue
        cuts.append(dict(arm=arm,seeds=len(r),**{k:float(np.mean([z[k] for z in r])) for k in ('test_rare_acc','test_high_acc','test_rare_nll','test_high_nll','init_nll')},
              reached_70_pct=sum(z['first_sustained_70pct_step'] is not None for z in r)))
    csv_rows(out/'initial_write_norms.csv',write_norms)
    csv_rows(out/'runs.csv',summ);csv_rows(out/'arm_means.csv',cuts);csv_rows(out/'validation_curves.csv',curves)
    csv_rows(out/'short_long_edits_by_frequency_distance.csv',detailed);csv_rows(out/'paired_question_intervals.csv',diffs)
    plot(curves,out)
    percent=lambda v:f'{100*v:.2f}%'
    report=['# 中间层双路训练结果','',f'每组每种子使用相同训练题序，最多 500 次更新。当前有 {len(samples)} 个训练与测试均结束的运行。','',
            '| 架构 | 配对种子数 | 测试稀有准确率 | 测试高频准确率 | 稀有答案 NLL | 验证连续两次达到 70% 的种子 |',
            '|---|---:|---:|---:|---:|---:|']
    names=dict(A='A 原生单路',B='B 保留原谱的双路',C='C 按谱拆分并打平',D='D 随机拆分并打平')
    for r in cuts:
        report.append(f"| {names[r['arm']]} | {r['seeds']} | {percent(r['test_rare_acc'])} | {percent(r['test_high_acc'])} | {r['test_rare_nll']:.3f} | {r['reached_70_pct']}/{r['seeds']} |")
    report+=['','测试每个组合 256 题，稀有和高频各四个组合。NLL 计算全词表中唯一监督答案的负对数概率，单位为 nat。初始准确率、每次更新读入词元数、各自的训练时间见 runs.csv 和 validation_curves.csv。','',
            '## 更换架构后，同一批题的表现改了多少','',
            '| 比较 | 测试题组 | 准确率变化（百分点） | 题级配对 95% 区间（百分点） |',
            '|---|---|---:|---:|']
    for r in diffs:
        if r['seeds'].startswith('paired_mean') and r['metric']=='short_acc' and r['stratum'] in ('rare','high'):
            report.append(f"| {r['comparison']} | {'稀有' if r['stratum']=='rare' else '高频'} | {100*r['difference']:+.2f} | [{100*r['lo95']:+.2f}, {100*r['hi95']:+.2f}] |")
    report+=['','在每个组合内部按基础题重抽 1,000 次，同一道题在不同架构、种子和文本编辑中保持配对。以上区间以所列种子为条件。独立种子数为三，种子逐项结果存于 paired_question_intervals.csv。','',
            '## 改变检索距离与关键事实','',
            '| 架构 | 原题正确 | 加长后正确 | 关键编辑前后均正确 | 无关编辑前后均正确 |',
            '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        rows=[r for r in detailed if r['arm']==arm and r['stratum']=='all']
        if rows:
            vals=[percent(float(np.mean([r[k] for r in rows]))) for k in ('short_acc','long_acc','flip_both_correct','ctrl_both_correct')]
            report.append('| '+' | '.join([names[arm]]+vals)+' |')
    report+=['','以上百分比的题目分母均为 4,096 个独立基础题，每个种子评分后再取均值。完整频次、距离及二者交叉的结果在 short_long_edits_by_frequency_distance.csv。候选同分时主指标按预先固定的候选次序取首项，表中另给出对同分候选均匀决胜的期望正确率。','',
            '![Held-out learning curves](split_learning_curves.png)','','[Wikipedia 九个粗细类组合的泛化复核](wikipedia_generalization.md) · [输出精度复读](readout_precision.md)','']
    (out/'architecture_results.md').write_text('\n'.join(report))
    (out/'method.json').write_text(json.dumps(dict(seeds=list(SEEDS),reps=reps,bootstrap='paired base questions sampled with replacement within 16 original compositions. Same draw for both arms, all text variants and all seeds. Paired mean conditions on observed seeds.',curve_band='range of paired seeds',chance=.25,threshold=.7,units='Accuracy differences are fractions; NLL differences are nats per answer',complete=len(samples)==12),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--partial',action='store_true');p.add_argument('--reps',type=int,default=1000);a=p.parse_args()
    main(a.root,a.partial,a.reps)
