"""Verify all per-world records and publish compact, paired numeric tables."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def load(p):
    return json.loads(p.read_text())


def report(root,out,label=None):
    assert (root/'DONE').is_file()
    previous=root.parent/'r1' if label else root
    lr=load(previous/'mix.json')['lr']
    rates=load(previous/'rates.json')
    use_dev=(previous/'DEV_ONLY').exists()
    if label:
        assert use_dev and label in ('early','long')
    seeds=range(2026121501,2026121505) if use_dev else range(2026121551,2026121559)
    rng=np.random.default_rng(121502)
    boot=rng.integers(0,len(seeds),size=(10000,len(seeds)))
    grads,curves,bases,choices,overlaps=[],[],[],[],[]
    for seed in seeds:
        origin=previous/str(seed)
        d=root/label/str(seed) if label else origin
        measurements=origin if label=='early' else d
        x=pd.read_csv(measurements/'gradient.csv')
        manifest=load(origin/'warm/manifest.json')
        assert manifest['seed']==seed and manifest['actual_rare_count']==1024
        assert len(x)==2688 and x.groupby(['block','definition','part']).size().eq(42).all()
        assert (x.seed==seed).all() and len(x.drop_duplicates(['cell','block','definition','part']))==2688
        grads.append(x)
        mixed=d/('mix'+str(lr))
        start=load(d/'start.json') if label else load(mixed/'result.json')['curve']['640']
        dirs=load(measurements/'directions.json')
        for k in 'qkvo':
            sets=dirs[k]['indices']
            for a in ['F','E','S','T','RND']:
                sel=sets[a]
                scores=dirs[k]['scores'][a]
                assert list(np.argsort(-np.array(scores),kind='stable')[:8])==sel
                choices.append(dict(seed=seed,block=k,definition=a,indices=' '.join(map(str,sel)),
                                    cutoff=scores[sel[-1]]))
                for b in ['F','E','S','T','RND']:
                    overlaps.append(dict(seed=seed,block=k,left=a,right=b,
                                         n=len(set(sel).intersection(sets[b]))))
            for mode in (['shared'] if use_dev and not label else ['shared','half','random','split']):
                arm=d/(k+'_'+mode+'_'+str(rates[k]))
                r=load(arm/'result.json')
                assert r['tokens']==128*896 and r['events']['last_step']==128
                assert abs(r['curve']['0']['tail']-start['tail'])<1.e-5
                assert abs(r['curve']['0']['old']-start['old'])<1.e-5
                for step,p in r['curve'].items():
                    curves.append(dict(seed=seed,block=k,mode=mode,step=int(step),lr=r['lr'],
                                       **{z:p[z] for z in ('old','tail','general','macro_acc','old_acc','unseen','unseen_acc')}))
        bases.append(dict(seed=seed,mix_lr=lr,qualifies=start['macro_acc']>=.7 and start['old_acc']>=.95,
                          **{z:start[z] for z in ('old','tail','general','macro_acc','old_acc','unseen','unseen_acc')}))
    curves=pd.DataFrame(curves)
    bases=pd.DataFrame(bases)
    data=pd.concat(grads,ignore_index=True)
    full=data[data.part=='ALL'].copy().set_index(['seed','cell','block']).sort_index()
    seg=data[data.part!='ALL'].copy()
    # Post hoc diagnostic. Remove each side's share of gradient length on the
    # same-profession comparison only. The full target norm is common to all
    # bases for the same rule; this is not an unweighted mean cosine.
    length=np.sqrt(seg.source_share*seg.target_share)
    seg['same_matched_lengths']=seg.same/length.where(length>1.e-10)
    audit={}
    for a in ('F','E','S','T','RND'):
        summed=seg[seg.definition==a].groupby(['seed','cell','block']).sum(numeric_only=True).sort_index()
        for col in ('extra','same','other','raw_same','same_reword','batch_mean','batch_cov','same_other_gap_raw'):
            err=(summed[col]-full[col]).abs().max()
            audit[col]=max(float(err),audit.get(col,0.))
            assert err<1.e-5*max(1.,full[col].abs().max())
        for col in ('source_share','target_share'):
            gap=abs(summed[col]-1)
            audit[col]=max(float(gap.max()),audit.get(col,0.))
    print('additivity checks',audit)
    full['same_worse']=full.measured_extra>0
    full['mae']=(full.extra-full.measured_extra).abs()
    full['correct_sign']=full.extra*full.measured_extra>0
    seg['same_worse']=seg.extra>0
    by=['seed','block','definition','part']
    stats=seg.groupby(by)[['same','other','extra','same_worse','source_share','target_share','same_reword',
                           'raw_same','same_other_gap_raw','batch_mean','batch_sd','batch_harm','batch_cov','same_matched_lengths']].mean()
    stats=stats.reset_index()
    # Decompose variance via covariance with total, never sum standard deviations.
    for (s,k),x in stats.groupby(['seed','block']):
        variance=full.loc[(s,slice(None),k),'batch_cov'].mean()
        stats.loc[x.index,'variance_fraction']=x.batch_cov/variance if variance>0 else np.nan
    table=stats.groupby(by[1:]).mean(numeric_only=True).drop(columns='seed')
    table['n_positive']=stats.assign(pos=stats.extra>0).groupby(by[1:]).pos.sum()
    table=table.reset_index()
    table['above_random']=table.apply(lambda row:row.extra>table[(table.block==row.block)&
                                    (table.definition=='RND')&(table.part==row.part)].extra.iloc[0],axis=1)
    table['nominated']=(table.n_positive>=7)&(table.extra>0)&table.above_random
    total=full.groupby('block')[['same','other','extra','measured_same','measured_other','measured_extra',
                                 'same_worse','correct_sign','mae','same_reword','batch_mean','batch_sd']].mean()
    total['n_more_harm']=full.groupby('block').same_worse.sum()
    total['n_rules']=full.groupby('block').size()
    total['worlds_positive']=(full.groupby(['seed','block']).measured_extra.mean()>0).groupby('block').sum()
    print('starting points\n',bases.to_string(index=False))
    print('one step\n',total.to_string())
    print(table.pivot(index=['block','definition'],columns='part',values='extra').to_string())
    out.mkdir(exist_ok=True,parents=True)
    def save(df,name):
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.11g')
    save(total.reset_index(),'one_step')
    save(full.reset_index(),'one_step_rules')
    save(seg[['seed','cell','exposures','block','definition','part','same','other','extra',
              'source_share','target_share','same_matched_lengths','raw_same','batch_mean','batch_sd','batch_cov']],
         'rule_parts')
    save(table,'decomposition')
    save(stats,'world_parts')
    save(pd.DataFrame(choices),'directions')
    save(pd.DataFrame(overlaps).groupby(['block','left','right']).n.mean().reset_index(),'overlap')
    save(bases,'start')
    save(curves,'curves')
    if use_dev and not label:
        return
    results=[]
    for k in 'qkvo':
        frame=curves[(curves.block==k)&(curves.step==128)].pivot(index='seed',columns='mode')
        tail=frame['tail']
        delta=tail['split']-tail['shared']
        lo,hi=np.quantile(delta.to_numpy()[boot].mean(1),[.025,.975])
        def extra(key):
            return (frame[key]['split']-frame[key]['shared']).mean()
        results.append(dict(block=k,**tail.mean().to_dict(),shared_harm=tail.shared.mean()-bases['tail'].mean(),
              delta=delta.mean(),wins=(delta<0).sum(),lo=lo,hi=hi,old=extra('old'),general=extra('general'),
              unseen=extra('unseen'),acc=extra('macro_acc'),q_gate=int(bases.qualifies.sum())))
    results=pd.DataFrame(results)
    print('full split\n',results.to_string(index=False))
    save(results,'retention')


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
