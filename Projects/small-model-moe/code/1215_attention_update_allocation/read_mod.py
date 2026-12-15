"""Audit S3, including exact ties, expert-vs-gain interventions and cache fidelity."""
import numpy as np,pandas as pd,json,os
from read_real import ROOT,read
from read_s2 import boot
from read_syn import reduce_run
OUT=ROOT/'mod_results'
def save(df,n):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')
def summarize(path,dev):
    assert (path/'DONE').exists()
    pre='dev'if dev else 'test'
    arms=[];tr=[];checks=[];individual=[]
    for p in sorted(path.glob('seed*')):
        meta=read(p/'setting.json')
        assert meta['actual_rare_count']==1024
        for k,rates in read(p/'order.json'):
            d=p/(k+'_%g_%g'%tuple(rates))
            rec,series=reduce_run(d/'result.json')
            res=read(d/'result.json')
            q={} if dev else read(d/'qual.json')
            info=dict(method=k,lr=rates[0],fast=rates[1],primary=True if dev else q['primary'])
            rec.update(info)
            rec['attained']=int(rec['confirm']is not None)
            rec['restricted']=rec['confirm'] or rec['tokens']
            rec['score']=rec['end_tail']+10*rec['end_old']
            if not dev:
                diag=q['diagnostic']
                if diag:
                    for test in ['off','swap','mean','wording','no_mod','mod_only','both']:
                        if test in diag:
                            for z in ['tail','old','macro_acc','unseen','general']:
                                rec[test+'_'+z]=diag[test][z]-diag['normal'][z]
                    rec['channel_sd']=diag.get('channel_sd')
                    rec['saturated']=diag.get('saturated')
                if 'deployment'in q:
                    vals={k:v for k,v in q['deployment'].items() if not isinstance(v,list)}
                    checks.append(dict(seed=meta['seed'],**info,**vals))
                if info['primary']:
                    for j,cell in enumerate(meta['rare']):
                        item=dict(seed=meta['seed'],**info,cell=cell,index=j,town=meta['towns'][cell//16],
                                job=meta['roles'][cell%16],default=meta['tools'][cell%16],actual=meta['tools'][meta['answers'][cell]],
                                count=meta['exposures'][cell])
                        for when,step in [('mix',-3),('end',-1)]:
                            h=res['hist'][step]
                            item.update({when+'_'+f:h['cell_'+f][j] for f in ['nll','acc','new']})
                        individual.append(item)
            arms.append(rec)
            tr.extend([{**row,**info} for row in series])
    df=pd.DataFrame(arms)
    assert not df.duplicated(['seed','method','lr','fast']).any()
    save(df,pre+'_arms');save(pd.DataFrame(tr),pre+'_curves')
    print(pre,len(df),'steps',df.tokens.sum()/896,'tokens',df.tokens.sum())
    m=df.groupby(['method','lr','fast','primary'],as_index=False).mean(numeric_only=True)
    save(m,pre+'_mean')
    if dev:
        assert len(df)==408
        pick=m.sort_values(['score','lr','fast']).drop_duplicates('method')
        save(pick,'pick')
        print(pick[['method','lr','fast','end_tail','end_old','end_general','score']].round(6).to_string(index=False))
        return pick.set_index('method')[['lr','fast']]
    save(pd.DataFrame(individual),'cells')
    check=pd.DataFrame(checks);save(check,'deployment')
    assert len(check)==17*16
    print('cache',len(check),check[['max_diff','prefill_max','prefix_diff','sparse_max']].max().to_dict(),
         'mismatches',check[['sparse_arg','step_arg','prefill_arg']].sum().to_dict())
    prim=df[df.primary]
    assert len(prim)==17*16 and prim.groupby('method').size().eq(16).all()
    sample=m[m.primary].set_index('method')
    a=sample.loc['preMul']
    pairs=[]
    for name,x in [('tuned',prim),('matched',df[(df.lr==a.lr)&(df.fast==a.fast)])]:
        for l in ['vMul','vRank','preMul','readGateMul','preMul8','preAdd','value','read','preRank','preSham']:
            if l not in x.method.unique():continue
            left=x[x.method==l].set_index('seed')
            for r in x.method.unique():
                if r==l:continue
                right=x[x.method==r].set_index('seed')
                for metric in ['mix_tail','end_tail','end_old','end_general','end_unseen','end_macro_acc','end_unseen_acc',
                             'end_weighted_tail','end_first10','end_last10','replay_delta','attained','restricted','train_s']:
                    delta=left[metric]-right[metric]
                    pairs.append(dict(rates=name,left=l,right=r,metric=metric,**boot(delta)))
    paired=pd.DataFrame(pairs);save(paired,'paired')
    print(sample.sort_values('end_tail')[['lr','fast','mix_tail','end_tail','end_macro_acc','end_old','end_general','end_unseen',
                    'attained','swap_tail','mod_only_tail','off_tail']].round(4).to_string())
    print(paired[(paired.rates=='tuned')&(paired.left=='preMul')&(paired.metric=='end_tail')][['right','delta','lo','hi','wins']].round(4).to_string(index=False))
    return sample[['lr','fast']]
if __name__=='__main__':
    d=ROOT/('moddev-'+os.environ.get('MDEV_VERSION','r6'))
    t=ROOT/('modtest-'+os.environ.get('MTEST_VERSION','r6'))
    a=summarize(d,True)
    if (t/'DONE').exists():
        b=summarize(t,False)
        assert a.sort_index().equals(b.sort_index())
