"""N8 holdout results. Preserve micro vs equal-stream means and avoid treating tokens as model seeds."""
import os
import numpy as np
import pandas as pd
from read_real import ROOT,read
from read_s2 import boot
def save(x,name):
    x=pd.DataFrame(x)
    x.to_csv(ROOT/'reviews'/('word_'+name+'.csv'),index=False,encoding='utf-8-sig')
    return x
def main():
    d=ROOT/os.environ.get('WORD_STAGE','word-r10')
    assert (d/'DONE').exists()
    tests=[];entries=[];runtime=[];qual=[]
    for r in range(4):
        old=ROOT/'serve-r8'/f'stream{r}'
        o=read(d/f'stream{r}.json')
        assert len(o['times'])==50
        runtime+=o['times']
        for k,info in o['cached'].items():
            qual.append(dict(stream=r,arm=k,compare_max=max(o['control_max'].values()),n3_max=max(o['replay_max'].values()),**info))
        src=np.load(old/'initial.npy')
        fm=np.load(old/'mask.npz')
        t=np.load(d/f'stream{r}.npz')
        assert len(t)==11 and src.shape==(256,64)
        # Include all wordCal interventions and unmodified baseline checks.
        for k in t:
            val=t[k]
            assert val.shape==src.shape and np.isfinite(val).all()
            for name in fm:
                mask=fm[name]
                entries.append(dict(stream=r,arm=k,panel=name,n=int(mask.sum()),nll=val[mask].sum(),init=src[mask].sum(),
                    change=float((val-src)[mask].mean()),diffto_main=float((val-t['wordCal'])[mask].mean()),
                    sum_diff=float((val-t['wordCal'])[mask].sum())))
    checks=save(qual,'quality')
    print('N8 checks',checks.n3_max.max(),checks.compare_max.max(),checks.maxlogit.max(),checks.wrong.sum(),checks.switches.sum())
    raw=save(entries,'streams')
    for (k,f),v in raw.groupby(['arm','panel']):
        z=boot(v.diffto_main)
        m=v.n.sum()
        tests.append(dict(arm=k,panel=f,total=m,micro_nll=v.nll.sum()/m,micro_delta=(v.nll.sum()-v.init.sum())/m,
            micro_cost=v.sum_diff.sum()/m,better=int((v.diffto_main>0).sum()),**z))
    scores=save(tests,'panels')
    a=scores[scores.panel=='all'][['arm','micro_nll','micro_delta','micro_cost','better','lo','hi']]
    b=scores[scores.panel=='rare'][['arm','micro_cost','better']].rename(columns={'micro_cost':'cost_rare','better':'better_rare'})
    print(a.merge(b,on='arm').round(7).to_string(index=False))
    rt=save(runtime,'times')
    assert not rt.duplicated(['batch','rank','arm','round']).any()
    u=rt.groupby(['rank','batch','arm'],as_index=False).median(numeric_only=True).drop(columns='round')
    for name in ('read','dense'):
        for col in ['pre_ms','step_ms','seq_ms']:
            index=['rank','batch']
            u[col+'_'+name]=u[col].values/u[u.arm==name].set_index(index)[col].reindex(u.set_index(index).index).values
    save(u,'timing_streams')
    mean=u.groupby(['batch','arm']).median(numeric_only=True).drop(columns='rank')
    for col in ['seq_ms','seq_ms_dense','seq_ms_read']:
        mean[col+'_min']=u.groupby(['batch','arm'])[col].min()
        mean[col+'_max']=u.groupby(['batch','arm'])[col].max()
    save(mean.reset_index(),'timing')
if __name__=='__main__':main()
