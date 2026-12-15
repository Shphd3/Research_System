"""S9. Read the historical buffer and score only world-paired changes, including wholly absent pairs."""
from read_s2 import ROOT,read,boot
from read_fold_syn import save
import sys
import numpy as np,pandas as pd
def scan(tag):
    path=ROOT/'resume-c1'/tag
    assert (path/'DONE').is_file()
    rows=[];cases=[]
    for p in sorted(path.glob('seed*/*/result.json')):
        u=read(p)
        assert u['tokens']==57344 and u['steps']==64 and u['tokens_before']==688128 and len(u['trace'])==64 and np.isfinite(u['trace']).all()
        rows.extend([{**s,'wall':u['seconds']}for s in u['scores']])
        cases.append(pd.read_csv(p.parent/'items.csv'))
    d=pd.DataFrame(rows);q=pd.concat(cases,ignore_index=True)
    assert len(cases)==48 and len(q)==len(d)*42
    shared=q.groupby(['seed','index'])
    assert shared.recent.nunique().max()==1 and shared.cell.nunique().max()==1
    assert not q.duplicated(['arm','seed','index','method']).any()
    save(d,'memory_'+tag+'_overall')
    save(q,'memory_'+tag+'_cells')
    fresh=q[(q.recent==0)&(q['count']>0)]
    print('worlds, stages, count, absent, absent and previously seen',d.seed.nunique(),len(d),len(q),len(q[q.recent==0]),len(fresh))
    key=['arm','seed','method']
    g=q[q.method=='origin'].set_index(['arm','seed','cell'])
    q=q.join(g[['hit','unseen']].rename(columns={'hit':'origin_hit','unseen':'orig_nll'}),on=['arm','seed','cell'],validate='m:1')
    q['regain']=(q.origin_hit==0)&(q.hit==1)
    q['damage']=(q.origin_hit==1)&(q.hit==0)
    q['lost']=(q.after_mix==1)&(q.after_replay==0)
    q['recover']=(q.acc==1)&q.lost
    world=[]
    for name,ss in [('all',q),('absent',q[q.recent==0]),('seen',q[q.recent>0]),('prior_only',q[(q.recent==0)&(q['count']>0)])]:
        for (a,seed,mode),t in ss.groupby(key):
            world.append(dict(group=name,arm=a,seed=seed,method=mode,n=len(t),lost=t.lost.sum(),recover=t.recover.sum(),
                 hits=t.hit.sum(),gain=t.regain.sum(),damage=t.damage.sum(),new=t.unseen.mean(),new_acc=t.hit.mean(),nll=t.nll.mean(),acc=t.acc.mean(),
                 prior=t['count'].sum(),in_buffer=t.recent.sum()))
    y=pd.DataFrame(world)
    save(y,'memory_'+tag+'_worlds')
    summary=y.groupby(['group','arm','method'],as_index=False).agg({**{k:'sum'for k in ('n','lost','recover','hits','gain','damage','in_buffer','prior')},
            **{k:'mean'for k in ('new','new_acc','nll','acc')},'seed':'size'})
    save(summary,'memory_'+tag+'_summary')
    save(d.groupby(['arm','method'],as_index=False).mean(numeric_only=True),'memory_'+tag+'_mean')
    pairs=[]
    for group,p in y.groupby('group'):
        for arm in ('read','value'):
            for a in ('cal1','cal2'):
                x=p[(p.arm==arm)&(p.method==a)].set_index('seed')
                for b in ('origin','top1','replay8','replay16','replay64','dense8','dense64'):
                    u=p[(p.arm.eq('dense')&p.method.eq(b.replace('dense','replay')))if b.startswith('dense')else(p.arm.eq(arm)&p.method.eq(b))].set_index('seed')
                    for m in ('new','new_acc','nll','acc'):
                        diff=(x[m]-u[m]).sort_index()
                        assert len(diff)==16 and np.isfinite(diff.values).all()
                        pairs.append(dict(group=group,arm=arm,left=a,right=b,metric=m,**boot(diff)))
    save(pd.DataFrame(pairs),'memory_'+tag+'_paired')
    print(summary.query("arm=='value' and group in ('prior_only','all')")[['group','method','n','new','new_acc','acc','lost','recover','gain','damage']].round(4).to_string(index=False))
if __name__=='__main__':scan(sys.argv[1])
