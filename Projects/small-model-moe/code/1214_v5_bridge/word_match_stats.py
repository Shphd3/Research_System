"""Matched nominal update under a range of public accuracy budgets. No retuning."""
from word_stats import first,js,sha,dump,WORK,sys
import os
from pathlib import Path
import numpy as np,pandas as pd

def run(folder,save):
    d=WORK/folder;base=WORK/save;base.mkdir()
    spec=js(d/'done.json')['spec'];rows=[];baseline=None;paths=[]
    for seed in range(17321,17329):
        root=d/str(seed)
        r=js(root/'conditions.json')
        assert r['spec']==spec and r['seed']==seed and r['steps']==2000
        for f,q in [('final.pt','params'),('scores.npz','scores')]:assert r[q]==sha(root/f)
        z=np.load(root/'scores.npz')
        hist=z['history'];assert hist.shape==(2001,9,25,3)
        assert np.isfinite(hist).all() and np.isfinite(z['train']).all() and (z['counts'].sum(-1)==256).all()
        if baseline is None:baseline=hist[0,0]
        assert np.max(abs(hist[0]-baseline))<.00001
        for j,(form,tag,q,v,g,h) in enumerate(spec):
            p=hist[:,j]
            rn=p[:,0,0];acc=p[:,0,1];mx=p[:,1:,0].max(1)
            change=np.maximum.accumulate(rn-rn[0]);minacc=np.minimum.accumulate(acc)
            assert rn[0]<=.01 and acc[0]>=.99
            head=dict(profile=form,tag=tag,seed=seed,qk=q,v=v,qk_tail=q*g,v_tail=v*h)
            for i in range(0,len(p),10):
                paths.append(dict(**head,step=i,public=rn[i],worst_public=change[i],min_top1=minacc[i],worst=mx[i]))
            for budget in [.0025,.005,.01]:
                ok=(change<=budget)&(minacc>=acc[0]-.01)
                f=first(mx<=.01,100);s=first((mx<=.01)&ok,100)
                assert s<0 or f==s
                rows.append(dict(**head,budget=budget,initial=rn[0],max_delta=change[-1],min_acc=minacc[-1],first_breach=first(~ok,1),
                    tail_only=f,passed=s>=0,start=s,confirm=s+99 if s>=0 else -1,delta_until=change[f+99] if f>=0 else np.nan,
                    late_worst=mx[-100:].mean(),guarded_through_end=ok[-1]))
    trial=pd.DataFrame(rows);summary=[]
    for (form,tag,budget),p in trial.groupby(['profile','tag','budget'],sort=False):
        assert len(p)==8
        t=p.tail_only;u=p.start
        summary.append(dict(profile=form,tag=tag,budget=budget,n=len(p),passed=p.passed.sum(),guarded=p.guarded_through_end.sum(),
          median_start=u.median() if min(u)>=0 else '',median_confirm=u.median()+99 if min(u)>=0 else '',
          n_tail=(t>=0).sum(),median_tail=t.median() if min(t)>=0 else '',
          min_delta=p.delta_until.min(),median_delta=p.delta_until.median(),max_delta=p.delta_until.max(),
          min_acc=p.min_acc.min(),mean_final=p.late_worst.mean()))
    for name,u in [('summary',pd.DataFrame(summary)),('trials',trial),('curves',pd.DataFrame(paths).groupby(['profile','tag','step'],as_index=False)[['public','worst_public','min_top1','worst']].mean())]:
        u.to_csv(base/(name+'.csv'),mode='x',index=False)
        u.to_csv(Path(os.environ['SYS'])/f'daily_research_reports/1214/meeting_report/v5/data/roster-dose-{name}.csv',index=False,float_format='%.10g')
    dump(base/'verified.json',dict(seeds=8,labels_per_stream=512000,steps=2000,clusters=24,intervals=100))
if __name__=='__main__':run(*sys.argv[1:])
