"""Single shared schedule versus fixed-dose baselines. Confirmation time is primary here."""
from word_stats import first,js,sha,dump,WORK,sys
from pathlib import Path
import os,numpy as np,pandas as pd
p=WORK/sys.argv[1];dest=WORK/sys.argv[2];dest.mkdir()
w=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
names=js(p/'done.json')['tags']
assert names==['shared10','shared20','split20','ramp']
long=[];paths=[];summary=[];contrast=[];err=[]
for k in range(17521,17529):
    d=p/str(k);a=js(d/'conditions.json')
    assert a['scores']==sha(d/'scores.npz') and sha(d/'final.pt')==a['params']
    assert a['tags']==names and a['targets']==256000
    assert a['reload_error']<1e-6 and a['initial_match']<1e-6
    z=np.load(d/'scores.npz')
    u=z['history'];assert u.shape==(1001,4,25,3) and np.isfinite(u).all()
    assert (z['counts'].sum(-1)==256).all()
    err.append(np.max(abs(u[:101,0]-u[:101,3])))
    assert err[-1]<1e-5
    for j,tag in enumerate(names):
        h=u[:,j];mx=h[:,1:,0].max(1)
        v=h[:,0,0];acc=h[:,0,1];delta=v-v[0]
        assert v[0]<=.01 and acc[0]>=.99
        ok=np.minimum.accumulate((delta<=.005)&(acc>=acc[0]-.01))
        fit=first(mx<=.01,100);q=first((mx<=.01)&ok,100)
        long.append(dict(seed=k,tag=tag,tail_only=fit,first_breach=first(~ok,1),passed=q>=0,start=q,confirm=q+99 if q>=0 else -1,
            through_window=max(delta[:fit+100]) if fit>=0 else np.nan,worst_public=max(delta),min_accuracy=min(acc),
            late=mx[-100:].mean(),last=v[-1]))
        for t in range(0,1001,5):paths.append(dict(seed=k,tag=tag,step=t,tail=mx[t],public=v[t],change=delta[t]))
u=pd.DataFrame(long)
for tag in names:
    t=u[u.tag==tag];qual=t.passed.all()
    r=dict(tag=tag,n=8,passed=t.passed.sum(),guarded=(t.first_breach<0).sum(),n_tail=(t.tail_only>=0).sum(),
        median_tail=t.tail_only.median() if (t.tail_only>=0).all() else '',start=t.start.median() if qual else '',
        confirm=t.confirm.median() if qual else '',min_delta=t.through_window.min(),max_delta=t.through_window.max(),
        median_delta=t.through_window.median(),min_acc=t.min_accuracy.min(),worst100=t.late.mean())
    summary.append(r)
    for v in names:
        b=u[u.tag==v]
        if v!=tag and b.passed.all() and qual:
            assert np.array_equal(t.seed,b.seed)
            s=t.start.to_numpy()/b.start.to_numpy();c=t.confirm.to_numpy()/b.confirm.to_numpy()
            contrast.append(dict(base=tag,alternative=v,n=8,start_ratio=np.median(s),confirm_ratio=np.median(c),
                min_confirm=c.min(),max_confirm=c.max(),wins=(c>1).sum()))
for name,table in [('summary',summary),('trials',long),('paired',contrast),('curves',pd.DataFrame(paths).groupby(['tag','step'],as_index=False)[['tail','public','change']].mean())]:
    if len(table)==0: continue
    df=pd.DataFrame(table)
    df.to_csv(dest/(name+'.csv'),index=False)
    df.to_csv(w/f'roster-ramp-{name}.csv',index=False,float_format='%.10g')
dump(dest/'verified.json',dict(n=8,steps=1000,targets=256000,same_first100_max_error=float(max(err)),src=sha(Path(__file__))))
print(pd.DataFrame(summary).to_string(index=False))
