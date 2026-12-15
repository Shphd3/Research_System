"""Check the replay against the preserved window histories, then summarize correlated states at the seed level."""
from natural_stream import WORK,sha,dump,fcsv
from pathlib import Path
import numpy as np,sys,pandas as pd
trace=np.dtype([('worst','f8'),('public','f8'),('idx','i4'),('clip','i4')])
d=WORK/sys.argv[1];original=WORK/'finite2';audit=[];paths=[];results=[]
conditions=['original','position','value','mean_v','mean_a']
for seed in range(121301,121333):
    for arm in ('M','Vhalf','QKhalf'):
        key=f'{seed}_{arm}'
        x=np.fromfile(original/(key+'.trace'),trace,count=15000)
        a=np.fromfile(d/(key+'.check'),trace)
        assert len(a)==len(x)==15000
        assert np.array_equal(a['clip'],x['clip']) and np.array_equal(a['idx'],x['idx'])
        v=np.fromfile(d/(key+'.weights'),float)
        old=np.fromfile(original/(key+'_10000.state'),float,count=450)
        m=np.fromfile(d/(key+'.attr'),float).reshape(10000,7)
        err=max(abs(v-old).max(),abs(a['worst']-x['worst']).max(),abs(a['public']-x['public']).max(),abs(a['worst'][5000:]-m[:,0]).max())
        assert err<1e-9 and a['public'].max()<=.001
        audit.append(dict(seed=seed,arm=arm,err=err,v_rmse=np.sqrt(m[:,5].mean()),jitter=np.sqrt(m[:,6].mean()),source=sha(original/(key+'.trace'))))
        for j,n in enumerate(conditions):
            for threshold in [.01,.006,.005,.003]:
                z=m[:,j]>threshold
                results.append(dict(seed=seed,arm=arm,mode=n,eps=threshold,exceed=z.sum(),fraction=z.mean(),average_worst=m[:,j].mean()))
            for i in range(0,10000,100):
                paths.append(dict(seed=seed,arm=arm,mode=n,start=i+5001,exceed005=(m[i:i+100,j]>.005).mean()))
for name,tab in [('audit',audit),('per_seed',results),('blocks',paths)]:fcsv(d/(name+'.csv'),tab)
u=pd.DataFrame(results)
g=u.pivot(index=['arm','eps','seed'],columns='mode',values='fraction')
summary=[]
for (arm,e),x in g.groupby(level=[0,1]):
    for n in conditions:
        y=x[n]-x.original
        summary.append(dict(arm=arm,eps=e,mode=n,n=len(y),mean=x[n].mean(),median=x[n].median(),low=x[n].min(),high=x[n].max(),delta=y.mean(),min_delta=y.min(),max_delta=y.max(),wins=(y<0).sum()))
fcsv(d/'summary.csv',summary)
dump(d/'verified.json',dict(max_error=float(max(x['err'] for x in audit)),steps=len(audit)*15000,states=len(audit)*10000,streams=32))
print(g.groupby(level=[0,1]).mean().round(5))
