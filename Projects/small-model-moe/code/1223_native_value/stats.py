"""Paired document bootstrap. All effects relative to each reader's own baseline."""
from pathlib import Path
import os,csv,numpy as np
raw,old,log=[Path(os.environ[x]) for x in ['NV_RAW','XW','NV_LOG']]
boot=np.random.default_rng(122322).multinomial(512,np.full(512,1/512),5000).astype(float)/512
def results(y):
    assert y.shape==(512,) and np.isfinite(y).all()
    v=boot@y
    return (y.mean(), *np.quantile(v,[.025,.975,.025/3,1-.025/3]))
rows=[];summary=[]
for s in [6000,3000]:
    p=raw/f'native{s}.npz'
    if not p.exists():continue
    r=np.load(p);d=np.load(old/f'depth{s}.npz');m=np.load(old/f'match{s}.npz')
    assert np.max(abs(r['base']-d['E']))<1e-4
    def read(z,k):
        q=z[k].astype('d')
        assert q.shape==(512,32)
        return q.mean(axis=1)
    print('step',s,'mean native nll',r['base'].astype('d').mean())
    for paired in [False,True]:
        label='matched' if paired else 'raw'
        print(label,'reader value history D lower98.33 upper98.33   Dpositive')
        for b in (2,5,8):
            a=b-1;av,bv=str(a),str(b)
            dv,dh=('value','hist') if paired else ('swap','insert')
            def collect(u,v,h,base):
                z=read(u,v)-base;y=read(u,h)-base
                return dict(new=z,history=y,D=y-z)
            direct=collect(r,bv+dv,bv+dh,read(r,'base'))
            prev=collect(m if paired else d,av+dv,av+dh,read(d,av+'Fb'))
            diff={k:direct[k]-prev[k] for k in prev}
            for name,vals,layer in [('native',direct,b),('later',prev,b+1),('native_minus_later',diff,b)]:
                for k,y in vals.items():
                    rows.append((s,b,layer,name,label,k,512,int((y>0).sum()),*results(y)))
                v,h,q=vals.values()
                if name!='native_minus_later':
                    print(layer,' '.join(f'{x:+.6f}' for x in [v.mean(),h.mean(),q.mean(),*results(q)[-2:]]),int((q>0).sum()))
                    summary.append((s,label,b,layer,name,v.mean(),h.mean(),*results(q)))
        vals=[(z[2],z[3]) for z in summary if z[0]==s and z[1]==label]
        assert len(set(vals))==6
assert len(summary)==24
for fname,fields,records in [('effects','step fusion reader mode scale variable n positive mean lo95 hi95 lo9833 hi9833',rows),('overview','step scale fusion reader mode replace_new restore_history D lo95 hi95 lo9833 hi9833',summary)]:
    with (log/(fname+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(records)
