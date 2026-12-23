from pathlib import Path
import numpy as np, json,sys,csv
from analyze_a import bootstrap
root,dest=map(Path,sys.argv[1:])
rows=[json.loads(x) for x in (root/'relations.jsonl').read_text().splitlines()]
s=np.array([2*z['ans']-1 for z in rows]).reshape(2,320,2,16)[:,192:]
w=bootstrap(128,122122)
with (dest/'b_decompose.csv').open('w') as file:
 writer=csv.writer(file);writer.writerow(['arm','prompt','path','component','D_direct','D_two','I','lo','hi'])
 for arm in ('full','latest'):
    for sty in (0,1):
        d=np.load(root/f'b_{arm}_{sty}.npz')
        y=d['y'].astype(float).reshape(128,2,16,8,3)
        m=s[sty,...,None]*(y[...,1]-y[...,0])
        total=y[...,2]
        choice=np.logaddexp(0,-m)
        direction=-m/2
        mass=total-choice
        assert mass.min()>-1e-4
        confidence=np.logaddexp(-m/2,m/2)
        np.testing.assert_allclose(total,confidence+mass+direction)
        for k in [4,5,6]:
            for name,x in {'NLL':total,'mass':mass,'choice':choice,'confidence':confidence,'direction':direction}.items():
                z=(x[...,k]-x[...,0]).mean(2)
                v=z[:,1]-z[:,0]
                rec=[arm,sty,d['methods'][k],name,*z.mean(0),v.mean(),*np.quantile(w@v,[.025,.975])]
                writer.writerow(rec)
                if k==4:print(*rec[:4],*(round(i,6) for i in rec[4:]))
