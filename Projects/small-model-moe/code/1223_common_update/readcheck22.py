from stat22 import E,W,output,stats
from probes21 import readout,hit
import statcommon as sc
import os,numpy as np
from pathlib import Path
rows=[];checks=[]
for name,s in [('base',61036),('full',3000),('full',6000)]:
    path=Path(os.environ['SJ'])
    f=np.load(path/f'feats_{name}_{s:06}.npz')
    z=np.load(path/f'slot_read_{name}_{s:06}.npz')
    for t in ['','_end']:
        a,b=[hit(readout(f[x+t])) for x in ['F4','F7']]
        for g in range(3):
            dx=b[...,g]-a[...,g]
            rows.append(dict(step=s,view=t or 'mean',task=g+1,**sc.stats(dx.mean(-1))))
    a,b=[sc.margin(z,k) for k in ('native','no0')]
    for g in range(3):
        x,y=[q[...,g]>0 for q in (a,b)]
        checks.append(dict(step=s,task=g+1,native=x.sum(),no0=y.sum(),lost=(x&~y).sum(),gained=(y&~x).sum(),**stats((y.astype(float)-x).mean(-1))))
output('read_check',rows);output('answer_check',checks)
