"""python replay.py -- requires only NumPy and files inside this folder."""
import csv,itertools
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
z=np.load(p/'sequence_sums.npz')
d=z['den']
draw=np.random.default_rng(17).integers(1024,size=(2000,1024))
multiplicity=np.zeros((2000,1024),dtype=np.float64)
for row,sample in zip(multiplicity,draw):row[:]=np.bincount(sample,minlength=1024)
bootden=multiplicity@d.T
with (p/'scores.csv').open('w') as s,(p/'paired.csv').open('w') as c:
 sw,cw=csv.writer(s),csv.writer(c)
 sw.writerow(['budget','model','metric','weight','nll']);cw.writerow(['budget','variant','reference','metric','delta_nll','lo95','hi95'])
 for tag in ['500M','1B','3B']:
  models=[m for m in ['A0','HD4-T','Qwen-HD4-Oracle'] if tag+'_'+m in z]
  for m in models:
   vals=z[tag+'_'+m].sum(1)/d.sum(1)
   sw.writerows(zip([tag]*len(d),[m]*len(d),z['bands'],d.sum(1),vals))
  for base,m in itertools.combinations(models,2):
   diff=z[tag+'_'+m]-z[tag+'_'+base]
   lo,hi=np.quantile((multiplicity@diff.T)/bootden,[.025,.975],axis=0)
   cw.writerows(zip([tag]*len(d),[m]*len(d),[base]*len(d),z['bands'],diff.sum(1)/d.sum(1),lo,hi))
