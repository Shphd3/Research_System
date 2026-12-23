"""Compute matched row-level bootstrap intervals; do not pool steps, arms or data panels."""
import sys,os,csv,functools
from pathlib import Path
import numpy as np
O=Path(os.environ['OUTP']);L=Path(os.environ['LPR'])
def write(n,rows):
 file=L/n
 with open(file,'x',newline='') as fd:
  w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@functools.lru_cache(maxsize=8)
def boot(N):
 return np.random.default_rng(122223).multinomial(N,np.full(N,1/N),3000).astype(float)
def info(v,c,m=1):
 assert len(v)%m==0
 v=v.reshape(len(v)//m,m,-1).sum(1)
 c=c.reshape(len(c)//m,m).sum(1)
 b=boot(len(c));r=(b@v)/(b@c)[:,None]
 return np.vstack((v.sum(0)/c.sum(),np.quantile(r,[.025,.975],axis=0))).T
def join(x):return np.concatenate([x,x.sum(1,keepdims=True)],1)
def make(step):
 a,b=[np.load(O/f'{arm}{step}_p012.npz') for arm in ('base','reuse')]
 assert np.array_equal(a['targets'],b['targets'])
 target=join(a['targets']);assert (target[:,-1]==1023).all()
 main=[];switch=[];reads=[]
 labels=['nll','mass','within','rank','top1','top5','within_rank','within_top1','within_top5']
 for panel,slc in [('seen',slice(0,1024)),('hold',slice(1024,None))]:
  c=target[slc]
  u,v=[join(o['native'][slc]) for o in (a,b)]
  for group in range(6):
   counts=c[:,group];xi=u[:,group];yi=v[:,group]
   xx=xi.sum(0)/counts.sum();yy=yi.sum(0)/counts.sum()
   for block in (1,8):
    for idx,(k,(d,lo,hi)) in enumerate(zip(labels,info(yi-xi,counts,block))):
     main.append(dict(step=step,panel=panel,n_rows=len(c),block=block,group=group,targets=int(counts.sum()),measure=k,base=xx[idx],reuse=yy[idx],delta=d,lo=lo,hi=hi))
     if k in ['nll','mass','within','within_top1'] and group in [0,3,4,5] and block==1:
      print(step,panel,group,k, ('%+.6f [%+.6f,%+.6f]'%(d,lo,hi)))
 S=len(a['switch']);ids=slice(1024,1024+S)
 c=target[ids]
 bo,rr=a['native'][ids,:,:3],b['native'][ids,:,:3]
 br,ro=a['switch'],b['switch']
 comp={'R_on-B_off':rr-bo,'B_on-B_off':br-bo,'R_off-R_on':ro-rr,'R_on-R_off':rr-ro,
       'R_off-B_off':ro-bo,'R_on-B_on':rr-br,'train_x_rule':(rr-ro)-(br-bo)}
 for code,o,native in [('B',a,bo),('R',b,rr)]:
  for mode in ['at3','at6','at9','oldF']:
   comp[code+'_'+mode]=o[mode]-native
 for contrast,value in comp.items():
  for g,x in enumerate(join(value).transpose(1,0,2)):
   for k,(d,lo,hi) in zip(labels[:3],info(x,c[:,g])):
    switch.append(dict(step=step,n_rows=S,group=g,targets=int(c[:,g].sum()),effect=contrast,measure=k,delta=d,lo=lo,hi=hi))
    if k=='nll' and g in (3,5):print(contrast,g,'%.6f [%.6f,%.6f]'%(d,lo,hi))
 for t in [3,6,9]:
  key='read'+str(t)
  for g,(x,y) in enumerate(zip(join(a[key]).transpose(1,0,2),join(b[key]).transpose(1,0,2))):
   for j,(d,lo,hi) in enumerate(info(y-x,c[:,g])):
    met=['gate','raw_norm','fused_norm','direct_write','fused_write','write','direct_read_cos','fused_read_cos','direct_read_change','fused_read_change'][j]
    reads.append(dict(step=step,layer=t,n_rows=S,group=g,targets=int(c[:,g].sum()),measure=met,base=x[:,j].sum()/c[:,g].sum(),reuse=y[:,j].sum()/c[:,g].sum(),delta=d,lo=lo,hi=hi))
 write(f'p0_{step}.csv',main)
 write(f'p2_effects_{step}.csv',switch)
 write(f'p2_reads_{step}.csv',reads)
 spec=sum([list(csv.DictReader((O/f'spectrum_{arm}{step}.csv').open()))for arm in ['base','reuse']],[])
 write(f'p1_{step}.csv',spec)
 for site in ['residual','attention']:
  for arm in ['base','reuse']:
   ss=[r for r in spec if r['site']==site and r['arm']==arm and int(r['layer'])>6]
   print('late',arm,site,{k:round(np.mean([float(row[k]) for row in ss]),5) for k in ['center_top8','center_erank','held_top8','in_b0','in_b3','out_b0','out_b3']})
if __name__=='__main__':
 for s in sys.argv[1:]:make(int(s))
