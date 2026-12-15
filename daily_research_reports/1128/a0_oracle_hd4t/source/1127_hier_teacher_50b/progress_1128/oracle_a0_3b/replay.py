from pathlib import Path
import json, hashlib
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
e=out.parents[2]
q=e/'1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle'
a=e/'1125_sd_moe/runs-14-2x2/A0'
bp=e/'20261110_a5_gain_checks/data/EVAL_bin_weights.npy'
assert hashlib.sha256(bp.read_bytes()).hexdigest()=='3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99'
w=np.load(bp,mmap_mode='r').reshape(1024,2048,10)
rng=np.random.default_rng(17)
draw=rng.multinomial(1024,np.full(1024,1/1024),size=2000)
res=[]
for step in [1908,3816,11446]:
 src=a if (a/f'eval_{step:06d}.json').exists() else e/'1127_qwen_hd4_oracle/references/A0'
 loss=[]
 for folder in (src,q):
  meta=json.load(open(folder/f'eval_{step:06d}.json'))
  assert meta['eval_token_sha256']=='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
  with np.load(folder/f'positions_{step:06d}.npz') as z:
   if 'seq_ids' in z: np.testing.assert_array_equal(z['seq_ids'],np.arange(1024))
   loss.append(z['loss'].reshape(1024,2048).astype(float))
  assert abs(loss[-1].mean()-(meta['bands']['overall']['nll'] if 'bands' in meta else meta['overall']))<1e-5
 den=w.sum(axis=1,dtype=float)
 num=[np.einsum('ij,ijk->ik',l,w,optimize=True) for l in loss]
 def add(label,d,n0,n1):
  means=np.array([n0.sum(),n1.sum()])/d.sum()
  boot=(draw@(n1-n0))/(draw@d)
  lo,hi=np.quantile(boot,[.025,.975])
  res.append(dict(tokens=meta['tokens'],band=label,events=int(d.sum()),a0=means[0],oracle=means[1],delta=means[1]-means[0],lo=lo,hi=hi))
  return boot
 for j in range(10):add(str(j),den[:,j],num[0][:,j],num[1][:,j])
 boot={}
 for k,sl in [('low',slice(0,3)),('mid',slice(3,7)),('high',slice(7,10))]:
  boot[k]=add(k,den[:,sl].sum(1),num[0][:,sl].sum(1),num[1][:,sl].sum(1))
 if step==11446:
  print('low-minus-high paired CI',np.quantile(boot['low']-boot['high'],[.025,.975]))
  for f,col in [(src,'a0'),(q,'oracle')]:
   official=json.load(open(f/f'eval_{step:06d}.json'))['bands']
   for r in res[-3:]:
    if r['band'] in official:assert abs(r[col]-official[r['band']]['nll'])<1e-6
df=pd.DataFrame(res);df.to_csv(out/'frequency_nll.csv',index=False)
def read(folder,limit=None):
 rows={}
 for line in (folder/'metrics.jsonl').open():
  if not line.endswith('\n'):continue
  j=json.loads(line); t=j.get('tokens',j.get('tokens_seen')); rows[t]=j.get('loss',j.get('lm_loss'))
  if limit is not None and t>=limit:break
 ts=np.array(sorted(rows)); return ts,np.array([rows[t] for t in ts]),j
qt,qv,j=read(q);at,av,_=read(e/'20261031_dense_order_aligned_moe_baseline/runs/formal',qt[-1])
stop=min(at[-1],qt[-1]);win=50*262144
x=np.unique(np.r_[np.arange(win,stop,262144),3e9,stop]).astype(int)
def mean(t,l):
 edges=np.r_[0,t];integ=np.r_[0,np.cumsum(l*np.diff(edges))]
 return (np.interp(x,edges,integ)-np.interp(x-win,edges,integ))/win
tr=pd.DataFrame(dict(tokens=x,a0=mean(at,av),oracle=mean(qt,qv)));tr['delta']=tr.oracle-tr.a0;tr.to_csv(out/'train.csv',index=False)
print(datetime.fromtimestamp(j['time'],timezone(timedelta(hours=8))),j['step'],tr[tr.tokens.isin([3e9,stop])].to_string(index=False))
print(df[df.tokens==3e9].round(6).to_string(index=False))
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(left,right)=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
left.plot(x/1e9,tr.delta,color='#295f83',lw=1);left.axhline(0,c='#555',ls='--',lw=.8);left.set(xlabel='Training tokens (billions)',ylabel='Training NLL difference',title='Oracle minus A0 during training')
for n,c in [(500000000,'#a4adb6'),(1000000000,'#4e80a0'),(3000000000,'#00816d')]:
 v=df[(df.tokens==n)&(df.band.str.fullmatch(r'\d+'))]
 right.plot(np.arange(10),v.delta,'o-',color=c,ms=3,label=f'{n/1e9:g}B')
 if n==3000000000:right.fill_between(np.arange(10),v.lo.to_numpy(),v.hi.to_numpy(),color=c,alpha=.18)
right.axhline(0,color='#555',lw=.8,ls='--');right.set(xlabel='SAE feature frequency bin (low to high)',ylabel='Held-out NLL difference',title='Oracle minus A0 by feature frequency',xticks=range(10));right.legend(frameon=False)
for ax in [left,right]:ax.grid(axis='y',alpha=.2)
for ext in ['png','pdf']:fig.savefig(out/('oracle_a0_loss.'+ext),dpi=300)
