"""CPU verification from original ids, moment arrays and perturbations with no new model calls."""
from summary import *
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def find(rows,**keys):
 x,=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
 return x
def close(a,b,tol=1.e-7):
 assert np.all(np.isfinite(np.asarray(a,float)))
 assert np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))<tol,(a,b)
def save(n,rs):
 if (L/n).exists():
  old=read(L/n);assert len(old)==len(rs)
  for a,b in zip(old,rs):
   for k in b:assert a[k]==str(b[k])
 else:write(n,rs)
def spectra(step):
 spec=read(L/f'p1_{step}.csv')
 rows=[];metrics=['raw_top8','raw_erank','center_top8','center_erank','held_top8','in_b0','in_b3','out_b0','out_b3']
 for arm in ['base','reuse']:
  tmp=[dict(**i,start='0') for i in spec if i['arm']==arm]+read(O/f'{arm}{step}_repeat.csv')
  for site in ['attention','residual']:
   for start in range(0,2048 if step==15259 else 1536,256):
    items=[find(tmp,site=site,start=start,layer=j) for j in [7,8,9]]
    z={k:np.mean([float(i[k]) for i in items]) for k in metrics}
    assert 0<z['center_top8']<1 and 1<=z['center_erank']<=384
    rows.append(dict(step=step,arm=arm,site=site,start=start,**z))
 save(f'p1_blocks_{step}.csv',rows)
 for site in ['attention','residual']:
  for arm in ['base','reuse']:
   vals=[r for r in rows if r['arm']==arm and r['site']==site]
   print('P1',step,site,arm,*(f'{k}={np.mean([r[k] for r in vals]):.5f}' for k in metrics[2:]))
def verify(step):
 print('verifying',step)
 A,B=[np.load(O/f'{arm}{step}_p012.npz') for arm in ['base','reuse']]
 U,V=[np.load(O/f'{arm}{step}_groups.npz') for arm in ['base','reuse']]
 N=len(A['targets']);S=len(A['switch'])
 root=O.parent/'1220_pair'/'d384'/'input'
 y=np.load(root/'tok_bucket.npy')[np.load(root/'val.npy')[:N,1:]].astype(int)
 n=np.stack([(y==g).sum(1)for g in range(5)],1)
 assert np.array_equal(A['targets'],n) and np.array_equal(B['targets'],n)
 c=n[1024:].sum(0)
 p0=read(L/f'p0_{step}.csv')
 offsets=read(L/f'p0_offsets_{step}.csv')
 p2=read(L/f'p2_cross_{step}.csv')
 scales=np.array([float(find(offsets,effect='offset-Base',group=j)['logit_offset_vs_H']) for j in range(5)])
 base=U['logp'].astype(float);reuse=V['logp'].astype(float)
 adjusted=base+scales
 adjusted-=np.log(np.exp(adjusted).sum(2,keepdims=True))
 close(np.exp(adjusted[:1024]).mean((0,1)),np.exp(reuse[:1024]).mean((0,1)))
 group=np.take_along_axis(adjusted-base,y[...,None],2).squeeze(-1)
 for T,Q in [(A,U),(B,V)]:
  z=T['native']
  close((z[:,:,0]-z[:,:,1]-z[:,:,2])/np.maximum(n,1),0,1e-5)
  close(np.exp(Q['logp'].astype(float)).sum(2),1,1e-5)
  close(T['switch'],Q['switch'][:S],.001)
  assert (z[:,:,3]>=z[:,:,6]).all()
  for j in [4,7]:assert (z[:,:,j]<=z[:,:,j+1]).all() and (z[:,:,j+1]<=n).all()
 for g in range(6):
  mask=(y[1024:]==g) if g<5 else np.ones_like(y[1024:],bool)
  cnt=mask.sum()
  assert cnt==(c[g] if g<5 else c.sum())
  off=find(offsets,effect='offset-Base',group=g)
  close(-group[1024:][mask].mean(),off['delta'])
  def val(T):return T[:,g] if g<5 else T.sum(1)
  for m,k in enumerate(['nll','mass','within','rank','top1','top5','within_rank','within_top1','within_top5']):
   r=find(p0,panel='hold',group=g,measure=k,block=1)
   close(val(B['native'][1024:,:,m]-A['native'][1024:,:,m]).sum()/cnt,r['delta'])
   assert cnt==int(r['targets'])
   if m<3:
    def effect(name):return float(find(p2,group=g,measure=k,effect=name)['delta'])
    close(effect('B_on-B_off')+effect('R_on-B_on'),r['delta'])
    close(effect('R_off-B_off')-effect('R_off-R_on'),r['delta'])
    close(effect('R_on-R_off')-effect('B_on-B_off'),effect('train_x_rule'))
    close(val(U['switch'][:,:,m]-A['native'][1024:,:,m]).sum()/cnt,effect('B_on-B_off'))
    close(val(V['switch'][:,:,m]-B['native'][1024:,:,m]).sum()/cnt,effect('R_off-R_on'))
 print('group, counts and readout identities pass',c.tolist())
 spectra(step)
 sub=[]
 for g in range(6):
  s=slice(1024,1536)
  nt=join(n[s])[:,g]
  stats=info(join(B['native'][s]-A['native'][s])[:,g,:3],nt)
  for k,(d,lo,hi) in zip(['nll','mass','within'],stats):
   sub.append(dict(step=step,group=g,measure=k,n_rows=512,n=int(nt.sum()),delta=d,lo=lo,hi=hi))
 save(f'p0_common512_{step}.csv',sub)
def finite(step):
 for arm in ['base','reuse']:
  def raw(k):return read(O/f'{arm}{step}_{k}.csv')
  fs=raw('finite');ds=raw('direction');sp=raw('split')
  assert len(sp)==(24 if step==15259 else 12)
  seen=[]
  for i,s in enumerate(sp):
   seen.extend(int(k)for k in (s['source_rows']+' '+s['receiver_rows']).split())
   match=find(ds,high='H',module='all',pair=i)
   close(match['cos'],sum(float(s[k]) for k in ['Hm_Tm','Hi_Ti','Hi_Tm','Hm_Ti']),1e-5)
   close(match['cos'],sum(float(r['contribution']) for r in ds if r['pair']==str(i) and r['high']=='H' and r['module']!='all'))
   for k in ['Hm','Hi','Hm_minus_Hi']:
    close(s[k+'_to_T'],float(s[k+'_to_Tmass'])+float(s[k+'_to_Tin']))
   for k in ['H','T','equalH']:
    r=find(fs,pair=i,source=k,eta=.01)
    assert s['source_rows']==r['source_rows'] and s['receiver_rows']==r['receiver_rows']
    close(r['delta_T'],float(r['delta_Tmass'])+float(r['delta_Tin']))
    if k=='equalH':assert r['source_n']==find(fs,pair=i,source='T',eta=.01)['source_n']
  assert len(set(seen))==len(seen) and min(seen)>=2048
  print('P3 identities pass',step,arm,'pairs',len(sp),'H/T receiver targets',*[sum(int(r['eval_'+k]) for r in fs if r['source']=='H' and r['eta']=='0.01') for k in ['H','T']])
if __name__=='__main__':
 for arg in sys.argv[1:]:
  step=int(arg);verify(step);finite(step)
