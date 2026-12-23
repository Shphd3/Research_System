"""P0 paired token diagnostics, P1 representation geometry and P2 train-by-read counterfactuals."""
from common import *
import argparse
def spectral(c):
 v,e=torch.linalg.eigh((c+c.T)*.5)
 v=v.flip(0).clamp(min=0);p=v/v.sum()
 return p[:8].sum().item(),(-torch.special.xlogy(p,p).sum()).exp().item(),e[:,-8:]
def geometry(fit,test,labels):
 a=fit.flatten(0,1).double()
 b=test.flatten(0,1).double()
 mu=a.mean(0);cov=a.T@a/len(a)
 r0,e0,_=spectral(cov)
 r,e,v=spectral(cov-mu[:,None]*mu[None,:])
 cr=b-mu
 tot=cr.square().sum(1);top=(cr@v).square().sum(1)
 result=dict(raw_top8=r0,raw_erank=e0,center_top8=r,center_erank=e,held_top8=(top.sum()/tot.sum()).item())
 for key,tag in labels.items():
  idx=tag.flatten()
  for i in range(5):
   m=idx==i
   result[f'{key}_b{i}']=(top[m].sum()/tot[m].sum()).item()
 return result
def spectrum(n,tags,store,lab):
 rows=[]
 for key,d in store.items():
  X=torch.cat(d)
  assert len(X)==256
  rows.append(dict(**tags,layer=key[1],site=key[0],**geometry(X[:128],X[128:],lab)))
 for k,modules in [('Q',n.body_wq),('K',n.body_wk),('V',n.body_wv),('O',n.body_wo),('shared_W2',n.ffn.sh_w2_list)]:
  for j,p in enumerate(modules):
   u=p.weight.double()
   r,e,_=spectral(u.T@u if u.size(0)>u.size(1) else u@u.T)
   rows.append(dict(**tags,layer='ABC'[j],site=k,raw_top8=r,raw_erank=e))
 return rows
def vnorm(x):return x.norm(dim=-1)
class Observer:
 def __init__(self,store,collect):self.st=store;self.r={};self.collect=collect
 def layer(self,t,x,dx):
  if self.collect:
   for name,v in [('residual',x),('attention',dx)]:
    self.st.setdefault((name,t),[]).append(subset(v).contiguous())
 def read(self,t,gate,raw,final,d0,d1,dx,pair):
  if pair is None:return
  r0,o0,r1,o1=pair
  self.r[t]=torch.stack([gate.squeeze(-1).mean(1),vnorm(flat(raw)),vnorm(flat(final)),vnorm(d0),vnorm(d1),vnorm(dx),
       F.cosine_similarity(flat(r0),flat(o0),dim=-1),F.cosine_similarity(flat(r1),flat(o1),dim=-1),
       vnorm(flat(r0-o0)),vnorm(flat(r1-o1))],-1)[:,:-1]
def counts(b,g):
 # shape N,5,time. Group membership is for scoring only.
 return (b[:,None,:]==torch.arange(5,device='cuda')[None,:,None]).double()
def scores(n,h,y,b,indices,rank):
 lab=b[y];w=counts(lab,None)
 output=[]
 for x,t,u in zip(h[:,:-1].reshape(-1,384).split(1024),y.flatten().split(1024),lab.flatten().split(1024)):
  s=n.head(n.nf(x));z=s.gather(1,t[:,None])
  ce=torch.logsumexp(s,1)-z.squeeze(1)
  gs=torch.zeros_like(ce);rr=torch.zeros_like(ce)
  for j,ids in enumerate(indices):
   # Use all targets for their own sub-vocabulary, no label leakage into forward.
   it=(u==j).nonzero().flatten()
   # Restrict the group calculation to rows with that observed target.
   ss=s[it[:,None],ids[None,:]]
   gs[it]=torch.logsumexp(ss,1)-z[it,0]
   if rank:rr[it]=(ss>z[it]).sum(1).float()+1
  cols=[ce,ce-gs,gs]
  if rank:
   r=(s>z).sum(1).float()+1
   for ranks in (r,rr):cols.extend([ranks,(ranks==1).float(),(ranks<=5).float()])
  output.append(torch.stack(cols,1))
 values=torch.cat(output).reshape(*y.shape,-1)
 stats=w@values.double()
 assert (stats[:,:,0]-stats[:,:,1]-stats[:,:,2]).abs().max().item()<.001
 return w,stats
def save_arrays(p,stats):
 assert not p.exists(),p
 assert all(np.isfinite(v).all() for v in stats.values())
 with open(p.with_suffix('.part'),'wb')as f:np.savez_compressed(f,**stats)
 os.replace(p.with_suffix('.part'),p)
def logeval(arm,step):
 for f in (src[arm]/('run_'+arm)/arm).glob('*.jsonl'):
  for line in open(f,'rb'):
   if b'"eval"' in line:
    u=json.loads(line.strip(b'\0'))
    if u['step']==step:return u
@torch.no_grad()
def run(n,arm,step,data,b,bs):
 path=O/f'{arm}{step}_p012.npz'
 if path.exists():print('retained',path);return
 ids=[(b==j).nonzero().flatten()for j in range(5)]
 stamp=time.time()
 primary=step==15259
 N=2048 if primary else 1536
 S=256 if primary else 128
 store={};pending={};results={}
 def enter(k,x):pending.setdefault(k,[]).append(x.cpu().numpy())
 for mode in ['native','switch','oldF','at3','at6','at9']:
  end=N if mode=='native' else 1024+S
  for i in range(0 if mode=='native' else 1024,end,bs):
   inp=data[i:i+bs]
   obs=Observer(store,i<256) if mode=='native' and (i<256 or 1024<=i<1024+S) else None
   h=forward(n,inp,mode,obs)
   w,a=scores(n,h,inp[:,1:],b,ids,mode=='native')
   enter(mode,a)
   if mode=='native':
    enter('targets',w.sum(-1))
    if 1024<=i<1024+S:
     for t in pairs:enter(f'read{t}',w@obs.r[t].double())
    if i+bs==256:
     ys=data[128:256]
     lab={'in':b[subset(ys)],'out':b[ys[:,2::4]]}
     rows=spectrum(n,dict(arm=arm,step=step),store,lab)
     store.clear()
     name=f'spectrum_{arm}{step}.csv'
     with open(O/name,'w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if (i+bs)%256==0:print('progress',arm,step,i+bs,round(time.time()-stamp,2),'peak GiB',mem(),flush=True)
  results[mode]=np.concatenate(pending.pop(mode))
  if mode=='native':
   results.update({k:np.concatenate(v) for k,v in pending.items()});pending.clear()
   sizes=results['targets'][:1024].sum(0)
   tot=results[mode][:1024,:,0].sum()/sizes.sum()
   ev=logeval(arm,step)
   if ev is not None:
    print('BF16 check',arm,step,'local FP32 minus online BF16',tot-ev['loss'],flush=True)
    assert sizes.tolist()==ev['bucket_targets'] and abs(tot-ev['loss'])<.003
   print('native total',arm,step,tot,sizes.tolist(),flush=True)
  print('completed',arm,step,mode,round(time.time()-stamp,2),flush=True)
 assert results['native'].shape==(N,5,9) and results['switch'].shape==(S,5,3)
 save_arrays(path,results)
if __name__=='__main__':
 setup();data,b=inputs()
 for step in map(int,sys.argv[1:]):
  for arm in ['base','reuse']:
   if (O/f'{arm}{step}_p012.npz').exists():continue
   n=net_for(arm,step)
   n.requires_grad_(False);check(n,data[:2,:384]);run(n,arm,step,data,b,16)
   del n;torch.cuda.empty_cache()
