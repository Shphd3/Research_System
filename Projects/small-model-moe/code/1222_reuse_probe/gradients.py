"""P3 source directions, actual finite SGD perturbation and disjoint receiver losses."""
from common import *
def module(k):
 if k.startswith('emb.'):return 'tied_embedding'
 if k in ('ffn.w1','ffn.w2','ffn.w3'):return 'routed_experts'
 if k.startswith('ffn.gates'):return 'router'
 if k.startswith('ffn.'):return 'shared_expert'
 if 'wq.' in k or 'wk.' in k or 'qk_log' in k or k.startswith(('qn','kn')):return 'QK'
 if 'wv.' in k or 'wo.' in k:return 'VO'
 if 'tokmix' in k or 'tok_mix' in k:return 'tokmix'
 return 'gates_norm'
@torch.no_grad()
def inner(ga,gb):return torch.stack([torch.dot(a.flatten(),b.flatten()) for a,b in zip(ga,gb)]).double().cpu().numpy()
def score(n,x):return n.head(n.nf(forward(n,x)[:,:-1])).flatten(0,1)
@torch.no_grad()
def recv(n,x,b,ids):
 y=x[:,1:].flatten();lab=b[y]
 s=score(n,x)
 ce=torch.logsumexp(s,1)-s.gather(1,y[:,None]).squeeze(1)
 result={'total':ce.double().mean()}
 for j,k in [(0,'H'),(3,'T')]:
  ix=(lab==j).nonzero().flatten()
  z=s[ix[:,None],ids[j][None,:]]
  within=torch.logsumexp(z,1)-s[ix,y[ix]]
  result[k]=ce[ix].double().mean()
  result[k+'in']=within.double().mean()
  result[k+'mass']=result[k]-result[k+'in']
 return {k:v.item() for k,v in result.items()}
def analyze(n,data,b,step,arm,panels,block,dest):
 stamp=time.time()
 ids=[(b==j).nonzero().flatten() for j in range(5)]
 tags=[module(k) for k,_ in n.named_parameters()];params=list(n.parameters())
 base=[p.detach().clone() for p in params]
 assert len(tags)==len(params)
 assert not n.training
 contexts=[];directions=[]
 for i in range(block):
  A,B=panels[i]
  a=data[A,:512].contiguous();r=data[B,:512].contiguous()
  meta=dict(step=step,arm=arm,pair=i,source_rows=' '.join(map(str,A)),receiver_rows=' '.join(map(str,B)))
  y=a[:,1:].flatten(); lab=b[y]; receiver=b[r[:,1:]]
  loc=[(lab==j).nonzero().flatten() for j in (0,3)]
  keep=np.random.default_rng(122231+i).choice(len(loc[0]),len(loc[1]),False)
  loc.append(loc[0][torch.as_tensor(keep,device='cuda')])
  assert len(loc[1])>0 and (receiver==3).any()
  ref=recv(n,r,b,ids)
  with torch.enable_grad():
   raw=score(n,a);ce=F.cross_entropy(raw,y,reduction='none')
   grads={}
   for k,ix in zip(('H','T','equalH'),loc):
    loss=ce[ix].mean()
    grads[k]=torch.autograd.grad(loss,params,retain_graph=k!='equalH')
   del ce,raw,loss
  mods=np.array(tags);norms={};sqm={}
  for key,gr in grads.items():
   sqm[key]=inner(gr,gr)
   norms[key]=math.sqrt(sqm[key].sum())
   assert norms[key]>0 and np.isfinite(norms[key])
  for k in ['H','equalH']:
   dots=inner(grads[k],grads['T'])
   for m in ['all']+sorted(set(tags)):
    sel=mods==m if m!='all' else np.ones(len(tags),dtype=bool)
    u=math.sqrt(sqm[k][sel].sum());v=math.sqrt(sqm['T'][sel].sum());w=dots[sel].sum()
    directions.append(dict(**meta,high=k,module=m,high_norm=u,tail_norm=v,dot=w,cos=w/max(u*v,1e-30),contribution=w/(norms[k]*norms['T'])))
  with torch.no_grad():
   for key,gr in grads.items():
    for eta in ([.01,.005] if i<2 else [.01]):
     try:
      torch._foreach_add_(params,list(gr),alpha=-eta/norms[key])
      score_after=recv(n,r,b,ids)
      assert all(math.isfinite(v) for v in score_after.values())
      if i==0:
       real=math.sqrt(sum(float((p-p0).square().sum()) for p,p0 in zip(params,base)))
       assert abs(real-eta)<eta*.004,(real,eta)
     finally:torch._foreach_copy_(params,base)
     contexts.append(dict(**meta,source=key,eta=eta,source_n=len(loc[0] if key=='H' else loc[1]),
          eval_H=int((receiver==0).sum()),eval_T=int((receiver==3).sum()),grad_norm=norms[key],
          **{'base_'+k:v for k,v in ref.items()}, **{'delta_'+k:score_after[k]-v for k,v in ref.items()}))
   if i==0 or i==block-1:
    err=max(abs(v-ref[k]) for k,v in recv(n,r,b,ids).items())
    assert err<1e-6,err
    print('restored',step,arm,i,err,'peak GiB',mem(),flush=True)
  del grads,gr
  if i%3==0:print('gradient pair',arm,step,i+1,'elapsed',round(time.time()-stamp,1),'peak',mem(),flush=True)
 for name,rows in [('finite',contexts),('direction',directions)]:
  dst=dest/f'{arm}{step}_{name}.csv'
  with dst.open('x',newline='') as fd:
   w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('grad complete',arm,step,block,'elapsed',round(time.time()-stamp,1),flush=True)
if __name__=='__main__':
 setup();data,b=inputs()
 panels=np.random.default_rng(122223).choice(np.arange(2048,4096),24*8,False).reshape(24,2,4)
 assert len(np.unique(data[panels.flatten(),:512].cpu().numpy(),axis=0))==192
 for step in map(int,sys.argv[1:]):
  for arm in ['base','reuse']:
   if (O/f'{arm}{step}_direction.csv').exists():continue
   n=net_for(arm,step)
   analyze(n,data,b,step,arm,panels,24 if step==15259 else 12,O)
   del n;torch.cuda.empty_cache()
