"""Extra diagnostic. Distribution matching using fixed logits per token frequency bin."""
from panels import *
from summary import join,info,write
@torch.no_grad()
def collect(arm,n,data,b,step):
 target=O/f'{arm}{step}_groups.npz'
 if target.exists():return
 base=np.load(O/f'{arm}{step}_p012.npz')
 N=len(base['native']);pred=[];cross=[];spectral_rows=[];store={}
 ids=[(b==j).nonzero().flatten() for j in range(5)]
 for i in range(0,N,16):
  inp=data[i:i+16]
  obs=Observer(store,True) if i>=256 else None
  x=forward(n,inp,obs=obs)
  if i>=256 and (i+16)%256==0:
   batch=data[i+16-128:i+16]
   lab={'in':b[subset(batch)],'out':b[batch[:,2::4]]}
   # Separate fresh blocks of 256 rows: fit first half, test second half.
   for key,v in store.items():
    vv=torch.cat(v)
    spectral_rows.append(dict(step=step,arm=arm,start=i+16-256,layer=key[1],site=key[0],**geometry(vv[:128],vv[128:],lab)))
   store.clear()
  parts=[]
  for z in x[:,:-1].reshape(-1,384).split(1024):
   logits=n.head(n.nf(z))
   raw=torch.stack([torch.logsumexp(logits.index_select(1,j),dim=1) for j in ids],1)
   p=raw.log_softmax(-1)
   assert (torch.logsumexp(logits,1)-torch.logsumexp(raw,1)).abs().max()<1e-5
   parts.append(p)
  pred.append(torch.cat(parts,0).view(16,1023,5).cpu().numpy())
  if i>=1024:
   y=forward(n,inp,'switch')
   w,s=scores(n,y,inp[:,1:],b,ids,False)
   cross.append(s.cpu().numpy())
  if (i+16)%512==0:print('p0b',arm,step,i+16,mem(),flush=True)
 pp=np.concatenate(pred);sw=np.concatenate(cross)
 y=b[data[:N,1:]].cpu().numpy()
 true=-np.take_along_axis(pp,y[...,None],2)[...,0]
 check=np.stack([((y==j)*true).sum(1)for j in range(5)],axis=1)
 err=np.abs(base['native'][:,:,1]-check).sum()/y.size
 ref=base['switch']
 assert np.max(np.abs(ref-sw[:len(ref)]))<.001 and err<1e-5,err
 print('P0b same group MAE',err,flush=True)
 with open(O/f'{arm}{step}_repeat.csv','w',newline='') as f:
  cw=csv.DictWriter(f,fieldnames=list(spectral_rows[0]));cw.writeheader();cw.writerows(spectral_rows)
 save_arrays(target,dict(logp=pp,switch=sw))
def fit(step,b,data):
 u,v=[np.load(O/f'{a}{step}_groups.npz') for a in ('base','reuse')]
 B,R=[np.load(O/f'{a}{step}_p012.npz') for a in ('base','reuse')]
 x=torch.as_tensor(u['logp'],device='cuda',dtype=torch.float64)
 y=torch.as_tensor(v['logp'],device='cuda',dtype=torch.float64)
 # Newton iterations for four offsets with the fifth held at zero.
 z=x[:1024].flatten(0,1)
 train=y[:1024].exp().mean((0,1));const=z.new_zeros(5)
 for it in range(12):
  p=(z+const).softmax(-1)
  avg=p.mean(0);H=torch.diag(avg)-p.T@p/len(p)
  gap=avg-train
  if gap.abs().max()<1e-11:break
  const[:4]-=torch.linalg.solve(H[:4,:4],gap[:4])
 assert gap.abs().max()<1e-8
 a=x[1024:];r=y[1024:]
 mod=(a+const).log_softmax(-1)
 print('offsets',step,const.tolist(),gap.abs().max().item())
 labs=b[data[1024:len(x),1:]]
 c=join(B['targets'][1024:]);tab=[]
 def sc(pred):
  loss=-pred.gather(2,labs[...,None]).squeeze(2)
  return join(torch.stack([(loss*(labs==j)).sum(1) for j in range(5)],dim=1).cpu().numpy())
 p0,p1,p2=map(sc,[a,mod,r])
 assert abs((p2-p0).sum(0)[-1]/c[:,-1].sum()-(R['native'][1024:,:,1]-B['native'][1024:,:,1]).sum()/c[:,-1].sum())<1e-6
 for group in range(6):
  vals=np.stack([p2[:,group]-p0[:,group],p1[:,group]-p0[:,group],p2[:,group]-p1[:,group]],1)
  for name,(d,lo,hi) in zip(['Reuse-Base','offset-Base','Reuse-offset'],info(vals,c[:,group])):
   meta=dict(step=step,group=group,targets=int(c[:,group].sum()),effect=name,delta=d,lo=lo,hi=hi)
   if group<5:
    meta.update(logit_offset_vs_H=(const[group]-const[0]).item(),base_p=a[...,group].exp().mean().item(),adjusted_p=mod[...,group].exp().mean().item(),reuse_p=r[...,group].exp().mean().item())
   tab.append(meta)
   if group in [0,3,4,5]:print('mass',group,name,round(d,6),round(lo,6),round(hi,6))
 write(f'p0_offsets_{step}.csv',tab)
 bb=B['native'][1024:,:,:3];rr=R['native'][1024:,:,:3]
 br=u['switch'];rb=v['switch']
 contrasts={'R_on-B_off':rr-bb,'B_on-B_off':br-bb,'R_off-R_on':rb-rr,'R_on-R_off':rr-rb,
            'R_off-B_off':rb-bb,'R_on-B_on':rr-br,'train_x_rule':(rr-rb)-(br-bb)}
 four=[]
 for nm,arr in contrasts.items():
  for group,sl in enumerate(join(arr).transpose(1,0,2)):
   for label,(d,lo,hi) in zip(['nll','mass','within'],info(sl,c[:,group])):
    four.append(dict(step=step,group=group,n_rows=len(sl),targets=int(c[:,group].sum()),effect=nm,measure=label,delta=d,lo=lo,hi=hi))
    if label=='nll' and group in [3,5]:print('P2',group,nm,round(d,6),round(lo,6),round(hi,6))
 write(f'p2_cross_{step}.csv',four)
if __name__=='__main__':
 setup();data,b=inputs()
 for step in map(int,sys.argv[1:]):
  for arm in ['base','reuse']:
   if (O/f'{arm}{step}_groups.npz').exists():continue
   n=net_for(arm,step)
   collect(arm,n,data,b,step)
   del n;torch.cuda.empty_cache()
  fit(step,b,data)
