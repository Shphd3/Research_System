"""Check T-group rankings in the two counterfactual cells of P2."""
from panels import *
from summary import info,write
def raw(arm):
 return np.load(O/f'{arm}15259_p012.npz')
@torch.no_grad()
def evaluate(arm,x,b):
 path=O/f'{arm}15259_ranks.npz'
 if path.exists():return
 n=net_for(arm,15259)
 ids=(b==3).nonzero().flatten()
 records=[];sums=[]
 for u in x.split(16):
  h=forward(n,u,mode='switch')
  y=u[:,1:];r,j=(b[y]==3).nonzero(as_tuple=True)
  z=h[r,j];t=y[r,j]
  out=[]
  for chunk,target in zip(z.split(1024),t.split(1024)):
   s=n.head(n.nf(chunk));score=s.gather(1,target[:,None])
   p=s.index_select(1,ids)
   loss=torch.logsumexp(s,1)-score[:,0]
   w=torch.logsumexp(p,1)-score[:,0]
   ca=(s>score).sum(1);cb=(p>score).sum(1)
   out.append(torch.stack([loss,loss-w,w,ca==0,ca<5,cb==0,cb<5],1))
  mask=(torch.arange(len(u),device='cuda')[:,None]==r[None,:]).double()
  rows=(mask@torch.cat(out).double()).cpu().numpy()
  records.append(rows);sums.append(mask.sum(1).cpu().numpy())
 a=np.concatenate(records);cnt=np.concatenate(sums)
 q=np.load(O/f'{arm}15259_groups.npz')['switch'][:,3,:]
 assert np.array_equal(cnt,raw(arm)['targets'][1024:,3])
 err=(np.abs(a[:,:3]-q)/np.maximum(1.,cnt[:,None])).max()
 print(arm,'max mean nll discrepancy',err,'targets',cnt.sum(),'hits',a[:,3:].sum(0))
 assert err<1e-5
 save_arrays(path,dict(scores=a,counts=cnt))
def compare():
 native=lambda arm:raw(arm)['native'][1024:,3,:][:,[4,5,7,8]]
 sw=lambda arm:np.load(O/f'{arm}15259_ranks.npz')['scores'][:,3:]
 u,v=native('base'),native('reuse')
 p,q=sw('base'),sw('reuse')
 count=raw('base')['targets'][1024:,3]
 assert np.array_equal(count,raw('reuse')['targets'][1024:,3])
 rows=[]
 for label,values in [('B_off',u),('B_on',p),('R_off',q),('R_on',v),('R_on-B_off',v-u),('B_on-B_off',p-u),('R_on-R_off',v-q),('R_off-B_off',q-u),('R_on-B_on',v-p),('train_x_rule',(v-q)-(p-u))]:
  for i,(metric,(d,lo,hi)) in enumerate(zip(['top1','top5','within_top1','within_top5'],info(values,count))):
   r=dict(step=15259,n_rows=len(count),group=3,measure=metric,condition=label,n=int(count.sum()),hits=int(values[:,i].sum()),estimate=d,lo=lo,hi=hi)
   rows.append(r)
   if metric=='within_top1':print(label,r['hits'],d,lo,hi)
 write('p2_ranks_15259.csv',rows)
if __name__=='__main__':
 setup();x,b=inputs()
 for arm in ['base','reuse']:
  evaluate(arm,x[1024:2048],b);torch.cuda.empty_cache()
 compare()
