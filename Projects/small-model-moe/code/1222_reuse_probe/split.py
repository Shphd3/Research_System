"""Post hoc P3b. Split the donor's gradient as well as the receiver's loss."""
from gradients import *
from gradstats import extract,write

def decompose(n,data,b,step,arm,panels):
 dst=O/f'{arm}{step}_split.csv'
 if dst.exists():return
 orig=[r for r in csv.DictReader((O/f'{arm}{step}_direction.csv').open()) if r['high']=='H' and r['module']=='all']
 ids=[(b==j).nonzero().flatten() for j in range(5)]
 params=list(n.parameters());base=[p.detach().clone() for p in params]
 rows=[]
 def norm(g):return math.sqrt(inner(g,g).sum())
 for i,entry in enumerate(orig):
  A,B=panels[i]
  assert entry['source_rows']==' '.join(map(str,A)) and entry['receiver_rows']==' '.join(map(str,B))
  a=data[A,:512].contiguous();r=data[B,:512].contiguous()
  y=a[:,1:].flatten();lab=b[y];ref=recv(n,r,b,ids)
  row=dict(step=step,arm=arm,pair=i,source_rows=entry['source_rows'],receiver_rows=entry['receiver_rows'])
  with torch.enable_grad():
   raw=score(n,a);ce=F.cross_entropy(raw,y,reduction='none')
   G={}
   for k,j in [('H',0),('T',3)]:
    ix=(lab==j).nonzero().flatten()
    within=(torch.logsumexp(raw[ix[:,None],ids[j][None,:]],1)-raw[ix,y[ix]]).mean()
    G[k]=torch.autograd.grad(ce[ix].mean(),params,retain_graph=True)
    G[k+'i']=torch.autograd.grad(within,params,retain_graph=k=='H')
    G[k+'m']=torch._foreach_sub(G[k],G[k+'i'])
   del raw,ce,within
  sizes={k:norm(v) for k,v in G.items()}
  assert min(sizes.values())>0
  row.update({'norm_'+k:u for k,u in sizes.items()})
  scale=sizes['H']*sizes['T'];costotal=0.
  for h in ('Hm','Hi'):
   for t in ('Tm','Ti'):
    w=inner(G[h],G[t]).sum()
    row[h+'_'+t]=w/scale
    row[h+'_'+t+'_cos']=w/(sizes[h]*sizes[t])
    costotal+=w/scale
  row['cos']=costotal
  assert abs(costotal-float(entry['cos']))<1e-5
  with torch.no_grad():
   for k in ['Hm','Hi']:
    try:
     torch._foreach_add_(params,list(G[k]),alpha=-.01/sizes[k])
     new=recv(n,r,b,ids)
     assert all(math.isfinite(v) for v in new.values())
     for name,v in new.items():row[k+'_to_'+name]=v-ref[name]
    finally:torch._foreach_copy_(params,base)
   for name in new:row['Hm_minus_Hi_to_'+name]=row['Hm_to_'+name]-row['Hi_to_'+name]
   if i==0 or i==len(orig)-1:
    err=max(abs(v-ref[k]) for k,v in recv(n,r,b,ids).items())
    assert err<1e-6
    print('restore',step,arm,i,err,mem(),flush=True)
  del G
  rows.append(row)
 assert len(rows)==(24 if step==15259 else 12)
 with dst.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(step):
 x,y=[list(csv.DictReader((O/f'{a}{step}_split.csv').open())) for a in ('base','reuse')]
 assert [list(i.values())[2:5] for i in x]==[list(i.values())[2:5] for i in y]
 tab=extract(x,y,dict(step=step),list(x[0])[5:])
 write(f'p3_split_{step}.csv',tab)
 for row in tab:
  if row['metric'] in ['Hm_Tm','Hi_Ti','Hi_Tm','Hm_Ti','Hm_to_T','Hi_to_T','Hi_to_Tin','Hm_minus_Hi_to_T']:
   print(step,row['metric'],*(round(row[k],6) for k in ['base','base_lo','base_hi','reuse','reuse_lo','reuse_hi','delta','lo','hi']))
if __name__=='__main__':
 setup();data,b=inputs()
 panels=np.random.default_rng(122223).choice(np.arange(2048,4096),24*8,False).reshape(24,2,4)
 for step in map(int,sys.argv[1:]):
  for arm in ('base','reuse'):
   if (O/f'{arm}{step}_split.csv').exists():continue
   n=net_for(arm,step)
   decompose(n,data,b,step,arm,panels)
   del n;torch.cuda.empty_cache()
  stats(step)
