"""P3c replay the same H step, restricting updates to shared experts or their complement."""
from gradients import *
from gradstats import extract,write
def compare(n,b,data,arm,step):
 f=O/f'{arm}{step}_by_module.csv'
 if f.exists():return
 panel=[r for r in csv.DictReader((O/f'{arm}{step}_finite.csv').open()) if r['source']=='H' and r['eta']=='0.01']
 ids=[(b==j).nonzero().flatten() for j in range(5)]
 tags=[module(k)=='shared_expert' for k,_ in n.named_parameters()]
 assert all(k.startswith('ffn.sh_')==s for (k,_),s in zip(n.named_parameters(),tags)) and any(tags)
 params=list(n.parameters());base=[p.detach().clone()for p in params]
 rows=[]
 for i,p in enumerate(panel):
  a,r=[data[list(map(int,p[k].split())),:512].contiguous() for k in ['source_rows','receiver_rows']]
  y=a[:,1:].flatten();ix=b[y]==0
  ref=recv(n,r,b,ids)
  raw=score(n,a);ce=F.cross_entropy(raw,y,reduction='none')
  gr=torch.autograd.grad(ce[ix].mean(),params)
  del raw,ce
  ss=inner(gr,gr);total=math.sqrt(ss.sum())
  assert abs(total-float(p['grad_norm']))<1e-5
  row={k:p[k]for k in ['step','arm','pair','source_rows','receiver_rows']}
  with torch.no_grad():
   for k,mask in [('shared',np.array(tags)),('other',~np.array(tags)),('all',np.ones(len(tags),dtype=bool))]:
    positions=list(np.flatnonzero(mask))
    row[k+'_size']=.01*math.sqrt(ss[mask].sum())/total
    try:
     torch._foreach_add_([params[ix]for ix in positions],[gr[ix]for ix in positions],alpha=-.01/total)
     after=recv(n,r,b,ids)
     for var,v in after.items():
      row[k+'_'+var]=v-ref[var]
      if k=='all':assert abs(v-ref[var]-float(p['delta_'+var]))<1e-6
    finally:torch._foreach_copy_(params,base)
   for var in after:
    row['diff_'+var]=row['shared_'+var]-row['other_'+var]
    row['interaction_'+var]=row['all_'+var]-row['shared_'+var]-row['other_'+var]
   if i==0 or i==len(panel)-1:
    err=max(abs(v-ref[key])for key,v in recv(n,r,b,ids).items())
    assert err<1e-6
    print('restore',arm,step,i,err,mem(),flush=True)
  del gr;rows.append(row)
 assert len(rows)==(12 if step!=15259 else 24)
 with f.open('x',newline='') as fd:
  w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(step):
 x,y=[list(csv.DictReader((O/f'{a}{step}_by_module.csv').open())) for a in ('base','reuse')]
 assert [list(i.values())[2:5] for i in x]==[list(i.values())[2:5] for i in y]
 rs=extract(x,y,dict(step=step),list(x[0])[5:])
 write(f'p3_module_{step}.csv',rs)
 for r in rs:
  if r['metric'] in ('shared_T','other_T','diff_T','interaction_T','shared_H','other_H','shared_size'):
   print(step,r['metric'],*(round(r[k],6)for k in ['base','base_lo','base_hi','reuse','reuse_lo','reuse_hi','delta','lo','hi']))
if __name__=='__main__':
 setup();data,b=inputs()
 for s in sys.argv[1:]:
  step=int(s.split('-')[0])
  arms=['base'] if s.endswith('-base')else ['base','reuse']
  for arm in arms:
   if (O/f'{arm}{step}_by_module.csv').exists():continue
   n=net_for(arm,step)
   compare(n,b,data,arm,step);del n;torch.cuda.empty_cache()
  if len(arms)==2:summarize(step)
