from summary import *
def load(step,key):
 rr=[list(csv.DictReader((O/f'{a}{step}_{key}.csv').open()))for a in ['base','reuse']]
 assert len(rr[0])==len(rr[1])
 for u,v in zip(*rr):
  for k in (['pair','source_rows','receiver_rows']+(['source','eta','source_n','eval_H','eval_T'] if key=='finite' else ['module','high'])):assert u[k]==v[k],k
 return rr
def extract(aa,bb,lookup,metrics):
 ret=[]
 for metric in metrics:
  x=np.array([float(q[metric]) for q in aa]);y=np.array([float(q[metric]) for q in bb])
  z=np.column_stack([x,y,y-x])
  ranges=info(z,np.ones(len(x)))
  record=dict(**lookup,n_pairs=len(x),metric=metric,base=x.mean(),base_lo=ranges[0,1],base_hi=ranges[0,2],reuse=y.mean(),reuse_lo=ranges[1,1],reuse_hi=ranges[1,2],delta=(y-x).mean(),lo=ranges[2,1],hi=ranges[2,2],base_positive=(x>0).sum(),reuse_positive=(y>0).sum(),delta_positive=(y>x).sum())
  ret.append(record)
 return ret
def run(step):
 dirs=load(step,'direction');finite=load(step,'finite')
 ret=[];out=[]
 for high in ['H','equalH']:
  for mod in sorted(set(i['module'] for i in dirs[0])):
   x,y=[[r for r in side if r['module']==mod and r['high']==high] for side in dirs]
   ret.extend(extract(x,y,dict(step=step,high=high,module=mod),['high_norm','tail_norm','dot','cos','contribution']))
 for h in ['H','equalH','T']:
  for eta in (0.01,0.005):
   x,y=[[r for r in side if r['source']==h and float(r['eta'])==eta]for side in finite]
   out.extend(extract(x,y,dict(step=step,source=h,eta=eta),['delta_total','delta_H','delta_Hin','delta_Hmass','delta_T','delta_Tin','delta_Tmass','grad_norm']))
 write(f'p3_step_{step}.csv',out);write(f'p3_grad_{step}.csv',ret)
 for line in ret+out:
  if line.get('module')=='all' and line['metric']=='cos' or line.get('eta')==.01 and line['metric'] in ['delta_H','delta_T','delta_Tin','delta_Tmass']:
   print(line.get('source',line.get('high')),line['metric'],*(round(line[k],7) for k in ['base','reuse','delta','lo','hi']))
if __name__=='__main__':
 for step in sys.argv[1:]:run(int(step))
