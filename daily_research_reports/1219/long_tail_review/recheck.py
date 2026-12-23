# Read the original experiment archive. Output numeric evidence as JSON on stdout.
import json,numpy as np,csv
from pathlib import Path
d=Path('/data/250010109/MoE_Router/experiments/1217_unet_moe')
p=d/'analysis';c=d/'checks'
def rows(f):
 return list(csv.DictReader((c/(f+'.csv')).open()))
out=dict()
for tag in ['e108m','e108r','e108c','e108z']:
 if not (c/(tag+'audit.csv')).exists():continue
 out[tag]={}
 for x in rows(tag+'audit'):
  if x['comparison']=='raw' and x['metric']=='F':
   out[tag].setdefault(x['template'],[]).append([int(x['step']),*[float(x[t]) for t in ['mean','lo','hi']]])
for tag in ['e109h','e109m','e109c','e109r','e109z']:
 if not (c/(tag+'audit.csv')).exists():continue
 out[tag]=[ [int(x['k']),x['group'],x['template'],x['compare'],*[float(x[t]) for t in ('estimate','lo','hi')]] for x in rows(tag+'audit') if x['group'] in ('all','QK','FFN','lm_head','L5.QK','body','tok_emb','VO','Router') and (x['compare']=='recovery' or (x['group']=='all' and x['compare'] in ['original','current','old_on_new','new_on_old','delta_shapley','center_shapley','vs_random','total_change'])) ]
out['a104']=[x for x in rows('e104audit_paired') if x['tag']=='e104a' and x['reference']=='e103n' and x['metric']=='ce']
a=np.load(p/'e109m/facts_2048.npz')
j=json.load(open(p/'e109m/jobs_2048.json'))
m=a['candidate_logits'].astype(float); v=m[...,0]-m[...,1];s=.5*(v[:,0]-v[:,1])
assert np.max(abs(s-a['effect']))<1e-6
b=s[:,0].mean((2,3))
w=np.random.default_rng(10835).multinomial(128,np.full(128,1/128),size=4096).astype(float)/128
out['ratios']={}
for i,r in enumerate(j):
 if r['group'] in ('all','lm_head','QK','L5.QK','body','FFN') and r['mode']=='replace' and r['base']=='late':
  x=b[i]-b[1];y=b[0]-b[1]
  out['ratios'][r['group']]=[x.mean()/y.mean(),*np.quantile((w@x)/(w@y),[.025,.975])]
f=np.load(p/'e102/facts.npz');g=np.load(p/'e108/groups.npy'); y=np.load(p/'e108/rows.npy')[:,1:].reshape(2048,-1)
mask=(g[y]<2);shuffle=np.random.default_rng(10821).permuted(mask,axis=1)
out['exposure']={}
for part in ('entity','answer_x'):
 a=np.isin(y, f[part].ravel());out['exposure'][part]=[int(a.sum()),int((a&mask).sum()),int((a&shuffle).sum())]
out['mixedce']={}
for x in rows('e108mnat'):
 if x['bucket']=='all':out['mixedce'][int(x['step'])]=out['mixedce'].get(int(x['step']),0)+float(x['ce'])/2
out['pulse']={}
for name in ('ml','dl'):
 out['pulse'][name]=[[int(r['step']),*[float(r[k]) for k in ('mean','lo','hi')]] for r in rows('e110'+name+'audit') if r['comparison']=='raw' and r['metric']=='F' and r['template']=='exact']
out['q72']={}
for arm in ('oldknear/live','single20/slow','recent26/slow','ck059/slow'):
 q={}
 for r in csv.DictReader((p/'q72cert/learning.csv').open()):
  if r['arm']==arm and r['panel']=='old_seen' and int(r['e'])>0:
   q.setdefault(int(r['step'])-384,[]).append([float(r['accuracy']),float(r['nll'])])
 assert all(len(z)==3 for z in q.values())
 out['q72'][arm]=[[i,*np.mean(q[i],axis=0).tolist()] for i in sorted(q)]
out['e109mnet']=[r for r in rows('e109mnet') if r['template']=='exact' and r['comparison']=='late']
print(json.dumps(out))
