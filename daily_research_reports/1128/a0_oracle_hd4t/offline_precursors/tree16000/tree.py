from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy import sparse as sp
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R));sys.path.insert(1,str(R/'night_overlap'))
from cluster_graph import matrix,graph,diagmap,solve,label,F
from structures import extend,clean
from evaluate import info
j=np.load(P/'top50.npy',mmap_mode='r');n=len(j)
assert (P/'extract.done').is_file() and n==16000
z=matrix(j);hits=np.asarray(z.sum(0)).ravel()
ids=np.flatnonzero((info.p_doc.to_numpy()<=.2)&(info.events.to_numpy()>=50)&(hits>=20))
print('eligible',len(ids),flush=True)
x=z[:,ids];g,_=graph(x,'token',n);ix,_=diagmap(g);sub=g[ix][:,ix];features=ids[ix]
_,vec=solve(sub,32);raw=label(vec,4);old=np.load(R/'qwen_labels.npz')['parent_4'];overlap=np.array([[(old[features[raw==i]]==k).sum() for k in range(4)] for i in range(4)])
i,k=linear_sum_assignment(-overlap);mapping=dict(zip(i,k));pg=np.array([mapping[v] for v in raw])
parent=np.full(F,-1,'int16');parent[features]=pg
docmat=sp.csr_matrix((np.ones(z.shape[0]),np.arange(z.shape[0]),np.arange(0,z.shape[0]+1,64)),shape=(n,z.shape[0]))@z
scores=np.stack([np.asarray(docmat[:,features[pg==p]].sum(1)).ravel() for p in range(4)],1)
# Preserve original numeric labels for tie-breaking, relabel only for presentation.
winner=np.array([mapping[b] for b in scores[:,[mapping[i] for i in range(4)]].argmax(1)])
leaf=np.full(F,-1,'int16'); records=[]
for p in range(4):
 sel=np.flatnonzero(pg==p);fi=features[sel];own=winner==p;nr=ccn=0
 if own.any() and not own.all():
  pc=np.asarray((docmat[own][:,fi]>0).mean(0)).ravel();other=np.asarray((docmat[~own][:,fi]>0).mean(0)).ravel();roots=(pc>.2)&(pc>=2*other);nr=roots.sum();sel=sel[~roots];h=sub[sel][:,sel]
  if len(sel):
   cc,_=diagmap(h);ccn=len(cc)
   if ccn>2:
    _,emb=solve(h[cc][:,cc],2);leaf[features[sel[cc]]]=p*2+label(emb,2)
 records.append(dict(parent=p,native=len(fi),doc_wins=int(own.sum()),local_roots=int(nr),local_component=ccn))
print('core',records,flush=True)
# Extend in the solver's original label order to retain deterministic argmax ties.
native_leaf=leaf.copy()
for raw_id,display_id in mapping.items():
 for b in (0,1):native_leaf[leaf==2*display_id+b]=2*raw_id+b
raw_ext=extend(native_leaf);ext=raw_ext.copy()
for raw_id,display_id in mapping.items():
 for b in (0,1):ext[raw_ext==2*raw_id+b]=2*display_id+b
eff=parent.copy();fill=(eff<0)&(ext>=0);eff[fill]=ext[fill]//2
root=np.zeros(F,bool);root[json.load(open(R/'root_features.json'))['feature_ids']]=True
np.savez_compressed(P/'teacher_map.npz',root=root,parent_native=parent,parent_effective=eff,leaf_core=leaf,leaf_extended=ext,raw_to_display=[mapping[i] for i in range(4)])
j,v,docs=clean();assert not set(docs)&set(np.load(P/'build_doc.npy'));j=j.reshape(-1,50);e=v.reshape(-1,50).astype('float64')**2
mass=lambda lab,k:np.stack([(e*(lab[j]==i)).sum(1) for i in range(k)],1)
pm=mass(eff,4);lm=mass(ext,8);re=(e*root[j]).sum(1);valid=pm.sum(1)/(pm.sum(1)+re).clip(1e-20)>.1
wp=np.array([mapping[i] for i in pm[:,[mapping[i] for i in range(4)]].argmax(1)])
for r in records:
 p=r['parent'];use=valid&(wp==p);l=lm[:,2*p:2*p+2];has=l.sum(1)>0
 r.update(effective=int((eff==p).sum()),parent_only=int(((eff==p)&(ext<0)).sum()),heldout_wins=int(use.sum()),heldout_no_leaf=int((use&~has).sum()),cross_parent_ids=int(((eff==p)&(ext>=0)&(ext//2!=p)).sum()))
 for b in (0,1):r.update({f'core_{b}':int((leaf==2*p+b).sum()),f'extended_{b}':int((ext==2*p+b).sum()),f'heldout_leaf_{b}':int((use&has&(l.argmax(1)==b)).sum())})
pd.DataFrame(records).to_csv(P/'branches.csv',index=False)
pd.DataFrame(overlap[np.argsort([mapping[i] for i in range(4)])],columns=['old_P'+str(i) for i in range(4)]).to_csv(P/'parent_overlap.csv')
print(records,flush=True);print('root',root.sum(),'unassigned',((eff<0)&~root).sum(),'heldout',len(docs),valid.sum(),flush=True)
