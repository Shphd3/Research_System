"""Replay the frozen 16k teacher on the original prefix-deduplicated holdout."""
from pathlib import Path
import hashlib,json
import numpy as np
P=Path(__file__).resolve().parent
R=P.parent
D=R.parent/'1126_qwen_dclm_last_scaling'
corpus=np.load(D/'tokens.npy',mmap_mode='r')
def key(i): return hashlib.blake2b(corpus[i,:32].tobytes(),digest_size=16).digest()
seen={key(i) for i in np.r_[np.load(D/'split.npz')['build'],np.load(R/'qwen_test.npz')['doc']]}
s=np.load(R/'qwen_fresh.npz');keep=[]
for i in s['doc']:
    k=key(i);keep.append(k not in seen);seen.add(k)
docs=s['doc'][keep];assert len(docs)==1009 and not set(docs)&set(np.load(P/'build_doc.npy'))
j=s['j'][keep].reshape(-1,50);e=s['v'][keep].reshape(-1,50).astype(float)**2
m=np.load(P/'teacher_map.npz')
def mass(l,n):return np.stack([(e*(l[j]==i)).sum(1) for i in range(n)],axis=1)
pa=mass(m['parent_effective'],4);le=mass(m['leaf_extended'],8).reshape(-1,4,2)
root=(e*m['root'][j]).sum(1);psum=pa.sum(1);active=psum>.1*(psum+root)
order=m['raw_to_display'];assert list(order)==[3,0,2,1]
winner=order[pa[:,order].argmax(1)];ix=np.arange(len(j));child=le[ix,winner]
def stats(ch,on):
    used=on&(ch.max(1)>0)
    return dict(used=int(used.sum()),pct=100*used.mean())
out=dict(docs=len(docs),tokens=len(j),current=stats(child,active),vote_parent_no_threshold=stats(child,psum>0),any_leaf_signal=int((le.sum((1,2))>0).sum()),no_leaf_signal=int((le.sum((1,2))==0).sum()),trigger=int(active.sum()))
# Flat row index modulo four matches the original fallback for these 64-token prefixes.
unchanged_parent=np.where(active,winner,ix%4)
out['only_lift_leaf_veto_same_parent']=stats(le[ix,unchanged_parent],np.ones(len(ix),dtype=bool))
sel=active&(child.max(1)>0)
w=(pa[ix,winner]/psum.clip(1e-30))*(child.max(1)/child.sum(1).clip(1e-30))
out['leaf_write_weight_quartiles']=np.quantile(w[sel],[.25,.5,.75]).tolist()
out['counts_current']=np.bincount((2*winner+child.argmax(1))[sel],minlength=8).tolist()
assert out['current']['used']==out['trigger']-3
print(json.dumps(out,indent=2));(P/'leaf_execution_replay.json').write_text(json.dumps(out,indent=2))
