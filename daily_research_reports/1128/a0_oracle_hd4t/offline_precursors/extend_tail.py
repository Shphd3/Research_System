"""Fold low-frequency features into frozen token clusters using build documents only."""
import argparse,json
import numpy as np
import pandas as pd
from scipy import sparse as sp
from evaluate import P,info,specific,root,masses,ci,shuffle
from cluster_graph import F
D=P.parent/'1126_qwen_dclm_last_scaling'
base=np.load(P/'qwen_labels.npz')['token_7']
freq=info.events.to_numpy();cut=np.median(freq[specific]);tail=specific&(freq<=cut)
def build():
    build_ids=np.load(D/'split.npz')['build'];mask=np.zeros(176000,bool);mask[build_ids]=True
    high=(base>=0)&~tail;ix=np.flatnonzero(high)
    # Equalize build event mass across the seven anchors before a document votes.
    weight=1/np.bincount(base[ix],weights=freq[ix],minlength=7)
    W=sp.csr_matrix((weight[base[ix]],(ix,base[ix])),shape=(F,7))
    total=np.zeros(7);cnt=np.zeros((F,7));seen=0
    for path in sorted((D/'counts').glob('*.npz')):
        start=int(path.stem);a=sp.load_npz(path);a=a[mask[start:start+a.shape[0]]]
        scores=(a@W).toarray();ok=scores.max(1)>0;a=a[ok];w=scores[ok].argmax(1)
        a.data=np.ones(len(a.data),np.float32)
        pop=np.eye(7)[w];total+=pop.sum(0);cnt+=a.T@pop;seen+=len(w)
    global_p=cnt.sum(1)/seen
    odds=(cnt+20*global_p[:,None])/(total[None,:]+20)
    order=np.sort(odds,axis=1);ratio=order[:,-1]/np.maximum(order[:,-2],1e-12)
    eligible=tail&(base<0)&(cnt.sum(1)>=20)
    labels={}
    for name,accept in [('full',eligible),('selective',eligible&(ratio>=1.25))]:
        a=base.copy();a[accept]=odds[accept].argmax(1);labels[name]=a
    np.savez_compressed(P/'tail_extension.npz',base=base,**labels,ratio=ratio.astype('float32'),doc_group_counts=total)
    print('counts',total,eligible.sum(),flush=True)
def evaluate(clean=False):
    groups=np.load(P/'tail_extension.npz');s=np.load(P/'qwen_fresh.npz');e=s['v'].reshape(-1,50)**2;j=s['j'].reshape(-1,50)
    assert set(s['doc']).isdisjoint(np.load(P/'qwen_test.npz')['doc'])
    if clean:
        # Drop identical first-32-token prefixes against all build documents, prior test, and within fresh.
        import hashlib
        corpus=np.load(D/'tokens.npy',mmap_mode='r')
        seen={hashlib.blake2b(corpus[i,:32].tobytes(),digest_size=16).digest() for i in np.r_[np.load(D/'split.npz')['build'],np.load(P/'qwen_test.npz')['doc']]}
        keep=[]
        for i in s['doc']:
            key=hashlib.blake2b(corpus[i,:32].tobytes(),digest_size=16).digest()
            keep.append(key not in seen);seen.add(key)
        j=j.reshape(-1,64,50)[keep].reshape(-1,50);e=e.reshape(-1,64,50)[keep].reshape(-1,50)
        (P/'fresh_prefix_exclusions.json').write_text(json.dumps(dict(initial=len(keep),excluded=int(len(keep)-sum(keep)),kept=int(sum(keep)))))
    den=(e*tail[j]).sum(1);votes=masses(base,j,e*~tail[j]);valid=(votes.sum(1)>0)&(den>0)
    sel=np.argsort(-votes,axis=1,kind='stable')[:,:2];sel[np.take_along_axis(votes,sel,axis=1)<=0]=-1
    binf=np.searchsorted(np.quantile(freq[tail],np.arange(1,10)/10),freq)
    rng=np.random.default_rng(112624); docn=valid.reshape(-1,64).sum(1);docs=docn>0
    def credit(u,pick):
        v=np.take_along_axis(u,pick.clip(0),axis=1)*(pick>=0)
        vals=np.cumsum(v,axis=1)/den.clip(1e-12)[:,None]
        return (vals*valid[:,None]).reshape(-1,64,2).sum(1)[docs]/docn[docs,None]
    report=[];docscore={}
    for name in ['base','selective','full']:
        a=groups[name];u=masses(a,j,e*tail[j]);real=credit(u,sel);docscore[name]=real
        loadnull=0;shuf=0
        for k in range(20):
            ids=np.arange(len(j)).reshape(-1,64);sr=sel.copy()
            for c in ids.T:
                mask=c[valid[c]];sr[mask]=sel[rng.permutation(mask)]
            loadnull+=credit(u,sr)/20
            new=a.copy();new_only=(base<0)&(a>=0)&tail
            for b in np.unique(binf[new_only]):
                m=np.flatnonzero(new_only&(binf==b));new[m]=rng.permutation(a[m])
            shuf+=credit(masses(new,j,e*tail[j]),sel)/20
        for k in [0,1]:
            diff=real[:,k]-shuf[:,k];lo,hi=ci(diff)
            report.append(dict(name=name,top=k+1,earlier_test_docs_excluded=True,eligible_tokens=valid.sum(),docs=docs.sum(),new_features=((a>=0)&(base<0)).sum(),tail_energy_assigned=u.sum()/den.sum(),coverage=real[:,k].mean(),load_null=loadnull[:,k].mean(),permuted_new_ids=shuf[:,k].mean(),gap_vs_random_new=diff.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(report).to_csv(P/('fresh_tail_clean.csv' if clean else 'fresh_tail_extension.csv'),index=False);print(pd.DataFrame(report).to_string(index=False))
if __name__=='__main__':
    import sys
    build() if sys.argv[1]=='build' else evaluate(clean=sys.argv[1]=='clean')
