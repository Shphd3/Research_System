"""Build similarity graphs from frozen 64-token document prefixes; no test reads."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
import os
BASE=Path(__file__).resolve().parent
RUN=os.environ.get('FEATURE_PANEL','primary')
M=9 if RUN=='paired_9b' else 2
P=BASE if RUN=='primary' else BASE/RUN
F=65536 if M==9 else 32768
def matrix(j,v=None):
    j=j.reshape(-1,j.shape[-1]); k=j.shape[1]
    data=np.ones(j.size,np.float32) if v is None else v.flatten().astype('float32')
    a=sp.csr_matrix((data,j.flatten().astype('int32'),np.arange(0,j.size+1,k)),shape=(len(j),F))
    a.sort_indices()
    return a
def diagmap(A):
    n,g=connected_components(A,directed=False); sizes=np.bincount(g)
    idx=np.flatnonzero(g==np.argmax(sizes))
    return idx,{'components':n,'isolates':int((A.getnnz(axis=1)==0).sum()),'largest':len(idx)}
def solve(A,nvec):
    deg=np.asarray(A.sum(1)).ravel()
    inv=sp.diags(1/np.sqrt(deg.clip(1e-12)))
    norm=(inv@A@inv).astype('float64')
    val,vec=eigsh(norm,k=min(nvec,len(deg)-1),which='LA',v0=np.random.default_rng(17).normal(size=len(deg)),tol=2e-5,maxiter=5000)
    return 1-val[::-1],vec[:,::-1]
def label(vec,k):
    v=vec[:,:k]; v=v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-12)
    return KMeans(n_clusters=k,n_init=12,random_state=17).fit_predict(v)
def nearest(mat,ids):
    mat[np.arange(len(ids)),ids]=0
    cols=np.argpartition(mat,-40,axis=1)[:,-40:]
    data=mat[np.arange(len(ids))[:,None],cols]
    m=sp.csr_matrix((data.ravel(),cols.ravel(),np.arange(0,cols.size+1,40)),shape=mat.shape);m.eliminate_zeros();return m
def graph(x,kind,n_doc,dec=None):
    pos=np.arange(x.shape[0]).reshape(n_doc,-1); length=pos.shape[1]
    if kind=='doc':
        x=sp.csr_matrix((np.ones(pos.size),pos.ravel(),np.arange(0,pos.size+1,length)),shape=(n_doc,pos.size))@x
        x=x.astype('float32');x.data[:]=1
    if kind=='window':
        # Ordered center-neighbor pairs, including center; documents never cross.
        center=[];neighbor=[]
        for k in range(-4,5):
            a=pos[:,max(0,-k):min(length,length-k)].ravel()
            center.append(a);neighbor.append(a+k)
        ci=np.concatenate(center); ni=np.concatenate(neighbor)
        adj=sp.csr_matrix((np.ones(len(ci),np.float32),(ci,ni)),shape=(pos.size,pos.size)); y=adj@x
        total=len(ci); marg=np.asarray(y.sum(0)).ravel()
    else:
        y=x;total=x.shape[0];marg=np.asarray(x.sum(0)).ravel()
    xt=x.T.tocsr();blocks=[]; mixed=[]
    for i in range(0,x.shape[1],160):
        ids=np.arange(i,min(i+160,x.shape[1])); cnt=(xt[ids]@y).toarray()
        ppmi=np.log(np.maximum(1,cnt*total/(marg[ids,None]*marg[None,:]).clip(1)))
        ppmi[cnt<5]=0
        blocks.append(nearest(ppmi,ids))
        if dec is not None:
            # Normalize PPMI by the attainable log(total); positive cosine is already in [0,1].
            cos=(dec[ids]@dec.T).clamp_min(0).cpu().numpy()
            mixed.append(nearest(.8*ppmi/np.log(total)+.2*cos,ids))
    def sym(b):
        a=sp.vstack(b,format='csr');return a.maximum(a.T).tocsr()
    return sym(blocks),sym(mixed) if mixed else None
def main():
    import torch
    j=np.load(P/'qwen_build.npz')['j'];z=matrix(j)
    info=pd.read_csv(P/'qwen_feature_stats.csv.gz')
    hits=np.bincount(j.ravel(),minlength=F)
    ids=np.flatnonzero((info.p_doc.to_numpy()<=.2)&(info.events.to_numpy()>=50)&(hits>=20))
    config=json.load(open(BASE.parent/'1123_four_leaf/scaling_1124/last_layer/config_check.json'))[str(M)]
    config['sae_sha256']=json.load(open(P/'root_features.json'))['sae_sha256']
    w=torch.load(config['sae'],map_location='cpu',weights_only=True)['W_dec'].T
    dec=torch.nn.functional.normalize(w[ids].float().cuda(),dim=1)
    print('graph features',len(ids),flush=True); x=z[:,ids]
    meta={}; saved={}
    for kind in ['token','window','doc']:
        a,b=graph(x,kind,len(j),dec if kind=='token' else None)
        for name,G in [(kind,a)]+([('mixed',b)] if b is not None else []):
            ix,desc=diagmap(G); sub=G[ix][:,ix];vals,vec=solve(sub,32)
            sp.save_npz(P/f'graph_{name}.npz',G);np.savez(P/f'spectrum_{name}.npz',ids=ids,eigenvalues=vals,largest=ix,embedding=vec.astype('float32'))
            meta[name]=dict(desc,edges=G.nnz//2)
            for k in [7,8,14]:
                labs=np.full(F,-1,'int16');labs[ids[ix]]=label(vec,k); saved[f'{name}_{k}']=labs
            if name=='token':
                for k in [2,4]:
                    pg=label(vec,k);par=np.full(F,-1,'int16');par[ids[ix]]=pg
                    # A document's parent is the group with most feature events on its 64 tokens.
                    docmat=sp.csr_matrix((np.ones(j.shape[0]*j.shape[1]),np.arange(j.shape[0]*j.shape[1]),np.arange(0,j.shape[0]*j.shape[1]+1,j.shape[1])),shape=(len(j),len(j)*j.shape[1]))@z
                    features=ids[ix]; docvotes=np.stack([np.asarray(docmat[:,features[pg==p]].sum(1)).ravel() for p in range(k)],1)
                    winner=docvotes.argmax(1);leaf=np.full(F,-1,'int16');sr=np.zeros(F,bool)
                    for p in range(k):
                        sel=np.flatnonzero(pg==p);fi=features[sel]
                        own=winner==p
                        if own.all() or not own.any(): continue
                        pc=np.asarray((docmat[own][:,fi]>0).mean(0)).ravel();other=np.asarray((docmat[~own][:,fi]>0).mean(0)).ravel()
                        roots=(pc>.2)&(pc>=2*other);sr[fi[roots]]=True
                        sel=sel[~roots];h=sub[sel][:,sel];cc,_=diagmap(h)
                        if len(cc)<=8//k:continue
                        _,emb=solve(h[cc][:,cc],8//k);leaf[features[sel[cc]]]=p*(8//k)+label(emb,8//k)
                    saved[f'parent_{k}']=par;saved[f'local_roots_{k}']=sr;saved[f'tree_{k}_8']=leaf
            print(name,meta[name],flush=True)
        np.savez_compressed(P/'qwen_labels.npz',**saved)
        (P/'graph_audit.json').write_text(json.dumps(meta,indent=2))
    (P/'spectral_clusters.json').write_text(json.dumps(dict(model=config['model'],sae_sha256=config['sae_sha256'],layer=config['layer'],scope='Qwen 1536 DCLM build prefixes of length 64; labels -1 are unsupported or outside primary component',feature_ids_by_group={s:[np.flatnonzero(v==k).tolist() for k in range(int(v.max())+1)] for s,v in saved.items() if 'local_roots' not in s},local_roots={s:np.flatnonzero(v).tolist() for s,v in saved.items() if 'local_roots' in s})))
if __name__=='__main__':main()
