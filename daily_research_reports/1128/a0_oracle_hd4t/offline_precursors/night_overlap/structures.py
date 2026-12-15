import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy import sparse as sp
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R))
from evaluate import info,specific,root,masses,shuffle
from extend_tail import D,tail
def clean():
    z=np.load(R/'qwen_fresh.npz');split=np.load(D/'split.npz');corpus=np.load(D/'tokens.npy',mmap_mode='r')
    def key(i):return hashlib.blake2b(corpus[i,:32].tobytes(),digest_size=16).digest()
    seen={key(i) for i in np.r_[split['build'],np.load(R/'qwen_test.npz')['doc']]};keep=[]
    for i in z['doc']:
        k=key(i);keep.append(k not in seen);seen.add(k)
    assert sum(keep)==1009
    return z['j'][keep],z['v'][keep],z['doc'][keep]
def extend(base):
    b=base.copy();sel=np.flatnonzero((b>=0)&~tail);freq=info.events.to_numpy()
    k=int(b.max()+1);n=np.bincount(b[sel],weights=freq[sel],minlength=k)
    w=sp.csr_matrix((1/n[b[sel]],(sel,b[sel])),shape=(len(b),k))
    split=np.load(D/'split.npz');mask=np.zeros(len(split['lengths']),bool);mask[split['build']]=True
    cnt=np.zeros(w.shape);tot=np.zeros(k)
    for fn in sorted((D/'counts').glob('*.npz')):
        off=int(fn.stem);a=sp.load_npz(fn);a=a[mask[off:off+a.shape[0]]];s=(a@w).toarray();ok=s.max(1)>0;a=a[ok];winner=s[ok].argmax(1);v=np.eye(k)[winner];a.data=np.ones(len(a.data),np.float32);cnt+=a.T@v;tot+=v.sum(0)
    scores=(cnt+20*cnt.sum(1,keepdims=True)/tot.sum())/(tot+20);scores[:,tot==0]=-1
    new=(b<0)&tail&(cnt.sum(1)>=20);b[new]=scores[new].argmax(1);return b
def main():
    j,v,_=clean();j=j.reshape(-1,50);e=v.reshape(-1,50).astype('float64')**2
    cfg=json.load(open(D/'config.json'));dec=torch.load(cfg['sae'],weights_only=True,map_location='cpu')['W_dec'].T.cuda().float();u=torch.nn.functional.normalize(dec,dim=1)
    wt=np.bincount(j.ravel(),weights=e.ravel(),minlength=len(u))/len(j)
    labels=np.load(R/'qwen_labels.npz'); rr=[];gg=[];caps=[];px=labels['parent_4']
    for name,key in [('flat','token_7'),('hier','tree_4_8')]:
        base=labels[key];ext=np.load(R/'tail_extension.npz')['full'] if name=='flat' else extend(base)
        np.save(P/(name+'_target_ids.npy'),ext)
        def avg(a,valid):
            nz=valid.reshape(-1,64).sum(1);return ((a*valid).reshape(-1,64).sum(1)[nz>0]/nz[nz>0]).mean()
        freq=info.events.to_numpy();m=masses(base,j,e);den=(specific[j]*e).sum(1)
        for task in ['all_detail','hidden_lowfreq']:
            if task=='all_detail':scores=m;target=m;d=den
            else:scores=masses(base,j,e*~tail[j]);target=masses(ext,j,e*tail[j]);d=(e*tail[j]).sum(1)
            valid=d>0; pscore=masses(px,j,e if task=='all_detail' else e*~tail[j])
            parent_score=scores.reshape(len(j),-1,2).sum(2) if name=='hier' else None
            for policy in (['free','one_parent'] if name=='hier' else ['free']):
                vote=scores.copy()
                if policy=='one_parent':vote=np.where((np.arange(vote.shape[1])//2)[None,:]==parent_score.argmax(1)[:,None],vote,0)
                order=np.argsort(-vote,axis=1,kind='stable')[:,:2];val=np.take_along_axis(target,order,axis=1)*(np.take_along_axis(vote,order,axis=1)>0)
                rr.append(dict(group=name,policy=policy,task=task,docs=1009,eligible=int(valid.sum()),top1=avg(val[:,0]/d.clip(1e-20),valid),top2=avg(val.sum(1)/d.clip(1e-20),valid),mean_active_leaf=(m>0).sum(1).mean(),mean_active_parent=(pscore>0).sum(1).mean() if name=='hier' and task=='all_detail' else np.nan,softshare_all_tokens=((m>=.1*den[:,None])&(m>0)).sum(1).__ge__(2).mean()))
        members=[np.flatnonzero(base==k) for k in np.unique(base[base>=0])]
        rel={}
        for ai,A in enumerate(members):
            for bi,B in enumerate(members[ai:],ai):
                typ='within' if ai==bi else ('across_leaf' if name=='flat' else 'siblings' if base[A[0]]//2==base[B[0]]//2 else 'cross_parent')
                g=(u[A]@u[B].T).square()
                if ai==bi:g=g[torch.triu(torch.ones_like(g,dtype=torch.bool),diagonal=1)]
                rel.setdefault(typ,[]).append(g.flatten().cpu().numpy())
            rel.setdefault('root_leaf',[]).append((u[np.flatnonzero(root)]@u[A].T).square().flatten().cpu().numpy())
        for typ,data in rel.items():
            a=np.concatenate(data);gg.append(dict(group=name,relation=typ,pairs=len(a),mean=a.mean(dtype=np.float64),p90=np.quantile(a,.9)))
        for mode in ['uniform','empirical']:
            w=u if mode=='uniform' else dec*torch.tensor(np.sqrt(wt),device='cuda',dtype=torch.float32)[:,None]
            bins=np.searchsorted(np.quantile(freq[specific],np.arange(1,10)/10),freq)
            for seed in range(4):
                lab=base if seed==0 else shuffle(base,bins,np.random.default_rng(seed))
                tr=tr2=0.;S=0.
                for g in np.unique(lab[lab>=0]):
                    f=w[lab==g];M=f.T@f;tr+=M.trace().item();tr2+=M.double().square().sum().item();S=S+M
                dense=tr**2/S.double().square().sum().item();isolated=tr**2/tr2
                caps.append(dict(group=name,weight=mode,seed=seed,partition='real' if seed==0 else 'frequency_shuffle',dense=dense,isolated=isolated,ratio=isolated/dense))
        print(name,flush=True)
    for n,k in [(rr,'routing'),(gg,'geometry'),(caps,'capacity')]:pd.DataFrame(n).to_csv(P/f'table3_{k}.csv',index=False)
if __name__=='__main__':main()
