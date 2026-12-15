"""Build cross-fitted token means outside the intervention panel and count within-type effects."""
import numpy as np
from read_pc import *
def make():
    ids,z,doc,idx,effects=load(ROOT/'pc-r1')
    assert len(ids)==5120
    train=ids[:4096].reshape(-1)
    valid=ids[4096:]
    scores=z[:4096].reshape(-1,2).astype(float)
    hold=z[4096:]
    valid_doc=doc[4096:]
    counts=np.bincount(train,minlength=248320)
    mu=np.stack([np.bincount(train,weights=u,minlength=248320)/np.maximum(counts,1)for u in scores.T],1)
    mu[counts<16]=0
    flags=np.zeros((248320,4),bool)
    # Use the full vocabulary to measure predicted class mass; decode only is not a labeling signal for training.
    for i in range(TOK.get_vocab_size()):
        tok=decode(i)
        flags[i]=bool(re.search(r'[A-Za-z]$',tok)),bool(re.match(r'^[A-Za-z]',tok)),tok.isspace(),'\n' in tok
    np.savez(ROOT/'inputs'/'pc2_probe.npz',mu=mu,counts=counts,flags=flags,ids=valid,doc=valid_doc,z=hold)
    rows=[];contexts=[]
    for title,cur,signed in [('combined',ids,z),('fresh',ids[:4096],z[:4096]),('replicate',valid,hold)]:
        x=cur[:,:,:63].reshape(-1)
        y=cur[:,:,1:].reshape(-1)
        h=np.abs(signed[:,:,:63,0].reshape(-1))>=2
        end=flags[x,0]
        cont=flags[y,1]
        n=flags.shape[0]
        def count(m):return np.bincount(x[m],minlength=n)
        a,b,c,d=[count(end&q&t) for q,t in [(h,cont),(h,~cont),(~h,cont),(~h,~cont)]]
        use=((a+b)>=5)&((c+d)>=5)
        delta=a/np.maximum(a+b,1)-c/np.maximum(c+d,1)
        weights=np.minimum(a+b,c+d)[use]
        row=dict(group=title,n=int(end.sum()),both_groups=int(use.sum()),strong=int((h&end).sum()),weak=int((~h&end).sum()),
                 continuation_strong=float(cont[end&h].mean()),continuation_weak=float(cont[end&~h].mean()),
                 type_diff=float(delta[use].mean()),weighted=float(np.average(delta[use],weights=weights)),
                 n_positive=int((delta[use]>0).sum()),n_negative=int((delta[use]<0).sum()))
        rows.append(row);print(row)
        if title=='combined':
            top=np.argsort(-np.minimum(a+b,c+d))
            for i in top:
                if not use[i] or not re.fullmatch(r' ?[A-Za-z]{3,}',decode(i)):continue
                for s0 in [True,False]:
                    for p in np.flatnonzero((x==i)&(h==s0)&(cont==s0))[:4]:
                        di,pos=divmod(int(p),63)
                        a0,b0=divmod(di,4)
                        inp=ids[a0,b0]
                        contexts.append(dict(type=decode(i),tok=int(i),strong=int(s0),n_hi=int(a[i]+b[i]),n_lo=int(c[i]+d[i]),
                            hi=float(a[i]/(a[i]+b[i])),lo=float(c[i]/(c[i]+d[i])),doc=int(doc[a0,b0]),pos=pos,z=float(z[a0,b0,pos,0]),
                            before=decode(inp[max(0,pos-8):pos]),after=decode(inp[pos+1:min(64,pos+7)])))
    dest=ROOT/'analysis_pc-r1'
    write_csv(dest/'same_token.csv',rows)
    write_csv(dest/'boundary_examples.csv',contexts)
if __name__=='__main__':make()
