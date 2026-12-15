import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

def accumulate(i,v,routes,width=30000):
    ok=v>0
    route=routes.long()
    out=[]
    for level in range(4):
        k=1<<(level+1)
        key=i.long()*k+route[:,level,None]
        out.append(torch.bincount(key[ok],minlength=width*k).reshape(width,k))
    return torch.cat(out,dim=1)

def load_counts(routes):
    return torch.cat([torch.bincount(routes[:,l].long(),minlength=2**(l+1)) for l in range(4)])

def concentration(joint,load):
    n=joint[:,:2].sum(-1)
    m=[]
    at=0
    for k in (2,4,8,16):
        q=joint[:,at:at+k].double()/n[:,None].clamp_min(1)
        count=load[at:at+k].double()
        u=count/count.sum().clamp_min(1)
        m.append((q.square()/u.clamp_min(1e-20)).sum(-1))
        at+=k
    m=torch.stack(m,dim=1)
    m[n==0]=float('nan')
    return torch.cat([m,((1664+352*m.sum(1))/3072)[:,None]],dim=1)

def bands(p):
    p=p.double()
    edges=torch.quantile(p[p>0].log(),torch.linspace(0,1,11,device=p.device,dtype=p.dtype))
    b=torch.bucketize(p.clamp_min(1e-30).log(),edges[1:-1],right=True)
    b[p==0]=-1
    return b

def concentration_rows(m,binid):
    def med(x): return [float(y) if torch.isfinite(y) else None for y in torch.nanquantile(x,.5,dim=0)]
    return [{'band':b,'median':med(m if b=='all' else m[binid==b]) if b=='all' or torch.any(binid==b) else [None]*5} for b in ['all',*range(10)]]

def sibling_match(cross):
    # Each child permutation is optimized within its already aligned parent.
    parents=np.array([0])
    result=[]
    for l,c in enumerate(cross):
        m=np.zeros(2**(l+1),dtype=int)
        for i,j in enumerate(parents):
            a,b=linear_sum_assignment(-c[2*i:2*i+2,2*j:2*j+2])
            m[2*i+a]=2*j+b
        result.append(float(c[np.arange(len(m)),m].sum()/max(c.sum(),1)))
        parents=m
    return result
