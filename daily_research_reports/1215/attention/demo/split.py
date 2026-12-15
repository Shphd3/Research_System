"""Common candidate library and explicit SGD increments. All gradients are already token-reduced."""
import torch
import numpy as np
from torch.nn import functional as F
from itertools import combinations

DEFS=('F','E','S','T','RND')
def basis(W):
    # One deterministic set of pairs for all definitions on this weight.
    U,s,Vh=torch.linalg.svd(W.detach().cpu().float(),full_matrices=False)
    return U.to(W.device).contiguous(),s.to(W.device),Vh.T.to(W.device).contiguous()
def dirder(G,u,v):
    return ((G@v)*u).sum(dim=-2)

def library(s,acts,derivs,seed=1215,rank=8):
    # acts is (source/documents, length, components). Entire discovery pool for F and E.
    x=acts.reshape(-1,acts.size(-1))
    assert torch.isfinite(x).all()
    # Quantile uses a fixed histogram-free order statistic on CPU for large matrices.
    ab=x.detach().abs().cpu().numpy()
    th=np.quantile(ab,[.8,.9,.95])
    d=derivs
    products=torch.stack([d[i]*d[j] for i,j in combinations(range(len(d)),2)])
    def freq(t):return (x.abs()>float(t)).float().mean(0)
    def avg(t):return t.float().mean(0)
    hit=x.abs()>float(th[1])
    scores=dict(F=avg(hit),E=avg(x*x),S=s,T=avg(products),F80=freq(th[0]),F95=freq(th[2]),
                center=x.var(0,correction=0),signed=avg(x),agree=avg(products>0),peak=x.abs().amax(0),
                trimF=avg(hit.view_as(acts)[:,4:-4].flatten(0,1)),
                trimE=avg(acts[:,4:-4].flatten(0,1).square()),
                cover=avg(hit.view_as(acts).any(dim=1)),
                condhigh=(x*x*hit).sum(0)/hit.sum(0).clamp_min(1),
                condlow=(x*x*(~hit)).sum(0)/(~hit).sum(0).clamp_min(1))
    scores['RND']=torch.rand(len(s),generator=torch.Generator().manual_seed(seed)).to(x.device)
    assert torch.allclose(scores['F']*scores['condhigh']+(1-scores['F'])*scores['condlow'],scores['E'],atol=1e-6,rtol=1e-4)
    idx={k:torch.argsort(a,descending=True,stable=True)[:rank] for k,a in scores.items()}
    return idx,scores,th
def sub(U,V,ids):
    return U[:,ids].contiguous(),V[:,ids].contiguous()
def partition(g,u,v):
    h=u@(u.T@g)
    x=((g-h)@v)@v.T
    return h,x,g-h-x
def direct(G,mode,alpha=.5):
    if mode=='dense':return torch.zeros_like(G)
    if mode=='ordinary':return G
    raise KeyError(mode)
def dot(dt1,dt2):return sum((a*b).sum() for a,b in zip(dt1,dt2))
def length(dt):return dot(dt,dt).sqrt()
def linear(dt,c):return tuple(z*c for z in dt)
def add(dt,ds,c=1.):return tuple(a+b*c for a,b in zip(dt,ds))
def parts(g,u,v):
    h,x,z=partition(g,u,v)
    xsum=x.sum(0)
    z0=(h.sum(0)+xsum,z)
    z1=(h.sum(0),z+x)
    contrast=x-x.mean(0,keepdim=True)
    return z0,z1,contrast
def proposal(g,u,v,mode,alpha=.5):
    a,b,c=parts(g,u,v)
    if mode=='a0':return a
    if mode=='a1':return b
    if mode=='half':return linear(a,.5)
    if mode=='center':return a[0],a[1]+c
    if mode=='cmatch':
        p=a[0],a[1]+c
        return linear(p,length(a)/length(p).clamp_min(1e-20))
    if mode=='equal':return linear(b,length(a)/length(b).clamp_min(1e-20))
    if mode=='shrink':return linear(a,length(b)/length(a).clamp_min(1e-20))
    if mode in ['mid','learn']:return add(a,add(b,a,-1),alpha)
    raise KeyError(mode)
def dense_gates(z):
    vals,idx=z.topk(2,dim=-1)
    return torch.zeros_like(z).scatter(-1,idx,vals.softmax(-1))
def delta(x,D,p):
    # Reference materialization for the small ablation: zero gate to nonselected experts.
    # No evaluation of alternate routes or candidate losses. Sparse inference tested separately.
    return ((x@D.flatten(0,1).T).view(*x.shape[:-1],D.shape[0],D.shape[1])*p.unsqueeze(-1)).sum(-2)
def check_math():
    cpu=torch.Generator().manual_seed(233)
    g=torch.randn(4,16,12,generator=cpu,dtype=torch.float64)
    u=torch.linalg.qr(torch.randn(16,4,generator=cpu,dtype=g.dtype)).Q
    v=torch.linalg.qr(torch.randn(12,4,generator=cpu,dtype=g.dtype)).Q
    h,x,z=partition(g,u,v)
    errors=[float((g-h-x-z).abs().max()),max(abs(float(torch.sum(a*b)))for a,b in combinations([h,x,z],2))]
    p=torch.tensor([.5,.5,0.,0.],dtype=g.dtype)
    X=x[0]
    gt=p[:,None,None]*X
    a,b,c=parts(gt,u,v)
    errors.append(float((b[0]+torch.einsum('e,eij->ij',p,b[1])-.5*X).abs().max()))
    r=torch.randn(9,12,generator=cpu,dtype=g.dtype)
    gates=dense_gates(torch.randn(9,4,generator=cpu,dtype=g.dtype))
    labels=torch.randint(16,(9,),generator=cpu)
    data=(a[0].clone().requires_grad_(),a[1].clone().requires_grad_())
    def loss(tensors):
        return F.cross_entropy(F.linear(r,tensors[0])+delta(r,tensors[1],gates),labels)
    ga,gb=torch.autograd.grad(loss(data),data)
    errors.append(float((ga-gb.sum(0)).abs().max()))
    f=lambda s:loss(add(a,add(b,a,-1),s))
    mid=tuple(t.detach().requires_grad_()for t in add(a,add(b,a,-1),.5))
    analytic=float(dot(torch.autograd.grad(loss(mid),mid),add(b,a,-1)))
    fd=float((f(.50001)-f(.49999))/.00002)
    errors.append(abs(analytic-fd))
    assert max(errors)<1.e-7,errors
    return dict(errors=errors,analytic=analytic,finite=fd)
if __name__=='__main__':print(check_math())
