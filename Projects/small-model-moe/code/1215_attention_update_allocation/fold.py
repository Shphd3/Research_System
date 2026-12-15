"""Calibrate a shared Attention matrix and a causal, optional two-expert residual.

Deployment weight W+C and residuals D_e-C preserve every full Top-2 output.
Only calibration uses the task adjoint. No score estimates see future tokens at inference.
"""
import time,math
import torch,torch.nn as nn
from torch.nn import functional as F
from split import dense_gates
MODES=['full','all','mean','merge','top1','fit50','fit25','norm50','norm25','conf50','rand50','rand25']
def norm(x):return F.layer_norm(x,(x.size(-1),))
def table(x,router):return dense_gates(F.linear(norm(x),router))
def ridge(x,y,scale):
    # x = rows by inputs, y = rows by outputs.
    a=x.double(); b=y.double()
    mat=a.T@a
    k=mat.diag().mean().clamp_min(1e-15)*scale
    mat.diagonal().add_(k)
    v=torch.linalg.solve(mat,a.T@b)
    assert torch.isfinite(v).all()
    return v.T.to(x.dtype).contiguous(),float(k)
@torch.no_grad()
def apply_selected(x,p,d,m):
    # Rows with m=False trigger no expert multiplications. Each expert sees a compact batch.
    h=x.reshape(-1,x.shape[-1]);q=p.reshape(-1,p.shape[-1])
    y=h.new_zeros((len(h),d.shape[1]))
    for i in range(d.size(0)):
        rows=torch.nonzero((q[:,i]!=0)&m.reshape(-1),as_tuple=False).flatten()
        y.index_add_(0,rows,F.linear(h.index_select(0,rows),d[i])*q[rows,i,None])
    return y.view(*x.shape[:-1],d.size(1))
@torch.no_grad()
def original(x,p,D):
    return apply_selected(x,p,D,torch.ones_like(p[...,0],dtype=torch.bool))
@torch.no_grad()
def fit_shared(x,D,gate):
    xx=x.reshape(-1,x.shape[-1])
    p=table(xx,gate)
    assert torch.isfinite(p).all() and ((p>0).sum(-1)>=1).all() and ((p>0).sum(-1)<=2).all() and float((p.sum(-1)-1).abs().max())<2.e-6
    u=original(xx,p,D)
    C,lam=ridge(xx,u,.001)
    mean=(D*p.mean(0)[:,None,None]).sum(0)
    err=u-F.linear(xx,C)
    den=u.square().sum().clamp_min(1e-20)
    stats=dict(rows=len(xx),ridge=lam,share_resid=float(err.square().sum()/den),
               mean_resid=float((u-F.linear(xx,mean)).square().sum()/den))
    return C,mean,err,stats
@torch.no_grad()
def fit_score(x,g,err,gate):
    xx=x.view(-1,x.shape[-1])
    f=norm(xx)
    adj=g.reshape_as(err)
    gain=(adj*err).sum(-1)
    score=torch.stack([gain.abs(),err.norm(dim=-1)],-1)
    t=(score/score.mean(0,keepdim=True).clamp_min(1e-20)).log1p()
    coef,lam=ridge(f-f.mean(0),t-t.mean(0),.01)
    # The intercept is absorbed into the per-head calibration threshold.
    v=F.linear(f,coef)
    pred=torch.cat([v,table(xx,gate).amax(-1,keepdim=True)],-1)
    cuts=torch.quantile(pred,torch.tensor([.5,.75],device=x.device),dim=0)
    return coef,cuts,dict(score_ridge=lam,adj_mean=float(score[:,0].mean()),dot=float(gain.mean()),
                  mean_activation=float(score[:,1].mean()),thresholds=cuts.tolist(),
                  fractions=[(pred>v).float().mean(0).tolist()for v in cuts])
class Switch(nn.Module):
    def __init__(self,W,D,route,C,mean,coef,cuts,mode='fit50',seed=1):
        super().__init__()
        self.mode=mode
        self.seed=seed;self.record=None
        # During benchmarking choose the variant once. No original matrices required for deployment.
        if mode=='mean':a=mean
        elif mode in ('top1','full'):a=torch.zeros_like(C)
        else:a=C
        self.register_buffer('base',(W+a).detach())
        if mode not in ('mean','merge'):
            self.register_buffer('experts',(D-a).detach())
            self.register_buffer('router',route.detach().clone())
        if mode.endswith(('25','50')):
            col=2 if mode.startswith('conf')else int(mode.startswith('norm'))
            self.register_buffer('cut',cuts[int(mode.endswith('25')),col].detach().clone())
            if col!=2:self.register_buffer('w',coef[col:col+1].detach().clone())
        self.override=None
    @torch.no_grad()
    def forward(self,x):
        out=F.linear(x,self.base)
        if self.mode in ('mean','merge'):return out
        p=table(x,self.router)
        if self.mode in ('full','all','top1'):
            if self.mode=='top1':p=F.one_hot(p.argmax(-1),p.shape[-1]).to(x.dtype)
            use=torch.ones_like(p[...,0],dtype=torch.bool)
        else:
            score=p.amax(-1)if self.mode.startswith('conf')else F.linear(norm(x),self.w).squeeze(-1)
            use=score>self.cut
            if self.mode.startswith('rand'):
                # Post hoc sham. Randomize the calibrated binary calls to match their count in this batch.
                perm=torch.randperm(use.numel(),generator=torch.Generator().manual_seed(self.seed)).to(use.device)
                use=use.reshape(-1)[perm].reshape_as(use)
                self.seed+=7
            if self.override is not None:use=self.override
        self.record=use.detach()
        return out+apply_selected(x,p,self.experts,use)
@torch.no_grad()
def speed(f,x,reps=12):
    def sync():
        if x.is_cuda:torch.cuda.synchronize()
    for _ in range(5):f(x)
    samples=[]
    for _ in range(5):
        sync()
        t=time.perf_counter()
        for _ in range(reps):f(x)
        sync();samples.append((time.perf_counter()-t)/reps)
    return samples
