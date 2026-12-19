"""Causal credit for document writes. Only the learned key logits receive gradients here."""
from numbers import Real
import math

import torch


def _cast(xs):
    if not all(isinstance(a,torch.Tensor) and a.is_floating_point() for a in xs):
        raise TypeError('Expected floating-point tensors')
    if len({a.device for a in xs})!=1:
        raise ValueError('All inputs must be on one device')
    dtype=torch.float64 if all(a.dtype==torch.float64 for a in xs) else torch.float32
    return [a.to(dtype=dtype) for a in xs]


@torch.no_grad()
def _past(q, values, r, beta, residual, mode):
    if mode=='none' or q.shape[1]<=1:
        return torch.zeros_like(q)
    # Compute only revealed positions, never request the last label.
    prob=q[:,:-1]
    if mode=='share':
        raw=prob
        eps=.01
    else:
        # All experts compared with the same origin. An identical set of values
        # has exactly zero effect even if the FP sum of q is slightly off one.
        relative=values[:,:-1]-values[:,:-1,:1]
        error=residual[:,:-1]
        gate=r[:,:-1]
        # Divide by per-position upper bounds before the large products.
        # Divide the fixed RMS floor by precisely the same factors.
        vs=relative.abs().amax((-1,-2),keepdim=True).clamp_min_(1.)
        ds=error.abs().amax(-1,keepdim=True).clamp_min_(1.)
        bs=beta.abs().clamp_min_(1.)
        gs=gate.abs().clamp_min_(1.)
        eps=.01/vs.squeeze(-1)/ds/bs/gs
        slope=((relative/vs)*(error/ds).unsqueeze(-2)).sum(-1)
        if mode=='grad':
            slope=prob*(slope-(slope*prob).sum(-1,keepdim=True))
        # For other modes a common additive constant cancels in the mean.
        raw=slope*(gate/gs)*(beta/bs)
        if mode=='oppose':raw=-raw
        if mode=='roll':raw=raw.roll(1,-1)
    z=raw-raw.mean(-1,keepdim=True)
    rms=(z.square().mean(-1,keepdim=True)+eps**2).sqrt()
    score=(z/rms.clamp_min_(torch.finfo(q.dtype).tiny)).clamp_(-3.,3.)
    return torch.cat([torch.zeros_like(q[:,:1]),score],dim=1)


def credit_assignment(key_logits,q,values,r,beta,residual,mode,strength):
    """Calculate writes using x[t] revealed after provisional prediction from position t-1."""
    if mode not in ('gain','grad','oppose','roll','share','none'):
        raise ValueError('Unsupported mode')
    if isinstance(strength,bool) or not isinstance(strength,Real):
        raise TypeError('Strength must be a real number')
    if not math.isfinite(strength) or strength<0:
        raise ValueError('Strength must be finite and nonnegative')
    logits,q,v,r,b,e=_cast([key_logits,q,values,r,beta,residual])
    if logits.ndim!=3 or logits.shape[-1]<2 or logits.shape!=q.shape:
        raise ValueError('Expected key and query arrays [batch, time, slots]')
    B,T,E=logits.shape
    if (v.ndim!=4 or v.shape[:3]!=logits.shape or v.shape[-1]<1 or r.shape!=(B,T,1)
            or b.ndim!=0 or e.shape!=(B,T,v.shape[-1])):
        raise ValueError('Invalid dimensions for values, read strength or residual')
    with torch.autocast(logits.device.type,enabled=False):
        credit=_past(q,v,r,b,e,mode)
        return E*(logits+float(strength)*credit).softmax(-1),credit


def pool_writes(w,D,pool):
    """Prefix sufficient statistics for slot-specific or centered writes."""
    if pool not in ('center','raw'):
        raise ValueError('Unknown pooling method')
    weights,signal=_cast([w,D])
    if (weights.ndim!=3 or signal.ndim!=3 or weights.shape[:2]!=signal.shape[:2]
            or weights.shape[-1]<2 or signal.shape[-1]<1):
        raise ValueError('Incompatible write shapes')
    with torch.autocast(weights.device.type,enabled=False):
        acc=(weights[...,None]*signal.unsqueeze(2)).cumsum(1)
        if pool=='center':
            count=torch.arange(1,1+weights.size(1),device=w.device,dtype=weights.dtype)[None,:,None]
            average=weights.cumsum(1)/count
            acc=acc-average[...,None]*signal.cumsum(1).unsqueeze(2)
        return acc

