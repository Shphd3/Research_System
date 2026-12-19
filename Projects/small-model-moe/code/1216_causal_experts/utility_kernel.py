"""Read-router ascent directions. No current label enters any prefix estimate."""
import torch
from torch.nn import functional as F


def utility(q,v,r,beta,epsilon):
    """Derivative of mixed log likelihood with respect to the softmax preactivation.

    epsilon is posterior_vocab times (U[y] - E[p_vocab] U). v has a slot axis.
    """
    assert q.shape==v.shape[:-1] and r.shape==(*q.shape[:-1],1)
    assert epsilon.shape==(*q.shape[:-1],v.shape[-1])
    raw=(epsilon.unsqueeze(-2)*v).sum(-1)*r*beta
    return q*(raw-(raw*q).sum(-1,keepdim=True))


def shifted(x):
    return torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],1)


def history(q,g,pool,other=False):
    """Emit the normalized cumulative direction projected onto earlier positions only.

    The cross-document control uses another document's keys and updates,
    with this recipient's current query held fixed.
    """
    assert q.ndim==g.ndim==3 and q.shape==g.shape
    if pool=='mean':
        s=shifted(g.cumsum(1))
        if other:s=s.roll(1,0)
    else:
        assert pool=='match'
        s=shifted((q.unsqueeze(-1)*g.unsqueeze(-2)).cumsum(1))
        if other:s=s.roll(1,0)
        s=(s*q.unsqueeze(-1)).sum(-2)
    return F.normalize(s,dim=-1,eps=1.e-10)


def recordings(q,truth,approx):
    out={}
    for group,g in [('exact',truth),('public',approx)]:
        for pool in ('mean','match'):
            x=history(q,g,pool)
            donor=history(q,g,pool,True)
            for k,b in [('self',x),('donor',donor),('roll',x.roll(1,-1))]:
                out[group+'_'+pool+'_'+k]=(b*truth).sum(-1)
    return out

