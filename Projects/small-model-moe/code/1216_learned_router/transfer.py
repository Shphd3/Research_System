"""Differentiate through learning from other addresses. No clustering, discrete targets or teacher."""
import math
import torch
from learn import route_loss


def sufficient(x,y):
    return torch.cat((x.transpose(-1,-2)@x, x.transpose(-1,-2)@(y-x)),dim=-1).flatten(-2)


def solve(stats, weights, cfg):
    # Leading dimensions are folds, followed by addresses. Do not route bypass data into an expert.
    d=8
    pooled = (weights.transpose(-1,-2) @ stats).unflatten(-1,(d,2*d))
    xx,xr = pooled.split(d,dim=-1)
    eye=torch.eye(d,dtype=xx.dtype,device=xx.device)
    residual=torch.linalg.solve(xx + cfg.get('ridge',.5)*eye,xr)
    return (eye+residual)*cfg.get('scale',5.)


def weights(m,x,y,cfg):
    return m.router(x,y).softmax(-1)[:,1:]


def cross_loss(m, x, y, cfg):
    c,k,d=x.shape
    w=weights(m,x,y,cfg)
    stats=sufficient(x,y)
    if cfg.get('inside'):
        ops=solve(stats,w,cfg)
        z=torch.einsum('ckd,edb->ckeb',x,ops)
        if cfg.get('detach'):
            z=z.detach()
    else:
        idx=torch.randperm(c)
        order=idx.argsort()
        ops=solve(stats[idx].reshape(2,c//2,-1),w[idx].reshape(2,c//2,-1),cfg).flip(0)
        if cfg.get('detach'):
            ops=ops.detach()
        z=torch.einsum('fckd,fedb->fckeb',x[idx].reshape(2,c//2,k,d),ops).flatten(0,1)[order]
    logits=torch.cat([(x*math.log(999.)).unsqueeze(2),z],dim=2)
    return route_loss(logits,y,m.router.leave_one_out(x,y))


@torch.no_grad()
def materialize(m,x,y,cfg):
    matrix=solve(sufficient(x,y),weights(m,x,y,cfg),cfg)
    m.delta.copy_(matrix-2.*torch.eye(x.size(-1),device=x.device,dtype=x.dtype))
    ref=m.logits(x[:2])[:,:,1:]
    assert torch.allclose(ref,torch.einsum('ckd,edb->ckeb',x[:2],matrix),atol=2e-5)

