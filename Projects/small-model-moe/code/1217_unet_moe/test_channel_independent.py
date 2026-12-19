import torch, pytest
from torch.nn import functional as F
from channel import transform

def test_gradient_comparison():
    torch.manual_seed(1003)
    b,t,d,e,h=3,7,8,4,10
    for mode in ('silu','pos','mod','bilinear','complement','gelu'):
        for k in (0,3):
            xs=[torch.randn(*a,requires_grad=True,dtype=torch.float64) for a in ((b,t,d),(b,t,d),(e,d,h),(e,d,h),(e,h,d),(b,t,e))]
            c,cond,w1,wg,w2,g=xs
            y=transform(*xs,mode=mode,k=k,gain=.7)
            a=torch.einsum('btd,edh->bteh',c,w1)
            f=torch.einsum('btd,edh->bteh',cond,wg)
            z={'mod':F.gelu(a)*(1+.7*f.tanh()),'complement':F.gelu(a)*(1+.7*torch.tanh(.5*f)),
               'silu':a*f*f.sigmoid(),'bilinear':a*f,'gelu':a*F.gelu(f),'pos':a.relu()*f}[mode]
            if k:z=z*(z.abs()>=z.abs().sort(descending=True).values[...,k-1:k])
            ref=torch.einsum('bteh,ehd,bte->btd',z,w2,g)
            torch.testing.assert_close(ref,y)
            delta=torch.randn_like(ref)
            for r,p in zip(torch.autograd.grad(ref,xs,delta),torch.autograd.grad(y,xs,delta)):torch.testing.assert_close(r,p)
def test_autocast_gradient():
    torch.manual_seed(133)
    x=torch.randn(1,8,16,requires_grad=True)
    w=torch.randn(3,16,16,requires_grad=True)
    with torch.autocast('cpu',torch.bfloat16):
        y=transform(x,x,w,w,w,torch.randn(1,8,3),mode='silu',k=8)
    assert y.dtype==torch.bfloat16
    y.sum().backward()
    assert x.grad.isfinite().all() and w.grad.isfinite().all()

