import torch,torch.nn.functional as F
from functional_sae import Metric,centered_router,responses,select
from transfer import create

def test_response_energy():
    torch.manual_seed(11)
    m=create('aligned_grouped_8_top_plain_bal_soft_dense',dim=128,vocab=128,heads=4,rank=32,layers=2,span=8).eval().requires_grad_(False)
    x=torch.randn(12,128)
    r=responses(m,x,chunk=5).view(12,8,4)
    g=m._route_detailed(x[None],0)[0][0]
    w=centered_router(m)
    z=m.intra_routers[0](x).reshape(12,8,4)
    torch.testing.assert_close(F.linear(x,w).view_as(z),z-z.mean(-1,keepdim=True),atol=1.e-6,rtol=1.e-5)
    def apply(d):
        m.fair_override=lambda *unused:d[None]
        return m._grouped_moe_ffn(m.blocks[1].ffn,x[None],x[None],0)[0][0]
    base=apply(g)
    for j in (0,4,7):
        for i in range(4):
            b=g.clone()
            b[:,j]=0;b[:,j,i]=1
            torch.testing.assert_close((apply(b)-base).square().sum(-1),r[:,j,i],atol=1.e-6,rtol=1e-5)
    mask=Metric(m,x,'effect',r.flatten(1))
    idx=torch.arange(6)
    delta=torch.zeros(6,128,requires_grad=True)
    loss=mask(delta,idx)
    assert float(loss)==0 and abs(float(mask.importance.mean())-1)<1.e-5
    assert mask(x[idx],idx)>0
    loss.backward()
    assert torch.count_nonzero(delta.grad)==0

def test_label_free():
    pool=torch.tensor([[[2,1],[0,2],[0,1],[-1,-1]]])
    x=torch.tensor([[[1.,1.],[.95,1.],[-1.,0.],[0.,-.1]]])
    assert select(x,pool).tolist()==[[1,0,1,-1]]
