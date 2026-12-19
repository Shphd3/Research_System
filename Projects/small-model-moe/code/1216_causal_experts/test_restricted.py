import pytest,torch
from transfer import create

@pytest.mark.parametrize('kind',['length','const'])
def test_restricted(kind):
    torch.manual_seed(12)
    kw=dict(vocab=31,dim=32,rank=16,span=40,heads=4,layers=2)
    m=create(kind+'_gridpast1',**kw)
    torch.manual_seed(12)
    base=create('gridpast1',**kw)
    x=torch.randint(0,31,(3,30))
    p,g,a=m.predict(x)
    p2,_,a2=base.predict(x)
    assert torch.equal(p,p2) and torch.equal(a,a2)
    assert torch.equal(g[0],g[2])
    assert torch.equal(g[0,0],g[0,-1])
    y=(x+2)%31
    m(x,y).mean().backward()
    assert m.prior.grad.abs().max()>0
    assert m.mem_k.weight.grad.abs().max()>0
    assert m.route_head.weight.grad is None and m.trust.grad is None
    with torch.no_grad():m.prior[0].fill_(1.)
    _,g,_=m.predict(x)
    assert (g[0,0,1]==g[0,-1,1]).item()==(kind=='const')
    assert torch.equal(g[0],g[1])
