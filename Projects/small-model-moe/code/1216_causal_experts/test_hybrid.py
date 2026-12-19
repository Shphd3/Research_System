import pytest,torch
from transfer import create

@pytest.mark.parametrize('mode',['always','learn','prob'])
@pytest.mark.parametrize('window',['w4','p60','p67','p0'])
def test_linked(mode,window):
    def make(n):
        torch.manual_seed(425)
        return create(f'hybrid_{n}_16_{window}_{mode}_gridpast1',vocab=31,span=27,dim=32,layers=2,heads=4,rank=16)
    m=make(4);b=make(0)
    x=torch.randint(0,31,(2,23));y=torch.randint_like(x,0,31)
    c,e,d=m.paths(x)
    assert torch.equal(m.distribution(c,x),b.distribution(b.predict(x),x))
    assert torch.equal(m.distribution(c,x),m.distribution(m.predict(x,['edit']),x))
    assert torch.equal(c[1],e[1]) and torch.equal(c[2],e[2])
    assert not e[1].requires_grad and not e[2].requires_grad
    assert torch.allclose(m.distribution(e,x).sum(-1),torch.ones_like(x).float(),atol=1.e-6)
    for n in (1,3,12,18):
        z=x[:,:n]
        assert torch.allclose(m.distribution(e,x)[:,:n],m.distribution(m.predict(z),z),atol=2.e-6)
    if window!='p0':
        xp=x.clone();xp[:,:3]=(xp[:,:3]+5)%31
        assert torch.equal(m.encode(x)[:,-1],m.encode(xp)[:,-1])
    l,l0=m.components(x,y)
    assert torch.equal(l,m(x,y)) and torch.equal(l0,b(x,y))
    l.mean().backward()
    for k,p in m.named_parameters():
        assert (p.grad is not None)==k.startswith('editor.'),k
        if p.grad is not None:assert torch.isfinite(p.grad).all()
    m.zero_grad(set_to_none=True)
    l0.mean().backward()
    b(x,y).mean().backward()
    for k,p in m.named_parameters():
        if k.startswith('editor.'):assert p.grad is None
        else:assert torch.equal(p.grad,dict(b.named_parameters())[k].grad),k

def test_editable_follow():
    torch.manual_seed(43)
    m=create('hybrid_4_16_p60_learn_dense',vocab=37,span=40,dim=32,layers=2,heads=4,rank=16)
    x=torch.randint(0,37,(3,14))
    c,e,(g,r)=m.paths(x)
    assert e[1] is None and e[2] is None
    assert torch.allclose(g.sum(-1),torch.ones_like(x).float())
    assert (r>0).all() and (r<1).all()
    assert not torch.equal(e[0],c[0])
    assert torch.equal(m.coverage.triu(1).isneginf(),torch.ones(40,40,dtype=torch.bool).triu(1))

