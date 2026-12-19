import torch,pytest
from transfer import create

@pytest.mark.parametrize('base',['one','gridpast1','basis_0_plain_gridpast1','basis_8_mix_gridpast1'])
def test_compatibility(base):
    torch.manual_seed(1204)
    m=create('agree_'+base,dim=32,rank=16,layers=2,heads=4,vocab=67,span=22)
    x=torch.randint(0,67,(2,17));y=torch.randint_like(x,0,67)
    raw=m.predict(x)
    assert torch.allclose(raw[1],m.predict(x,['agreement'])[1],atol=1e-6)
    with torch.no_grad():m.compatibility.model[-1].weight.normal_(std=.3)
    z=m.predict(x)
    for t in (1,2,5,15):
        ref=m.predict(x[:,:t])
        assert torch.allclose(ref[1],z[1][:,:t],atol=2e-6)
        v=x.clone();v[:,t:]=(v[:,t:]+25)%67
        assert torch.allclose(m.predict(v)[1][:,:t],z[1][:,:t],atol=1.e-6)
    prob=m.distribution(z,x)
    lp=m.target(z,x,y)
    assert torch.allclose(lp.exp(),prob.gather(-1,y[...,None]).squeeze(-1),atol=1e-6)
    assert torch.allclose(prob.sum(-1),torch.ones_like(lp),atol=1e-6)
    (-lp.mean()).backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters())
