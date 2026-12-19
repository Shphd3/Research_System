import torch,pytest
from transfer import create

@pytest.mark.parametrize("arm",["cplm","tilt_8_static_dense","tilt_8_track_dense","tilt_8_track_gridpast1","factor_8_raw_gridpast1"])
def test_prediction(arm):
    torch.manual_seed(401)
    m=create(arm,vocab=27,dim=32,layers=1,rank=16,span=20,heads=2)
    x=torch.randint(0,27,(5,18));y=torch.randint_like(x,0,27)
    parts=m.predict(x)
    prob=m.distribution(parts,x)
    logp=m.target(parts,x,y)
    assert torch.allclose(prob.sum(-1),torch.ones_like(logp),atol=1e-6)
    assert torch.allclose(logp.exp(),prob.gather(-1,y[...,None]).squeeze(-1),atol=1e-6)
    for t in (1,4,15):
        z=x[:,:t]
        assert torch.allclose(prob[:,:t],m.distribution(m.predict(z),z),atol=1e-6)
    if arm=='cplm':
        h=m.encode(x)
        trigger=torch.cat((m.lm_head(h),m.extra(h)),dim=-1).softmax(-1)[...,-1]
        k=torch.cat((m.sink[None,None].expand(len(x),1,-1),m.cp_key(h)),dim=1)
        s=((m.cp_query(h)@k.transpose(-1,-2))/m.dim**.5)
        a=s.masked_fill(torch.ones_like(s,dtype=torch.bool).triu(2),-torch.inf).softmax(-1)
        assert torch.allclose(trigger*(1-a[...,0]),parts[1][...,1],atol=1e-6)
    (-logp.mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
