import pytest,torch
from transfer import create

@pytest.mark.parametrize("arm",["short","table_1","table_4_full","latent_4","vector_4","latent_4_full","edit_4_pool","vector_4_pool","ffn_1","ffn_4_top2","ffn_4","vector_4_pool_drop20","vector_4_pool_center","vector_4_context","join_8_pastflat_full_gridpast1","join_4_lag_full_gridpast1","join_4_mix_full_past1","join_1_pool_short_gridpast1","join_4_token_full_past1"])
def test_transfer(arm):
    torch.manual_seed(12)
    m=create(arm,vocab=41,span=20,heads=4,dim=32,layers=2,rank=16)
    m.eval()
    x=torch.randint(0,41,(4,17));y=torch.randint_like(x,0,41)
    parts=m.predict(x)
    p=m.distribution(parts,x)
    assert torch.allclose(p.sum(-1),torch.ones_like(y,dtype=torch.float),atol=1.e-6)
    assert torch.allclose(p.gather(-1,y[...,None]).squeeze(-1),m.target(parts,x,y).exp(),atol=2e-6)
    for t in [1,7,12]:
        z=x[:,:t]
        assert torch.allclose(p[:,:t],m.distribution(m.predict(z),z),atol=1e-6)
    if getattr(m,'use_short',False):
        z=x.clone();z[:,:8]=(z[:,:8]+1)%41
        q=m.distribution(m.predict(z,['memory']),z)
        r=m.distribution(m.predict(x,['memory']),x)
        assert torch.allclose(q[:,-1],r[:,-1],atol=1e-6)
    m(x,y).mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
