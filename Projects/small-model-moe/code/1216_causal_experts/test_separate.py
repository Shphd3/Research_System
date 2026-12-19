import pytest,torch
from transfer import create

@pytest.mark.parametrize('arm',['dual_4_map','dual_4_fact','dual_4_fact_hard','dual_4_vec','dual_4_fact_linear_full','dual_4_fact_lag9','dual_8_fact_early','dual_4_fact_learn','dual_4_fact_null16','dual_8_fact_null1_learn','dual_4_fact_info8','dual_4_fact_info2_learn','dual_4_fact_stable','dual_4_fact_twice','dual_4_fact_slope','dual_8_fact_free','dual_4_fact_avoid8','dual_5_fact_k26_avoid4_geo','dual_4_shared_k79_lag9'])
def test_disjoint(arm):
    torch.manual_seed(12)
    m=create(arm,vocab=41,span=20,heads=4,dim=32,layers=2,rank=16)
    x=torch.randint(0,41,(4,17));y=torch.randint_like(x,0,41)
    p=m.distribution(m.predict(x),x)
    assert torch.allclose(p.sum(-1),torch.ones_like(y,dtype=torch.float),atol=1e-6)
    for t in (1,6,9):
        z=x[:,:t]
        assert torch.allclose(p[:,:t],m.distribution(m.predict(z),z),atol=1e-6)
    final,public=m.components(x,y)
    for k,nll in enumerate((final,public)):
        m.zero_grad(set_to_none=True)
        nll.mean().backward(retain_graph=True)
        for name,w in m.named_parameters():
            is_public=name.startswith(('tok_emb','norm','blocks','lm_head'))
            assert (w.grad is not None)==(is_public==bool(k)),name
            if w.grad is not None:assert torch.isfinite(w.grad).all()

def test_disjoint_windows():
    torch.manual_seed(33)
    m=create('dual_4_fact_lag9',vocab=41,span=20,heads=4,dim=32,layers=2,rank=16)
    x=torch.randint(0,41,(3,17))
    early=x.clone();late=x.clone()
    early[:,:8]=(x[:,:8]+3)%41
    late[:,8:]=(x[:,8:]+1)%41
    def read(z):
        h=m.encode(z)
        return h[:,-1],m.route(z,h)[:,-1]
    h,g=read(x);h1,g1=read(early);h2,g2=read(late)
    assert torch.equal(h,h1) and not torch.equal(g,g1)
    assert torch.equal(g,g2) and not torch.equal(h,h2)

def test_rollout_causal_mask():
    torch.manual_seed(34)
    x=torch.randint(0,41,(2,15))
    m=create('dual_4_fact_avoid8',vocab=41,span=16,heads=4,dim=32,layers=2,rank=16)
    h,R=m.encode_flow(x)
    assert torch.equal(h,m.encode(x))
    assert R.shape==(2,15,15)
    assert R.triu(1).count_nonzero()==0 and R[:,-1,:6].count_nonzero()==0
    assert torch.allclose(R.sum(-1),torch.ones((2,15)),atol=1.e-6)
    assert not R.requires_grad
    assert torch.equal(m.route(x,h,flow=R),m.route(x,h))
    assert all(len(block.attn.qkv._forward_hooks)==0 for block in m.blocks)
    assert torch.allclose(m.route(x,h,disable=['coverage']),torch.logcumsumexp(m.scale*m.selector(x),1).softmax(-1))

