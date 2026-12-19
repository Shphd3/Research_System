import pytest,torch
from transfer import create

@pytest.mark.parametrize('opt',['temp50','temp100','temp200','keep3','keep20_soft','keep20_hint','keep100_hint','hint'])
def test_skip(opt):
    torch.manual_seed(52)
    m=create('switch_4_fact_avoid16_geo_'+opt,vocab=29,span=20,heads=4,dim=32,layers=2,rank=16)
    assert m.left.shape==(29,32)
    x=torch.randint(0,29,(3,19));y=torch.randint_like(x,0,29)
    raw,final=m.outputs(x)
    z=x.clone();z[:,9:]=(x[:,9:]+2)%29
    assert torch.equal(m.outputs(z)[1][:,:9],final[:,:9])
    losses=m.components(x,y)
    assert torch.allclose(m(x,y),losses[0],atol=1.e-6)
    h,f=m.encode_flow(x)
    g=m.route(x,h,flow=f)
    if m.temperature:
        assert len(losses)==2
        z=m.correct(raw,h,torch.zeros_like(g[...,1:]))
        assert torch.allclose(z,raw*(1.+m.temperature))
    if m.keep:
        assert len(losses)==3
        target=(-losses[1]).exp() if m.soft else (raw.argmax(-1)==y).float()
        assert torch.allclose(losses[2],torch.nn.functional.binary_cross_entropy(g[...,0],target,reduction='none'),atol=1.e-6)
    for j,v in enumerate(losses):
        m.zero_grad(set_to_none=True)
        v.mean().backward(retain_graph=True)
        for name,p in m.named_parameters():
            public=name.startswith(('tok_emb','norm','blocks','lm_head'))
            assert (p.grad is not None)==((j==1 and public) or (j==0 and not public) or (j==2 and name.startswith(('selector','skip_head')))),name
            if p.grad is not None:assert torch.isfinite(p.grad).all()

