import torch
from cross import Cross

def test_age_and_value():
    torch.manual_seed(431)
    x=torch.randint(0,31,(4,23))
    cfg=dict(vocab=31,span=24,dim=48,heads=4,hidden=32,read_heads=4,source="mf",carrier="lexical",address="none",match_init="free",site="after")
    torch.manual_seed(617)
    ref=Cross(**cfg)
    expected=ref(x)["logits"]
    for more in [dict(shared_v=True),dict(age=dict(signal="coarse",kind="late")),dict(age=dict(signal="joint",kind="shift"))]:
        torch.manual_seed(617)
        m=Cross(**cfg,**more)
        if "age" in more:
            torch.testing.assert_close(m(x)["logits"],expected,atol=2.e-6,rtol=1.e-5)
            with torch.no_grad():
                m.age_mix.weight.normal_(0,.03)
        else:
            assert not torch.equal(m(x)["logits"],expected)
        a=m(x)["logits"]
        xx=x.clone()
        xx[:,13:]=(x[:,13:]+7)%31
        torch.testing.assert_close(a[:,:13],m(xx)["logits"][:,:13],atol=1.e-6,rtol=0.)
        a.square().mean().backward()
        for p in [m.fine_block.attn.v_proj.weight,m.dec_attn.v_proj.weight,m.dec_attn.q_proj.weight]:
            assert p.grad.norm()>0
        if "age" in more:
            assert m.age_mix.weight.grad.norm()>0

