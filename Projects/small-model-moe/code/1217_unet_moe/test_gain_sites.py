"""Check exact identity start, site isolation and causal suffix invariance."""
import pytest
import torch
from attach_gain import install
from cross import Cross


@pytest.mark.parametrize("site", ["q","v","both"])
def test_gain_site(site):
    torch.manual_seed(1502)
    m=Cross(vocab=23,dim=48,heads=4,span=20,window=8,depth=2,read_heads=4,
        experts=4,hidden=48,source="mf",carrier="lexical",site="after",
        balance="aux",route="flat",use="state",rule="soft",address="none",match_init="free")
    x=torch.randint(0,23,(5,20))
    before=m(x,trace=True)
    cfg=dict(context_gain=dict(width=24,k=3,source="coarse",site=site,rate=1.5),seed=1502,lr=.002,decay=.1)
    opt=torch.optim.AdamW([dict(params=list(m.parameters()),lr=torch.tensor(.001),scale=1.)])
    old=set(n for n,p in m.named_parameters())
    role=install(m,cfg,opt)
    assert len(opt.param_groups)==2 and opt.param_groups[1]['scale']==1.5
    now=m(x,trace=True)
    for key in ("q","k","v","read","attention","logits","aux"):
        assert torch.equal(before[key],now[key]),key
    assert set(n for n,p in m.named_parameters())-old=={"role_gain.up","role_gain.down"}
    assert torch.all(now['gain']==1) and (now['code']!=0).sum(-1).max()<=3
    now["logits"].square().mean().backward()
    assert role.down.grad.norm()>0
    with torch.no_grad():role.down.normal_(0,.06)
    mod=m(x,trace=True)
    assert torch.equal(mod['q'],now['q'])==(site=="v")
    assert torch.equal(mod['v'],now['v']) and torch.equal(mod['k'],now['k'])
    assert not torch.equal(mod['read'],now['read'])
    if site=="v":torch.testing.assert_close(mod["read"],now["read"]*mod["gain"])
    x[:,11:]=(x[:,11:]+2)%23
    assert torch.equal(mod["logits"][:,:11],m(x)["logits"][:,:11])

