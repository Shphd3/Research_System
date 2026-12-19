"""Shared prefix state, conditional operators and the two pretrained-model-free limiting cases."""
import pytest
import torch
from transfer import create


def model(key):
    torch.manual_seed(716)
    return create('risk_all_10_aligned_fair_top_plain_bal_'+key,
        dim=64,vocab=102,span=35,layers=2,heads=4,rank=32).eval()


@pytest.mark.parametrize('gate',['dynamic','global','fixed','eventonly','contextonly'])
@pytest.mark.parametrize('style',['query','uniform','context','local'])
@pytest.mark.parametrize('mode,content',[('sphere','exp_event'),('temp','lift_adaptive')])
def test_combined_memory(gate,style,mode,content):
    base=f'contrast_{mode}_100_25_{content}_4_32_gridpast1'
    ref=model(base)
    m=model('combined_center_'+gate+'_50_'+style+'_'+base)
    for k,p in ref.state_dict().items():assert torch.equal(p,m.state_dict()[k])
    x=torch.randint(1,102,(3,35))
    x[:,12:18]=x[:,4:10];y=x.roll(-1,1)
    init,a,diag=m.traces(x)
    assert diag['u'].shape==(3,35,5,32) and diag['r'].shape==(3,35,5)
    lp=m.target(a,x,y)
    p=m.distribution(a,x)
    torch.testing.assert_close(p.gather(-1,y[...,None]).squeeze(-1),lp.exp(),atol=2.e-6,rtol=1.e-5)
    (-lp.mean()).backward()
    for k,v in m.named_parameters():
        if v.requires_grad:assert v.grad is not None and torch.isfinite(v.grad).all(),k
    with torch.no_grad():
        x2=x.clone();x2[:,11:]=1+(x2[:,11:]+3)%100
        for off in [(),('plainwrite',),('equalwrite',),('extras',),('rollgate',)]:
            a=m.predict(x,off);q=m.distribution(a,x)
            u=m.distribution(m.predict(x2,off),x2)
            torch.testing.assert_close(u[:,:11],q[:,:11],atol=2.e-6,rtol=2.e-5)
        if style=='query' and gate!='contextonly':
            expected=ref.distribution(ref.predict(x),x)
            actual=m.distribution(m.predict(x,{'eventonly'}),x)
            torch.testing.assert_close(actual,expected,rtol=1.e-5,atol=1.e-6)
        assert torch.isfinite(m.predict(x[:,:1])[0]).all()

