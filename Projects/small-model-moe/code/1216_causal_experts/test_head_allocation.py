"""Test that allocation leaves the parent initialization intact and runs after the copied mixture."""
import pytest
import torch
from transfer import create

@pytest.mark.parametrize('head',['dense','gridpast1','assoc_select_both_center_8_32_gridpast1',
 'study_select_1_32_gridpast1','operator_gated_both_unit_4_32_gridpast1'])
@pytest.mark.parametrize('mode',['hold','learn','stats','bias','hidden','stop'])
def test_parent(head,mode):
    def build(name):
        torch.manual_seed(312)
        return create('aligned_fair_top_plain_bal_'+name,vocab=67,dim=64,span=17,
                      heads=4,layers=4,rank=32).eval()
    initial=build(head)
    m=build('allocation_'+mode+'_100_'+head)
    for k,v in initial.state_dict().items():assert torch.equal(v,m.state_dict()[k]),k
    x=torch.randint(67,(4,17));x[:,9:16]=x[:,:7]
    y=torch.roll(x,-1,1)
    q=initial.predict(x)
    s=m.predict(x,disable={'allocation'})
    for a,b in zip(q,s):
        if a is not None:assert torch.equal(a,b)
    base=m.distribution(q,x)
    parts=m.predict(x)
    actual=m.distribution(parts,x)
    assert torch.allclose(actual.sum(-1),torch.ones_like(x,dtype=actual.dtype),atol=3.e-6)
    if mode in ('bias','stats','hidden'):torch.testing.assert_close(actual,base,atol=2.e-6,rtol=2.e-5)
    if mode in ('hold','stop') and hasattr(initial,'traces'):
        public=initial.distribution(initial.traces(x)[0],x)
        fresh=torch.nn.functional.one_hot(x,67).cumsum(dim=1)==0
        torch.testing.assert_close((fresh*public).sum(-1),(fresh*actual).sum(-1),atol=2.e-6,rtol=2.e-5)
    if 'gridpast' in head:
        assert parts[2].shape[-1]==x.shape[-1]
    control=x.clone()
    control[:,8:]=(control[:,8:]+33)%67
    torch.testing.assert_close(actual[:,:8],m.distribution(m.predict(control),control)[:,:8])
    nll=m.target(parts,x,y)
    torch.testing.assert_close(nll.exp(),actual.gather(-1,y[...,None]).squeeze(-1),atol=1.e-6,rtol=1.e-5)
    (-nll.mean()).backward()
    for k,p in m.named_parameters():
        if p.requires_grad:assert p.grad is not None and p.grad.isfinite().all(),k

