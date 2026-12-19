"""Validate nested controls without outcome labels."""
import torch,pytest
from transfer import create
KW=dict(dim=64,layers=2,heads=4,vocab=102,span=35,rank=32)
@pytest.mark.parametrize('fn',['average','nonlinear'])
@pytest.mark.parametrize('prefix',['','aligned_grouped_4_top_plain_bal_soft_','aligned_fair_top_plain_bal_'])
def test_onefn(fn,prefix):
    def make(head):
        torch.manual_seed(13)
        return create('risk_all_10_'+prefix+head,**KW).eval()
    base=make('innov_lift_err_0_4_16_gridpast1')
    cmp=make('onefn_'+fn+'_lift_err_0_4_16_gridpast1')
    plain=make(fn+'_gated_both_unit_4_16_gridpast1')
    x=torch.randint(0,102,(4,34))
    assert all(torch.equal(base.state_dict()[k],v)for k,v in cmp.state_dict().items() if k!='operator_a')
    assert sum(t.numel()for t in base.parameters())==sum(t.numel()for t in cmp.parameters())
    b,h,d=base.traces(x)
    b2,actual,z=cmp.traces(x)
    torch.testing.assert_close(d['weight'],z['weight'])
    torch.testing.assert_close(d['u'],z['u'])
    torch.testing.assert_close(cmp.predict(x,'nosig')[0],plain.predict(x,'nosig')[0])
    torch.testing.assert_close(actual[0],cmp.predict(x,'flatgate')[0])
    if fn=='average':torch.testing.assert_close(actual[0],base.predict(x,'flatgate')[0])

