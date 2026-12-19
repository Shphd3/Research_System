import torch
import pytest
from transfer import create
from work_budget import main_cost

def cfg(mode):
    return dict(arm=mode+'_gated_both_unit_4_32_gridpast1',dim=48,layers=2,heads=4,span=12,vocab=127,rank=16)

@pytest.mark.parametrize("mode",['average','nonlinear'])
def test_mapping_invariant(mode):
    torch.manual_seed(721)
    original=create(**cfg('operator')).eval()
    torch.manual_seed(721)
    m=create(**cfg(mode)).eval()
    for k,v in m.named_parameters():
        if mode=='nonlinear' and k=='operator_a':continue
        torch.testing.assert_close(v,original.get_parameter(k),rtol=0,atol=0)
    x=torch.randint(0,127,(2,12))
    common,revised,diag=m.traces(x)
    if mode=='average':torch.testing.assert_close(revised[0],original.predict(x,('flatgate',))[0])
    torch.testing.assert_close(revised[0],m.predict(x,('rollgate',))[0],atol=1e-6,rtol=1e-6)
    z=common[0];u=diag['u'];r=diag['r']
    left=m.revise(z,u,r)
    other=(r[...,1:].sum(-1,keepdim=True)*torch.randn_like(r[...,1:]).softmax(-1))
    right=m.revise(z,u,torch.cat((r[...,:1],other),-1))
    torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
    loss=-m.target(revised,x,x.roll(-1,1)).mean()
    loss.backward()
    assert (m.operator_a.grad.abs().sum((1,2))>0).all()
    costs=[main_cost(cfg(t))[0] for t in ('operator',mode)]
    for k in ('total','active','masked_mac','masked_train_mac'):
        assert costs[0][k]==costs[1][k]


@pytest.mark.parametrize('mode',['average','nonlinear'])
def test_control_not_valid_for_training_counterfactuals(mode):
    import coach
    with pytest.raises(TypeError):
        coach._validate_operator_model(create(**cfg(mode)))
