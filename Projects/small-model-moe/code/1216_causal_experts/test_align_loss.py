"""Compare the training signal to the exact loss gradient of a free operator."""
import torch
import pytest
from align_loss import signals,components,parse
from transfer import create


def model_and_data():
    torch.manual_seed(55)
    m=create('innov_exp_err_0_4_16_gridpast1',vocab=72,span=12,dim=32,heads=4,layers=2,rank=16)
    x=torch.randint(72,(9,12))
    y=x.roll(-1,1)
    return m,x,y


@pytest.mark.parametrize('common',[True,False])
def test_shared_gradient_block(common):
    m,x,y=model_and_data()
    parent,out,info=m.traces(x)
    v=parent if common else out
    u,e,w=signals(m,v,x,y,info,8,False)
    d=torch.zeros(8,8,requires_grad=True)
    mass=info['r'][...,1:].sum(-1,keepdim=True).detach()
    shift=2*mass*(u@d@m.salient_u[:,:8].T)
    objective=-m.target(((v[0]+shift).log_softmax(-1),*v[1:]),x,y).sum()
    grad=torch.autograd.grad(objective,d)[0]
    scale=w/(e.norm(dim=-1)*u.norm(dim=-1)).clamp_min(1e-30)
    expected=-2*torch.einsum('bt,btk,btr->kr',scale,u,e)
    torch.testing.assert_close(grad,expected,rtol=2e-5,atol=3e-6)
    assert not (u.requires_grad or e.requires_grad or w.requires_grad)
    assert torch.isfinite(w).all()


@pytest.mark.parametrize('mode',['cross','self','shuffle','state','error'])
def test_only_training_signal(mode):
    m,x,y=model_and_data()
    cfg=parse(f'matchup_{mode}_public_20_8_innov_exp_err_0_4_16_gridpast1')
    loss,guide=components(m,x,y,cfg)
    torch.testing.assert_close(loss,-m.target(m.predict(x),x,y))
    assert guide.ndim==0 and guide.requires_grad and torch.isfinite(guide)
    guide.backward()
    for a in [m.operator_a,m.salient_u,m.query_write_a]:
        assert a.grad is None or not a.grad.count_nonzero()
    assert m.query_q.grad.abs().sum()>1.e-9
    assert m.operator_both.weight.grad.abs().sum()>1.e-9
    assert m.salient_w.weight.grad.abs().max()<1e-6
    _,zero=components(m,x[:1],y[:1],cfg)
    assert zero==0


@pytest.mark.parametrize('bad',['wrong_public_20_8','cross_key_20_8','self_public_20_2','shuffle_final_-1_16'])
def test_no_unexpected_signals(bad):
    with pytest.raises(ValueError):parse('matchup_'+bad+'_innov_exp_err_0_4_16_gridpast1')

