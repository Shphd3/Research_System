import pytest
import torch

@pytest.mark.parametrize('policy',['gain','grad','oppose','roll'])
@pytest.mark.parametrize('precision',[torch.bfloat16,torch.float32,torch.float64])
def test_identical_predictors_are_neutral(policy,precision):
    from credit_pool import credit_assignment
    torch.manual_seed(21422)
    q=torch.randn(8,19,7,dtype=precision).softmax(-1)
    values=torch.randn(8,19,1,31,dtype=precision).expand(-1,-1,7,-1)
    err=torch.randn(8,19,31,dtype=precision)
    r=torch.rand(8,19,1,dtype=precision)
    beta=torch.tensor(.4,dtype=precision)
    k=torch.randn_like(q,requires_grad=True)
    w,c=credit_assignment(k,q,values,r,beta,err,policy,1.)
    assert not c.any()
    torch.testing.assert_close(w,7.*k.to(c.dtype).softmax(-1),atol=0.,rtol=0.)
    w[...,1].sum().backward()
    assert torch.isfinite(k.grad).all() and k.grad.abs().max()>0
    big=torch.randn_like(values)*1.e25
    w,c=credit_assignment(k,q,big,r*1.e25,beta*1.e25,err*1.e25,policy,1.)
    assert torch.isfinite(c).all() and torch.isfinite(w).all()


@pytest.mark.parametrize('steps',[0,1,2])
def test_short(steps):
    from credit_pool import credit_assignment,pool_writes
    k=torch.zeros(2,steps,2)
    err=torch.zeros(2,steps,3)
    v=torch.zeros(2,steps,2,3)
    w,c=credit_assignment(k,k.softmax(-1),v,k[:,:,:1],k.sum(),err,'gain',.1)
    assert w.shape==k.shape and not c.any()
    assert not pool_writes(w,err,'center').any()

