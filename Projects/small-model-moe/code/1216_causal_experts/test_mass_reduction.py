"""Independent comparison for the optional CUDA path and scalar reference."""
import pytest
import torch

@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")
@pytest.mark.parametrize('width',[256,1024,4096,8192,16384])
@pytest.mark.parametrize('scale',[1.,12.,40.])
def test_parts(width,scale):
    from mass_reduction import PairReduction
    from novelty_mass import _masked_logsumexp
    torch.manual_seed(9318)
    x=(torch.randn(2,17,width,device='cuda')*scale).log_softmax(-1).requires_grad_()
    m=torch.rand_like(x)>.05
    m[:,0]=False;m[:,1]=True;m[:,2]=False;m[:,2,-1]=True
    fresh,old=PairReduction.apply(x,m)
    a,b=_masked_logsumexp(x,m),_masked_logsumexp(x,~m)
    w=torch.randn_like(a);s=torch.randn_like(b)
    torch.testing.assert_close(fresh,a,atol=1.e-5,rtol=1.e-6)
    torch.testing.assert_close(old,b,atol=1.e-5,rtol=1.e-6)
    expected=torch.autograd.grad((a,b),x,(w,s))[0]
    actual=torch.autograd.grad((fresh,old),x,(w,s))[0]
    torch.testing.assert_close(actual,expected,atol=2.e-5,rtol=5.e-5)
    assert torch.isfinite(actual).all()

