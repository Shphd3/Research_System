"""Exercise the data boundary, likelihood and deployment transform with fresh miniature arrays."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
from panels import CODES,public_codes
from prefix import B4,calibrate,make,learn_inputs,as_float
from prefix_data import make as panel
from learn import route_loss
from history import prediction_loss,A6,make as history_model


def test_unseen_disjoint_and_no_rule_columns():
    a=panel(1012,'rewire')
    b=panel(1012,'random_key')
    assert set(a['train'])=={'j','h','y'}
    for col in ('j','y'):
        assert np.array_equal(a['train'][col],b['train'][col])
    tr,te=a['train'],a['test']
    assert len(set(map(bytes,tr['h'])))==4096
    assert set(map(bytes,tr['h'])).isdisjoint(map(bytes,te['h']))
    assert set(te['hold']).isdisjoint(tr['j'][te['train_g']>0,0])
    assert ((te['h']!=te['swap']).sum(1)==1).all()


def test_public_vote_excludes_the_row():
    r=np.random.default_rng(221)
    j=np.tile(np.arange(4),(29,1))
    y=r.integers(0,3,j.shape)
    _,votes=public_codes(j,y)
    for i in range(len(j)):
        assert np.array_equal(votes[i],[np.bincount(np.delete(y[:,c],i)).argmax() for c in range(4)])


def test_center_uses_training_only_and_is_affine():
    tr=panel(32,'rewire')['train']
    _,loo=public_codes(tr['j'],tr['y'])
    h,x,y=map(as_float,[tr['h'],CODES[loo],CODES[tr['y']]])
    cfg=learn_inputs(calibrate(dict(B4['strong'],features='center'),loo,tr['y']),h,x,y)
    m=make(cfg)
    a=m.router.head
    b=a.bias.clone()
    b[0]+=cfg['bias']
    b[1:]-=a.weight[1:]@a.center
    assert torch.allclose(a(h),h@a.weight.T+b,atol=1e-6)


def test_mixture_gradient_equals_prior_minus_posterior():
    torch.manual_seed(4)
    h=torch.randn(17,16)
    q=torch.randn(17,1,8).sign()
    y=torch.randn_like(q).sign()
    m=make(dict(B4['strong'],bias=5.5))
    z=m.router.head(h).detach().requires_grad_()
    p=z[:,:1].sigmoid()
    prior=torch.cat([p,(1-p)*z[:,1:].softmax(1)],1)
    logits=m.logits(q)
    loss=route_loss(logits,y,prior.log()).sum()
    grad,=torch.autograd.grad(loss,z)
    with torch.no_grad():
        ll=(logits[:,0]*y).sigmoid().prod(-1)
        post=prior*ll
        post=post/post.sum(1,keepdim=True)
        assert torch.allclose(grad[:,:1],prior[:,:1]-post[:,:1],atol=3e-6)
        assert torch.allclose(grad[:,1:],post[:,1:].sum(1,keepdim=True)*z[:,1:].softmax(1)-post[:,1:],atol=3e-6)


def test_history_pair_marginalization():
    torch.manual_seed(28)
    x=torch.randn(6,4,8).sign()
    y=torch.randn_like(x).sign()
    m=history_model(A6['resid'])
    actual=prediction_loss(m,A6['resid'],x,y,1)
    for src,dst in (([0,1],[2,3]),([2,3],[0,1])):
        p=m.router(x[:,src],y[:,src]).exp()
        ll=(m.logits(x[:,dst])*y[:,dst,None,:]).sigmoid().prod(-1).prod(1)
        assert torch.allclose(actual[:,dst[0]],-(p*ll).sum(-1).log()/2,atol=1e-5)

