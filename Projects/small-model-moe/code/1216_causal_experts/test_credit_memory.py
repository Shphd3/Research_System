"""Causality and first- versus second-pass credit, checked against stock Associative per prefix."""
import pytest
import torch
from associative import Associative
from credit_memory import CreditedMemory

KW=dict(vocab=43,dim=32,layers=2,heads=4,span=16,rank=16)


def models(src='post', mode='gain', pool='center', strength=50,device='cpu'):
    tag=f'assoc_select_both_{pool}_4_16_gridpast1'
    torch.manual_seed(241)
    base=Associative(tag,**KW).to(device)
    cand=CreditedMemory(f'credit_{src}_{mode}_{strength}_'+tag,**KW).to(device)
    cand.load_state_dict(base.state_dict(),strict=True)
    x=torch.randint(0,12,(3,16),device=device)
    x[1,1:6]=4
    return base,cand,x


@pytest.mark.parametrize('pool',['center','raw'])
@pytest.mark.parametrize('src',['post','prior','unscaled','observed'])
def test_reproduced_on_prefix(pool,src):
    base,cand,x=models(src,'gain',pool)
    _,pred,d=cand.traces(x)
    _,orig,first=base.traces(x)
    assert not d['credit'][:,0].any()
    assert not d['credit'].requires_grad and d['keys'].requires_grad
    torch.testing.assert_close(first['queries'],d['queries'])
    torch.testing.assert_close(first['D'],d['D'])
    torch.testing.assert_close(orig[0],cand.predict(x,disable='nocredit')[0],atol=0.,rtol=0.)
    moved=0
    for t in range(x.shape[1]):
        short=x[:,:t+1]
        _,z,f=cand.traces(short)
        for k in ['credit','queries','keys','values','D','u']:
            torch.testing.assert_close(f[k],d[k][:,:t+1],atol=1.5e-4,rtol=5.e-5)
        torch.testing.assert_close(z[0],pred[0][:,:t+1],atol=2.e-5,rtol=1.e-5)
        if t==0:continue
        common,y,ref=base.traces(x[:,:t])
        pp=common if src=='unscaled' else y
        _,post,_=base.target(pp,x[:,:t],x[:,1:t+1],details=True)
        v=ref['values'][:,-1]
        q=ref['queries'][:,-1]
        U=base.study_u.float()
        gt=U[x[:,t]]
        e=post[:,-1,:1]*(gt-pp[0][:,-1].exp()@U)
        if src=='prior':e=first['D'][:,t]
        if src=='observed':e=gt
        dr=(e[:,None]*(v-(v*q[...,None]).sum(1,keepdim=True))).sum(-1)
        dr=dr*ref['r'][:,-1]*base.assoc_beta
        dr=dr-dr.mean(-1,keepdim=True)
        credit=(dr/(.0001+dr.square().mean(-1,keepdim=True)).sqrt()).clamp(-3,3)
        w=4*(first['keys'][:,t].log()+.5*credit).softmax(-1)
        torch.testing.assert_close(credit,d['credit'][:,t],rtol=3.e-4,atol=3.e-4)
        torch.testing.assert_close(w,d['keys'][:,t],rtol=5.e-4,atol=5.e-4)
        moved+=int((w-first['keys'][:,t]).abs().max()>.001)
    assert moved>=12
    (-base.target(pred,x,x.roll(-1,1))).mean().backward()
    for name,p in cand.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name


@pytest.mark.parametrize('treatment',['grad','share','roll','gain','oppose','none'])
@pytest.mark.parametrize('strength',[0,25])
def test_all_logits_and_identical_input(treatment,strength):
    base,cand,x=models(mode=treatment,strength=strength)
    y=cand.predict(x)
    expected=base.predict(x)
    if not strength or treatment=='none':
        torch.testing.assert_close(y,expected,atol=0,rtol=0)
    future=x.clone()
    future[:,10:]+=8
    alt=cand.predict(future)
    torch.testing.assert_close(y[0][:,:10],alt[0][:,:10],atol=0,rtol=0)
    assert torch.allclose(cand.distribution(y,x).sum(-1),torch.ones_like(x).float())
    if strength and treatment!='none':assert (y[0]-expected[0]).abs().max()>.00001

