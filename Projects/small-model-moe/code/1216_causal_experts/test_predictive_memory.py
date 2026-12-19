"""Test against autograd of a real vocabulary/pointer log likelihood at zero residual strength."""
import pytest
import torch
from transfer import create


def init(mode='aligned',keep=8,norm='energy',write='select'):
    torch.manual_seed(2537)
    return create(f'risk_all_10_aligned_fair_top_plain_bal_predictive_{mode}_{norm}_96_{keep}_{write}_32_gridpast1',
                  dim=64,span=17,vocab=81,layers=4,heads=4,rank=32)


@pytest.mark.parametrize('write',['select','post'])
@pytest.mark.parametrize('keep',[0,8,32])
def test_loglikelihood_credit(keep,write):
    m=init(keep=keep,write=write).eval()
    x=torch.randint(81,(4,17));x[:,4:7]=x[:,1:4]
    common,parts,d=m.traces(x)
    lp,gate,addr=common
    p=d['predictive']
    # One distinct scalar per (position, expert). Here we test the derivative at zero,
    # before the memory RMS and before the learnable read gain.
    theta=torch.zeros_like(p['read'],requires_grad=True)
    revision=((theta*p['read'])@p['basis'])@m.study_u.T
    altered=(lp+revision).log_softmax(-1),gate,addr
    lg=m.target(altered,x,x.roll(-1,1))
    credit=torch.autograd.grad(lg[:,:-1].sum(),theta)[0][:,:-1]
    if write=='select':credit=credit*d['strength']
    torch.testing.assert_close(p['credit'][:,1:],credit,atol=2.e-6,rtol=1.e-4)
    assert p['credit'][:,0].count_nonzero()==0
    assert any((d['gamma']<.99).flatten())
    assert p['read'].shape==(4,17,96)
    assert torch.all((p['read']!=0).sum(-1)==(keep or 96))


@pytest.mark.parametrize('mode',['aligned','roll','flat','current','lag2','uniform','shuffle','fixed'])
@pytest.mark.parametrize('norm',['raw','energy','center'])
def test_intervene(mode,norm):
    m=init(mode=mode,norm=norm).eval()
    x=torch.randint(81,(4,17));x[:,5:11]=x[:,:6]
    public,rev,d=m.traces(x)
    edit=m.revise(d['u'],d['r'],d['queries'],d['values'])
    replay=(public[0]+edit@m.study_u.T).log_softmax(-1)
    torch.testing.assert_close(rev[0],replay,rtol=1.e-5,atol=2.e-6)
    z=x.clone();z[:,8:]=(z[:,8:]+11)%81
    a=m.distribution(rev,x)
    b=m.distribution(m.predict(z),z)
    torch.testing.assert_close(a[:,:8],b[:,:8])
    torch.testing.assert_close(a.sum(-1),torch.ones_like(x,dtype=torch.float32),rtol=2.e-6,atol=2.e-6)
    torch.manual_seed(2537)
    one=create('risk_all_10_aligned_fair_top_plain_bal_study_select_1_32_gridpast1',
                  dim=64,span=17,vocab=81,layers=4,heads=4,rank=32).eval()
    for name,t in one.state_dict().items():
        assert torch.equal(t,m.state_dict()[name]),name
    for u,v in zip(one.predict(x),m.predict(x,'nofeature')):assert torch.equal(u,v)
    loss=-m.target(rev,x,x.roll(-1,1)).mean()
    loss.backward()
    for k,t in m.named_parameters():
        if t.requires_grad:assert t.grad is not None and t.grad.isfinite().all(),k



def test_no_optimizer_drift():
    from train import init_model
    arch=dict(arm='risk_all_10_aligned_fair_top_plain_bal_predictive_fixed_energy_96_8_select_32_gridpast1',
              dim=64,span=17,vocab=81,layers=4,heads=4,rank=32)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not torch.cuda.is_available() and torch.__version__.startswith('2.3'):
        pytest.skip('PyTorch 2.3 fused AdamW requires CUDA')
    m,o=init_model(dict(seed=5601,arch=arch,weight_decay=.1,lr=.002,betas=(.9,.95)),device)
    z=m.predictive.encoder.weight.detach().clone()
    basis=m.predictive.basis.detach().clone()
    for _ in range(2):
        x=torch.randint(81,(4,17),device=device)
        o.zero_grad(set_to_none=True)
        (-m.target(m.predict(x),x,x.roll(-1,1)).mean()).backward()
        o.step()
        assert torch.equal(z,m.predictive.encoder.weight)
        assert not torch.equal(basis,m.predictive.basis)

