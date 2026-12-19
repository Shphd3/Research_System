import pytest
import torch
from transfer import create


def build(head,style=''):
    torch.manual_seed(1281)
    return create('risk_all_10_'+style+head,vocab=116,dim=128,rank=64,heads=4,layers=2,span=35)


def data():
    return torch.randint(1,116,(5,35),generator=torch.Generator().manual_seed(1244))


@pytest.mark.parametrize('style',['','aligned_fair_top_plain_bal_','aligned_grouped_32_top_plain_bal_soft_'])
def test_existing_state(style):
    x=data()
    fit=build('fitmem_joint_soft_keep_100_select_both_8_128_gridpast1',style).eval()
    ref=build('assoc_select_both_center_8_128_gridpast1',style).eval()
    assert set(fit.state_dict())==set(ref.state_dict())
    for k,v in fit.state_dict().items():assert torch.equal(v,ref.state_dict()[k])
    with torch.no_grad():
        _,base,t=ref.traces(x)
        _,s,q=fit.traces(x,disable='nofit')
        _,z,m=fit.traces(x)
        for k in ('D','u','r','strength','gamma','keys'):
            assert torch.equal(q[k],m[k]) and torch.equal(t[k],m[k])
        torch.testing.assert_close(q['queries'],t['queries'],rtol=1.e-5,atol=2.e-6)
        torch.testing.assert_close(q['values'],t['values'],rtol=.0002,atol=8.e-5)
        torch.testing.assert_close(s[0],base[0],rtol=1.e-5,atol=2.e-6)
        assert (z[0]-base[0]).abs().max()>1.e-5
        torch.testing.assert_close((q['queries']-.125).norm(dim=-1),
            (m['queries']-.125).norm(dim=-1),rtol=1.e-5,atol=2.e-6)
        # Prefix equality covers both the data path and the fitted coefficients.
        for n in [1,7,19]:
            _,p,j=fit.traces(x[:,:n])
            torch.testing.assert_close(p[0],z[0][:,:n],atol=3.e-5,rtol=.0001)
            torch.testing.assert_close(j['queries'],m['queries'][:,:n],atol=1.e-5,rtol=.0002)


@pytest.mark.parametrize('mode',['joint','diag','plain','reverse','misaligned'])
@pytest.mark.parametrize('kind',['soft','rms','tanh','sparse'])
def test_gradients(mode,kind):
    x=data()
    model=build(f'fitmem_{mode}_{kind}_delta_100_select_both_8_128_gridpast1')
    _,parts,signals=model.traces(x)
    assert signals['queries'].shape==(5,35,8)
    assert signals['queries'].sum(-1).abs().max()<1.e-5
    loss=-model.target(parts,x,x.roll(-1,1)).mean()
    loss.backward()
    for t in [model.assoc_beta,model.assoc_b,model.assoc_knet.weight,model.assoc_qnet.weight,
              model.study_u,model.study_w.weight]:
        assert t.grad.norm()>0 and torch.isfinite(t.grad).all()
    model.eval()
    with torch.no_grad():
        for mode in ['equalread','equalwrite']:
            _,_,x0=model.traces(x,disable=mode)
            torch.testing.assert_close(x0['delta'],x0['u']*x0['r'],atol=1.e-6,rtol=1.e-5)

