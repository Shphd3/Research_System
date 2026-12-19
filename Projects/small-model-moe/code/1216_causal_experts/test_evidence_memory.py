"""Compare the evidence router against explicit per-position rules and the original full model."""
import torch
import pytest
from transfer import create
from work_budget import main_cost
BASE='risk_all_10_aligned_fair_top_plain_bal_'
HEAD='assoc_select_both_center_8_128_gridpast1'
KW=dict(vocab=116,dim=128,layers=2,heads=4,span=35,rank=64)


@pytest.mark.parametrize('rule',['posterior','residual','prior','only','stop','parent'])
@pytest.mark.parametrize('feature',['signed','direct','fixed','positive','dense'])
def test_innovation(rule,feature):
    torch.manual_seed(193)
    parent=create(arm=BASE+HEAD,**KW).eval()
    W=128 if feature=='direct' else 256
    torch.manual_seed(193)
    model=create(arm=BASE+f'evidence_{rule}_{feature}_err_{W}_32_100_100_'+HEAD,**KW).eval()
    for k,v in parent.state_dict().items():
        torch.testing.assert_close(model.state_dict()[k],v,atol=0.,rtol=0.)
    x=torch.randint(0,116,(4,35))
    x[:,10:16]=x[:,:6]
    y=torch.randint(1,116,x.shape)
    pub,ref,p=parent.traces(x)
    u,old,info=model.traces(x,'evidence')
    torch.testing.assert_close(pub,u,atol=0.,rtol=0.)
    torch.testing.assert_close(ref,old,atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(info['keys'],p['keys'])
    pub,rev,d=model.traces(x)
    for k in ('D','r','u','queries'):torch.testing.assert_close(d[k],p[k],atol=0.,rtol=0.)
    ev=d['evidence']
    q=ev['prior']
    torch.testing.assert_close(q[:,0],q.new_full(q[:,0].shape,.125))
    torch.testing.assert_close(q[:,1:],d['queries'][:,:-1])
    if feature in ('signed','fixed','positive'):
        assert ev['features'].count_nonzero(-1).max()<=32
    prev=pub[0][:,:-1].exp()
    base=model.study_u[x]
    e=torch.cat([base[:,:1],base[:,1:]-prev@model.study_u],1)
    if feature=='direct':
        torch.testing.assert_close(ev['features'],25*e)
    else:
        z=25*e@model.evidence_basis.T
        if feature=='positive':z=z.relu()
        if feature!='dense':
            ranks=z.abs().argsort(-1,descending=True).argsort(-1)
            z=torch.where(ranks<32,z,0.)
            z=z*(((25*e).square().mean(-1,True)+1.e-8)/(z.square().mean(-1,True)+1.e-8)).sqrt()
        torch.testing.assert_close(ev['features'],z,atol=1.e-5,rtol=1.e-5)
    evidence=ev['features']@model.evidence_proj.T
    keys=(q.log()+evidence).softmax(-1)
    torch.testing.assert_close(ev['post'],keys)
    expected=dict(residual=(keys-q)*8,prior=q*8,only=8*evidence.softmax(-1),parent=p['keys']).get(rule,8*keys)
    torch.testing.assert_close(d['keys'],expected,atol=1.e-5,rtol=1.e-5)
    for n in (1,11,24):
        w,r,t=model.traces(x[:,:n])
        torch.testing.assert_close(r[0],rev[0][:,:n],atol=5.e-5,rtol=1.e-5)
        torch.testing.assert_close(t['keys'],d['keys'][:,:n],atol=4.e-5,rtol=1.e-5)
    independent=model.predict(x,'uniformprior')
    if rule in ('posterior','residual','stop','prior'):
        assert not torch.equal(independent[0],rev[0])
    loss=-model.target(rev,x,y).mean()
    loss.backward()
    for name,p in model.named_parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all(),name
    if rule not in ('prior','parent'):
        assert model.evidence_proj.grad.abs().max()>0.
    if feature=='fixed':assert model.evidence_basis.grad is None


def test_budget():
    arms=[dict(KW,arm=BASE+s+HEAD) for s in ('','evidence_posterior_signed_err_256_32_100_100_',
            'evidence_residual_signed_err_256_32_100_100_','evidence_posterior_dense_err_256_32_100_100_')]
    rows=[main_cost(arm)[0] for arm in arms]
    assert rows[1]['total']==rows[2]['total']==rows[3]['total']==rows[0]['total']+(128+8)*256
    assert rows[1]['active_train_mac']==rows[2]['active_train_mac']==rows[3]['active_train_mac']

