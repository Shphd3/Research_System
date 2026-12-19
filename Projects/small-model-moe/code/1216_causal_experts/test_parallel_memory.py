"""Verify independent branch contributions, causal prefixes and transplanted event queries."""
import torch
import pytest
from transfer import create
from work_budget import main_cost

BASE='risk_all_10_aligned_fair_top_plain_bal_'
HEAD='contrast_sphere_100_25_exp_event_4_128_gridpast1'
KW=dict(vocab=116,dim=128,layers=2,heads=4,span=35,rank=64)


def m(prefix):
    torch.manual_seed(83655)
    return create(arm=BASE+prefix+HEAD,**KW).eval()


@pytest.mark.parametrize('style',['full','compete','direct','uniform','slots','anchored','weak'])
@pytest.mark.parametrize('gate',['dynamic','global','fixed'])
def test_preserve_event(style,gate):
    base=m('')
    model=m(f'parallelmem_add_{style}_{gate}_10_8_')
    for k,v in base.state_dict().items():
        torch.testing.assert_close(model.state_dict()[k],v,atol=0.,rtol=0.)
    x=torch.randint(0,116,(5,35))
    x[:,5:13]=x[:,20:28]
    pub,ref,event=base.traces(x)
    p,r,tr=model.traces(x,'eventonly')
    torch.testing.assert_close(pub,p)
    torch.testing.assert_close(event['r'],tr['r'])
    torch.testing.assert_close(ref,r,atol=2.e-6,rtol=1.e-6)
    _,pred,info=model.traces(x)
    trace=info['combined']
    torch.testing.assert_close(event['u'],trace['event'])
    torch.testing.assert_close(trace['bc'],torch.full_like(trace['bc'],.1),atol=1e-6,rtol=1.e-6)
    if style=='uniform':
        torch.testing.assert_close(trace['ctxq'],torch.full_like(trace['ctxq'],.125))
    # Rebuild all logits using explicit weighted actions, no packed state.
    h=model.encode(x);z=model.lm_head(h)
    v=sum((event['u']@A)*event['r'][...,i+1:i+2] for i,A in enumerate(model.operator_a))
    g=model.shared_grouped
    dc=sum((trace['grouped'][...,i,:]@B)*trace['ctxq'][...,i:i+1] for i,B in enumerate(g.B))
    from_slots=dc*g.beta if style!='direct' else 0.
    direct=trace['u']*({'slots':0.,'anchored':.1}.get(style,1.))
    u=v*trace['ae']+(from_slots+direct)*trace['bc']
    reconstructed=(z+2.*(u@model.salient_u.T)).log_softmax(-1)
    torch.testing.assert_close(pred[0],reconstructed,atol=3.e-6,rtol=2.e-6)
    y=model.predict(x,'ctxuniform')
    if style in ('direct','uniform'):
        torch.testing.assert_close(y,pred)
    else:
        assert not torch.equal(y[0],pred[0])
    n=8
    prefix=model.predict(x[:,:n])
    torch.testing.assert_close(pred[0][:,:n],prefix[0],atol=1.e-5,rtol=1.e-5)
    for key in ('event','ctx','ctxq','ae','bc'):
        val=model.traces(x[:,:n])[2]['combined'][key]
        torch.testing.assert_close(trace[key][:,:n],val,atol=2.e-5,rtol=2.e-5)


@pytest.mark.parametrize('kind',['add','protect','joint','split','prev','context','event','separate'])
def test_gradients_and_replay(kind):
    model=m(f'parallelmem_{kind}_full_dynamic_10_8_')
    x=torch.randint(0,116,(4,35)); y=torch.randint(1,116,x.shape)
    common,pred,info=model.traces(x)
    z=model.lm_head(model.encode(x))
    lp=model.revise(z[:,33],info['u'][:,33],info['r'][:,33]).log_softmax(-1)
    torch.testing.assert_close(lp,pred[0][:,33],atol=5.e-6,rtol=1.e-5)
    _,rolled,changed=model.traces(x,'rollgate')
    torch.testing.assert_close(changed['u'],info['u'])
    if kind=='context':
        torch.testing.assert_close(rolled,pred)
    else:assert not torch.equal(rolled[0],pred[0])
    loss=-model.target(pred,x,y).mean()
    loss.backward()
    for key,p in model.named_parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all(),key
    nonzero=lambda p:p.grad is not None and p.grad.abs().max().item()>0.
    assert nonzero(model.salient_u)
    assert nonzero(model.shared_grouped.B)==(kind not in ('event','separate'))
    assert nonzero(model.shared_grouped.qnet.weight)==(kind not in ('event','separate'))
    assert nonzero(model.operator_a)==(kind!='context')
    assert nonzero(model.operator_both.weight)==(kind!='context')
    assert nonzero(model.shared_grouped.mix_gate.weight)==(kind!='event')


@pytest.mark.parametrize('bad',['add_full_fixed_0_4','bad_full_dynamic_3_4',
                                  'prev_odd_fixed_3_8','add_full_fixed_5_0'])
def test_invalid(bad):
    with pytest.raises(ValueError):
        m('parallelmem_'+bad+'_')

