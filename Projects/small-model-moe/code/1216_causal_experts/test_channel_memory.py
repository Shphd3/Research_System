"""Regression: mixed per-channel reads agree with the original when the channels coincide."""
import torch
import pytest
from transfer import create
from work_budget import main_cost

BASE='risk_all_10_aligned_fair_top_plain_bal_'
HEAD='assoc_select_both_center_8_128_gridpast1'
KW=dict(vocab=116,dim=128,layers=2,heads=4,span=35,rank=64)


def initialize(mode,g=8,a=100,k=0):
    torch.manual_seed(1634)
    origin=create(arm=BASE+HEAD,**KW)
    torch.manual_seed(1634)
    alt=create(arm=f'{BASE}channel_{mode}_{g}_{a}_{k}_'+HEAD,**KW)
    torch.testing.assert_close(origin.state_dict(),alt.state_dict(),atol=0.,rtol=0.)
    return origin,alt


@pytest.mark.parametrize('mode,k',[('base',0),('joint',0),('local',0),('position',0),
                                   ('joint',2),('position',2),('mean',0),('mean',2)])
def test_counterfactual(mode,k):
    base,model=initialize(mode,k=k)
    # Bias balancing mutates the next batch in train mode. Keep controls at identical weights.
    base.eval()
    model.eval()
    x=torch.randint(0,116,(8,35))
    x[:,11:19]=x[:,:8]
    y=torch.randint(0,116,x.shape)
    common,standard,initial=base.traces(x)
    pub,read,info=model.traces(x)
    q=info['queries']
    torch.testing.assert_close(common,pub,atol=0.,rtol=0.)
    for key in ['u','r','D','values','keys']:
        torch.testing.assert_close(info[key],initial[key],atol=0.,rtol=0.)
    torch.testing.assert_close(info['global_q'],initial['queries'],atol=1.e-6,rtol=1.e-6)
    assert q.shape==(8,35,8,8) and (info['selected'].sum(-1)==(k or 8)).all()
    assert (q>=0).all()
    assert torch.allclose(q.sum(-1),torch.ones_like(q[...,0]))
    restored=model.predict(x,disable='globalread')
    torch.testing.assert_close(restored,standard,atol=3.e-6,rtol=1.e-5)
    expected=torch.cat([(q[:,:,g,:,None]*info['values'][...,g*16:(g+1)*16]).sum(2)
                       for g in range(8)],-1)
    z=info['r']*(info['u']+model.assoc_beta*expected)
    torch.testing.assert_close(z,info['delta'])
    if mode=='base':torch.testing.assert_close(read,restored,atol=0.,rtol=0.)
    if mode in ('mean','base'):
        torch.testing.assert_close(model.predict(x,disable='rollchannels'),read,atol=0.,rtol=0.)
    else:assert (model.predict(x,disable='rollchannels')[0]-read[0]).abs().max()>1.e-5
    for length in [1,7,16,28,34]:
        short=model.predict(x[:,:length])
        torch.testing.assert_close(short[0],read[0][:,:length],atol=2.e-5,rtol=1.e-5)
    loss=-model.target(read,x,y).mean()
    loss.backward()
    for n,p in model.named_parameters():assert p.grad is not None and p.grad.isfinite().all(),n
    assert model.assoc_qnet.weight.grad.abs().mean()>0.
    assert model.assoc_b.grad.abs().mean()>0.


def test_budget():
    for size in (KW,dict(vocab=8192,dim=256,layers=4,rank=128,heads=4,span=256)):
        rows=[]
        for kind in ('','channel_joint_8_100_0_','channel_position_8_100_2_',
                     'channel_base_8_100_0_','channel_mean_8_100_0_'):
            z,_=main_cost(dict(arm=BASE+kind+HEAD,**size))
            print('count',kind or 'native',*[z[t] for t in ['total','active_mac','active_train_mac','masked_train_mac']])
            rows.append(z)
        assert len({z['total'] for z in rows})==1
        for z in rows[1:]:
            assert abs(z['active_train_mac']/rows[0]['active_train_mac']-1.)<.003


def test_balance_is_updated_afterward():
    import copy
    _,m=initialize('joint')
    orig=copy.deepcopy(m.state_dict())
    x=torch.randint(0,116,(8,35))
    pred=m.train().predict(x)
    assert not torch.equal(m.intra_bias,orig['intra_bias'])
    m.load_state_dict(orig)
    z=x.clone()
    z[:,13:]=(z[:,13:]+1)%116
    test=m.predict(z)
    torch.testing.assert_close(pred[0][:,:13],test[0][:,:13],atol=0,rtol=0)
    m.load_state_dict(orig)
    before=m.eval().predict(x)
    assert torch.equal(m.intra_bias,orig['intra_bias'])
    torch.testing.assert_close(before,pred,atol=0,rtol=0)

