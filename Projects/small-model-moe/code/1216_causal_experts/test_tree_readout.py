"""Independent checks of the parent/child coefficients and their use in a full predictor."""
import math

import pytest
import torch

from transfer import create


def make(head, front=''):
    torch.manual_seed(562)
    return create('risk_all_10_'+front+head, vocab=116, dim=128, heads=4, rank=64, layers=2, span=35)


def sample():
    return torch.randint(1,116,(7,35), generator=torch.Generator().manual_seed(2024))


@pytest.mark.parametrize('prefix', ['', 'aligned_fair_top_plain_bal_', 'aligned_grouped_32_top_plain_bal_soft_'])
def test_identical_reader_features(prefix):
    x = sample()
    baseline = make('innov_exp_event_0_4_128_gridpast1',prefix).eval()
    m = make('refiner_tree_open_both_100_150_exp_event_128_gridpast1',prefix).eval()
    assert set(m.state_dict())==set(baseline.state_dict())
    for key, v in m.state_dict().items():
        torch.testing.assert_close(v,baseline.state_dict()[key],rtol=0,atol=0)
    with torch.no_grad():
        basic, _, t0 = baseline.traces(x)
        common, pred, t = m.traces(x)
        h=m.encode(x)
        for v in ('weight','gamma','u','excess'):
            torch.testing.assert_close(t[v], t0[v], atol=0, rtol=0)
        raw=m.decisions(h,x,common[0])
        w=t0['r'][...,1:]
        torch.testing.assert_close(raw.softmax(-1),w/w.sum(-1,keepdim=True),atol=2.e-6,rtol=1.e-5)
        a,b,c,d=raw.unbind(-1)
        root=torch.sigmoid(a+b-c-d)
        left=torch.sigmoid(math.sqrt(2)*(a-b))
        right=torch.sigmoid(math.sqrt(2)*(c-d))
        q=torch.stack([root*left,root*(1-left),(1-root)*right,(1-root)*(1-right)],-1)
        power=w.sum(-1,keepdim=True)
        torch.testing.assert_close(t['r'][...,1:],power*(1.5*q-.125),atol=2.e-6,rtol=1.e-5)
        assert torch.equal(t['r'][...,:1],t0['r'][...,:1])
        _,_,off=m.traces(x,disable='nochild')
        ab=off['r'][...,1:]
        assert torch.equal(ab[...,0],ab[...,1]) and torch.equal(ab[...,2],ab[...,3])
        torch.testing.assert_close(ab[...,:2].sum(-1), t['r'][...,1:3].sum(-1))
        for s in (1,11,29):
            local=m.predict(x[:,:s])
            torch.testing.assert_close(pred[0][:,:s],local[0],atol=3.e-5,rtol=1.e-5)


@pytest.mark.parametrize('mode',['tree','flat','product','coupled','linear'])
@pytest.mark.parametrize('policy',['open','sure','learn','uncertain','coarse','half'])
def test_paths(mode,policy):
    m=make(f'refiner_{mode}_{policy}_both_100_150_exp_err_128_gridpast1')
    x=sample()
    common,pred,t=m.traces(x)
    q=t['r'][...,1:]; c=q.sum(-1)
    torch.testing.assert_close(c+t['r'][...,0],torch.ones_like(c))
    assert torch.isfinite(q).all()
    loss=-m.target(pred,x,x.roll(-1,1)).mean()
    loss.backward()
    for a in [m.query_q,m.query_k,m.operator_both.weight,m.operator_a,m.salient_u,m.query_write_a]:
        assert torch.isfinite(a.grad).all() and a.grad.norm()>0
    if policy=='coarse':
        assert torch.equal(m.operator_a.grad[0],m.operator_a.grad[1])
        assert torch.equal(m.operator_a.grad[2],m.operator_a.grad[3])


@pytest.mark.parametrize('feed',['both','low','local','state'])
def test_query_sources(feed):
    m=make(f'refiner_tree_sure_{feed}_100_150_exp_event_128_gridpast1')
    x=sample()
    loss=-m.target(m.predict(x),x,x.roll(-1,1)).mean()
    loss.backward()
    assert (m.query_q.grad.norm()==0)==(feed=='state')
    assert (m.operator_both.weight.grad.norm()==0)==(feed=='local')

