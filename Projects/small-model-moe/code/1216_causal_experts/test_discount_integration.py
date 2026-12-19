"""Cross-check the learned exact-match gate against the earlier independent algebra."""
import pytest
import torch

from transfer import create
from identity_credit import algebra, change, observation_credit


def build(head):
    torch.manual_seed(337)
    return create('risk_all_10_aligned_fair_top_plain_aux_'+head,vocab=69,dim=64,span=19,
                  rank=32,layers=4,heads=4).eval()


@pytest.mark.parametrize('head', ['assoc_select_both_center_8_32_gridpast1',
      'assoc_select_both_tied_8_32_gridpast1','study_select_1_32_gridpast1'])
@pytest.mark.parametrize('mode',['off','fixed','scalar','reader','writer','both','shifted','plain','detach'])
def test_vs_before(head,mode):
    m0, m = build(head), build('discount_'+mode+'_25_'+head)
    for k,v in m0.state_dict().items():
        assert torch.equal(v,m.state_dict()[k])
    x=torch.randint(0,69,(6,19))
    x[:,2:7]=7
    x[:,9:14]=x[:,:5]
    y=x.roll(-1,1)
    public,original,d=m0.traces(x)
    joint,rev,diag=m.traces(x)
    for p,q in zip(public,joint):
        assert torch.equal(p,q)
    for a,b in zip(original,m.predict(x,disable='nodiscount')):
        assert torch.equal(a,b)
    assert torch.equal(rev[1],original[1]) and torch.equal(rev[2],original[2])
    l,r,_=m.target(original,x,y,details=True)
    g,w=observation_credit(m0.study_u,x,d)
    if mode=='plain':
        w=w.cumsum(1)/torch.arange(1,w.shape[1]+1)
    credit,p,gy,_=algebra(x,y,original[0],w,g)
    delta=change(credit,p,gy,r[...,0],.25 if mode!='off' else 0.)
    loss=-m.target(rev,x,y)
    torch.testing.assert_close(loss+l,delta,rtol=1.e-5,atol=2.e-6)
    full=m.distribution(rev,x)
    torch.testing.assert_close(full.sum(-1),torch.ones_like(loss),rtol=2.e-6,atol=1.e-6)
    torch.testing.assert_close(full.gather(2,y.unsqueeze(-1)).squeeze(-1),(-loss).exp())
    alternate=x.clone()
    alternate[:,12:]=(alternate[:,12:]+41)%m.vocab
    torch.testing.assert_close(full[:,:12],m.distribution(m.predict(alternate),alternate)[:,:12])
    assert m.predict(x[:,:1])[0].shape==(6,1,69)
    loss.mean().backward()
    for k,p in m.named_parameters():
        if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),k
    if mode in ('reader','both','writer','shifted','detach'):
        with torch.no_grad():
            for p in m.discount.parameters():p.normal_(0.,.4)
        scores=m.predict(x)
        alt=m.predict(alternate)
        torch.testing.assert_close(scores[0][:,:12],alt[0][:,:12])
        fresh=torch.nn.functional.one_hot(x,69).cumsum(dim=1)==0
        diff=(scores[0]-original[0])[fresh]
        off=(scores[0]-original[0]).masked_fill(~fresh,-torch.inf).amax(-1)
        torch.testing.assert_close(diff,off[...,None].expand_as(fresh)[fresh],atol=3.e-6,rtol=1.e-5)


@pytest.mark.parametrize('head',['study_select_4_32_gridpast1','assoc_count_both_center_8_32_gridpast1',
                                'dense','gridpast1','wider1504'])
def test_disallowed(head):
    with pytest.raises(ValueError):build('discount_both_25_'+head)

