"""Independent checks of the grouped FFN, decoder, bias buffers, and gradient paths."""
import torch
import pytest
from transfer import create
from sparse_dispatch import grouped_dispatch
from model import _swiglu_hidden_dim


def model(style,g,w,b='bal',h='dense'):
    torch.manual_seed(488)
    return create(f'risk_all_10_aligned_grouped_{g}_{style}_plain_{b}_soft_{h}',
                  dim=w,vocab=116,layers=2,heads=4,span=35,rank=w//2)


@pytest.mark.parametrize('g,w',[(32,128),(96,128),(32,256),(88,256),(176,256)])
@pytest.mark.parametrize('b',['bal','raw','aux'])
def test_matched(g,w,b):
    ref=model('top',g,w,b)
    m=model('mpsub100rescore',g,w,b)
    straight=model('mpdirect100rescore',g,w,b)
    assert m.state_dict().keys()==ref.state_dict().keys()
    for k,v in ref.state_dict().items():
        assert torch.equal(v,m.state_dict()[k])
    x=torch.randint(1,116,(2,7))
    ref.eval();m.eval();straight.eval()
    with torch.no_grad():
        torch.testing.assert_close(straight.predict(x)[0],ref.predict(x)[0],atol=1.e-5,rtol=1.e-5)
        y=m.predict(x)
        torch.testing.assert_close(y[0][:,:4],m.predict(x[:,:4])[0],atol=1.e-5,rtol=1.e-5)
    m.train();m.fair_watch=True
    lp=m.predict(x)
    assert (m.fair_aux is not None)==(b=='aux')
    loss=-m.target(lp,x,x.roll(-1,1)).mean()
    loss.backward()
    assert m.intra_routers[0].weight.grad.norm()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    record=m.fair_trace[0]
    assert (record['mask'].sum(-1)==2).all()
    assert int(m.intra_counts.sum())==x.numel()*g*2
    out=grouped_dispatch(m,m.blocks[1].ffn,record['x'],record['gate'],0,record['mask'])
    torch.testing.assert_close(out,record['out'],atol=3.e-6,rtol=2.e-5)
    assert _swiglu_hidden_dim(w)%(2*g)==0


@pytest.mark.parametrize('h',['assoc_select_both_center_8_128_gridpast1',
    'contrast_sphere_100_25_exp_event_4_128_gridpast1','study_post_4_128_gridpast1'])
def test_dense_head(h):
    x=torch.randint(1,116,(3,14))
    for style in ('mpdirect100raw','mpsub100raw','mpsub100rescore'):
        m=model(style,32,128,'bal',h)
        loss=-m.target(m.predict(x),x,x.roll(-1,1)).mean()
        loss.backward()
        assert m.intra_routers[0].weight.grad.norm()>0
        assert torch.isfinite(loss)

