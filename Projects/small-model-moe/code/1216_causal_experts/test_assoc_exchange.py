import numpy as np
import torch
from assoc_exchange import matched,directions,block_scores,summarize
from transfer import create


def test_blind_pairing():
    docs=np.random.default_rng(3).integers(0,9,(32,257))
    d=np.random.default_rng(4).integers(0,8,(32,256))
    u,v=matched(docs,d,'x',9,4)
    assert len(u)>4000
    docs[:,-1]=7
    assert all(np.array_equal(a,b) for a,b in zip((u,v),matched(docs,d,'x',9,4)))
    a,b=matched(docs,d,'xy',9,4)
    assert len(a)>200 and np.array_equal(docs[:,1:].ravel()[a],docs[:,1:].ravel()[b])


def test_norm():
    torch.manual_seed(1)
    U=torch.randn(71,32)
    u=torch.randn(100,32);v=torch.randn(100,8,32)
    q=torch.randn(100,8).softmax(-1)
    qd=q.roll(1,1)
    r=torch.ones(100,1);rd=r*1.3
    v[3]=0
    c=directions(U,u,r,q,v,.1,qd,rd)
    torch.testing.assert_close(c[0],u+.1*torch.einsum('be,bek->bk',q,v))
    torch.testing.assert_close(c[1],u+.1*torch.einsum('be,bek->bk',qd,v))
    torch.testing.assert_close(c[3],c[0]*1.3)
    torch.testing.assert_close(c[5],u)
    for i in (2,8,9):
        torch.testing.assert_close(((c[i]-u)@U.T).std(-1),((c[0]-u)@U.T).std(-1),rtol=3.e-5,atol=2.e-6)


def test_all_block():
    torch.manual_seed(32)
    m=create('risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_center_8_32_gridpast1',
             vocab=41,dim=64,span=256,heads=4,layers=2,rank=32).eval()
    docs=np.random.default_rng(217).integers(0,41,(32,257))
    table=block_scores(m,docs,0,np.arange(41)%5,True)
    for task in ['x','xy']:
        v=table[task+'_loss']
        assert len(v)>40 and np.isfinite(v).all()
        np.testing.assert_allclose(v[:,0],v[:,1],atol=1.e-5,rtol=1.e-5)
    val=summarize(table,dict(a=0,b=1))
    assert val['xy_a'][:,0].sum()==val['xy_b'][:,0].sum()
    for key in ('x_all','xy_all'):
        assert val[key][0,1]*2==val[key][0,0]
        assert np.sum(val[key][1:])==0

