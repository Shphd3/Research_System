import numpy as np
import torch
from sae_real import choose
from sae_nesting import conditional,matched,keys,change

def test_no_same_document():
    rng=np.random.default_rng(199)
    data=rng.integers(0,10,(44,12))
    g=keys(data,10)
    c=rng.random(g.shape)<.4;p=rng.random(g.shape)<.6
    idx=np.arange(len(g));matches=(g[:,None]==g[None,:])&(idx[:,None]//12!=idx[None,:]//12)
    ok=c&matches.any(1)
    q=conditional(g,c,p,12)
    assert q['eligible']==ok.sum()
    np.testing.assert_almost_equal(q['conditional_null'],(matches[ok]@p.astype(float)/matches[ok].sum(1)).mean())
    ix=matched(g,c,p,12,4201)
    assert len(ix)>5 and len(np.unique(ix//12))==2*len(ix)
    left,right=ix.T
    assert (p[ix]).all() and c[left].all() and not c[right].any()
    assert np.all(g[left]==g[right])

def test_training_split():
    counts=np.array([[900,300,75],[300,2200,70],[75,70,100]])
    six=choose(counts,np.array([400,306,100]),10000)
    assert len(six)==1 and six[0]['parent']==0 and six[0]['strict']

def test_causal_logit_edit():
    torch.manual_seed(39)
    z=torch.randn(40,139)
    y=torch.randint(139,(40,))
    U=torch.randn(139,6)
    v=torch.randn(40,6)
    gate=torch.rand(40)
    copy=torch.rand(40)**4
    truth=lambda score:score.softmax(-1)[torch.arange(len(y)),y]*gate
    prior=truth(z)
    resp=prior/(prior+copy)
    got=change(z.log_softmax(-1),resp,y,v,U)
    expected=(prior+copy).log()-(truth(z+v@U.T)+copy).log()
    torch.testing.assert_close(got.float(),expected,atol=8e-6,rtol=4e-6)

