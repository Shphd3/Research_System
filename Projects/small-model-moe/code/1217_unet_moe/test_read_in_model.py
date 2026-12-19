"""Control topology, active budget, matching gate scores and the position of the intervention."""
import torch
import pytest
import torch.nn.functional as F
from engine import build,fingerprint,canonical_q_fingerprint
from budget import calculate

def spec(**args):
    cfg=dict(vocab=97,dim=32,span=17,heads=4,experts=4,depth=3,balance='aux',
              engine='per_layer',first_window=4,hidden=32,rotary=True,rotary_layers='rrr',
              lexical=True,match='fg',coupling='stack',condition='g',last_phase='heads')
    return dict(cfg,**args)

def init(**args):
    torch.manual_seed(976)
    return build(spec(**args))

@pytest.mark.parametrize('which',['native','self','split','condition'])
def test_sources(which):
    base=init()
    m=init(content_path=which)
    assert fingerprint(m)==fingerprint(base)
    assert canonical_q_fingerprint(m)==canonical_q_fingerprint(base)
    q=spec(content_path=which)
    cfg=dict(task='natural',arch=q,label='read',seed=976,lb=.01)
    assert calculate(cfg)==calculate({**cfg,'arch':spec()})
    ids=torch.randint(0,97,(3,15))
    a=base(ids,trace=True)
    all_calls=[]
    handle=m.layers[-1].attn.o_proj.register_forward_hook(lambda _m,_i,out:all_calls.append(out))
    b=m(ids,trace=True)
    handle.remove()
    assert len(all_calls)==1
    for k in ['scores','weights','values','fine','context','aux','loads']:
        assert torch.equal(a[k],b[k])
    assert torch.equal(a['logits'],b['logits'])==(which=='native')
    short=m(ids[:,:8],trace=True)
    torch.testing.assert_close(b['logits'][:,:8],short['logits'],rtol=3.e-5,atol=3.e-6)
    l=m.layers[-1]
    # Independent per-expert replay, not the projection helper used by the model.
    g=b['context'];v=all_calls[0]
    X=l.norm2(g+v)
    G=l.norm2(g) if which in ('condition','split') else X
    V=l.norm2(v) if which in ('condition','split') else X
    expected=g+v
    for e in range(4):
        m1,m2,m3=l.expert_w1[e].split([16,8,8],-1)
        z,u,w=X@m1,G@m2,V@m3
        w=F.gelu(w)*(2*u.sigmoid()) if which in ('condition','self') else F.gelu(w)
        hidden=torch.cat([F.gelu(z),F.gelu(u),w],-1)
        expected=expected+(hidden@l.expert_w2[e])*b['weights'][:,:,2,e:e+1]
    torch.testing.assert_close(m.lm_head(m.final_norm(expected)),b['logits'],rtol=3.e-5,atol=4.e-6)
    (b['logits'].square().mean()+.01*b['aux']).backward()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        out=m(ids)['logits']
        assert torch.isfinite(out).all()
    assert all(t.content_path=='native' for t in m.layers[:-1])
    assert l.content_path==which

def test_contract():
    with pytest.raises(ValueError):init(content_path='higher')
    with pytest.raises(ValueError):init(content_path='split',hidden=6)

