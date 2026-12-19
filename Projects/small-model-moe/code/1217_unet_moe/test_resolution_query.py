"""Two scale-specific queries still search the very same set of fine causal keys."""
import torch, pytest
from engine import build, fingerprint, canonical_q_fingerprint
from budget import calculate
from branch import allocate

kw=dict(engine='cross',source="mf",read_heads=1,site='after',carrier='lexical',rule='soft',
        match_init='free',balance='aux',use='read',address='none',route='flat',experts=8,
        dim=32,heads=4,hidden=32,span=45,vocab=86)

def model(**opts):
    torch.manual_seed(811)
    return build(dict(kw,**opts))

@pytest.mark.parametrize("path",["mm","fc","fm","cc"])
def test_cross(path):
    m=model()
    z=model(query_paths=path)
    assert canonical_q_fingerprint(z)==fingerprint(m)
    groups=z.groups()
    ids=[id(p) for g in groups.values() for p in g]
    assert len(ids)==len(set(ids)) and set(ids)==set(map(id,z.parameters()))
    x=torch.randint(0,86,(2,45))
    old=m(x,trace=True)
    new=z(x,trace=True)
    for key in ['k','v']:
        torch.testing.assert_close(old[key],new[key])
    if path=='mm':
        for key in ['q','logits','weights','read']:
            torch.testing.assert_close(old[key],new[key],atol=2e-6,rtol=2e-6)
    else:
        assert not torch.equal(old['q'],new['q'])
    xx=x.clone();xx[:,19:]=(xx[:,19:]+1)%86
    after=z(xx,trace=True)
    for key in ['logits','q','read']:
        assert torch.equal(new[key][:,:19],after[key][:,:19])
    new['logits'].square().mean().backward()
    for p in z.dec_attn.q_proj.parameters():
        assert 0<p.grad.norm()<float('inf')
    args=dict(seed=31,task='lookup',label='cross',lb=.01)
    assert calculate({**args,'arch':kw})==calculate({**args,'arch':dict(kw,query_paths=path)})

def test_control():
    for k in ('ff','mc'):
        with pytest.raises(ValueError): model(source=k,query_paths='fc')

