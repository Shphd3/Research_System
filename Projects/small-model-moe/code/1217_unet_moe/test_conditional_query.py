"""Test switch, canonical comparison, causality and independent learning rates."""
import pytest
import torch
from test_cross_resolution import _build
from branch import allocate
from engine import canonical_q_fingerprint, fingerprint

def build(**kwargs):
    defaults=dict(balance='aux',match='ff',lexical=True,first_window=3)
    return _build(876,**{**defaults,**kwargs})

@pytest.mark.parametrize('rotary,mask',[(False,None),(True,'rrn'),(True,'rrr')])
@pytest.mark.parametrize('match',['ff','gf','gg','cf'])
def test_shared_projection_identity(match,rotary,mask):
    x=torch.arange(3*16).reshape(3,16)%19
    args=dict(rotary=rotary,rotary_layers=mask,match=match)
    m=build(**args)
    cell=build(**args,coupling='stack',condition=match[0])
    assert fingerprint(m)==canonical_q_fingerprint(cell)
    assert sum(p.numel() for p in m.parameters())==sum(p.numel() for p in cell.parameters())
    assert len([p for v in cell.groups().values() for p in v])==len(list(cell.parameters()))
    for last in [True,False]:
        a=m.double()(x,last=last,trace=True)
        b=cell.double()(x,last=last,trace=True)
        for k,ref in a.items():
            torch.testing.assert_close(ref,b[k],rtol=2e-11,atol=1e-12)
        assert torch.equal(b['q_input'],b['q_condition'])

@pytest.mark.parametrize('cond',['f','g','m','c'])
def test_binding_causal(cond):
    x=torch.arange(3*16).reshape(3,16)%19
    m=build(coupling='bind',condition=cond,rotary=True,rotary_layers='rrn').double()
    z=m(x,trace=True)
    assert torch.equal(z['q_input'],z['fine'])
    assert torch.equal(z['k_input'],z['fine'])
    if cond in 'fg':
        torch.testing.assert_close(z['q_condition'],z['fine' if cond=='f' else 'context'])
    for j in (1,3,4,7,15):
        pre=m(x[:,:j])['logits']
        torch.testing.assert_close(z['logits'][:,:j],pre,atol=1e-10,rtol=2e-10)
    z['logits'].square().mean().backward()
    q=m.layers[-1].attn.q_proj
    for part in [q.fine,q.context,m.layers[-1].attn.k_proj.weight]:
        assert torch.isfinite(part.grad).all() and part.grad.abs().sum()>0

@pytest.mark.parametrize('mode',[None,'bind','stack'])
def test_exact_rates(mode):
    m=build(coupling=mode,condition='g' if mode else None)
    opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.002))
    scales={'decoder_key':1.3}
    a=m.layers[-1].attn
    expected={id(a.k_proj.weight):1.3}
    if mode:
        scales.update(fine_query=1.5,condition_query=.75)
        expected.update({id(a.q_proj.fine):1.5,id(a.q_proj.context):.75})
    else:
        scales['decoder_query']=1.25
        expected[id(a.q_proj.weight)]=1.25
    allocate(m,opt,scales)
    got={id(p):gr['scale'] for gr in opt.param_groups for p in gr['params']}
    assert got=={id(p):expected.get(id(p),1.) for p in m.parameters()}
    assert len(got)==sum(len(gr['params']) for gr in opt.param_groups)

def test_invalid():
    with pytest.raises(ValueError):build(condition='g')
    with pytest.raises(ValueError):build(coupling='bind')

