import numpy as np,torch,pytest
from relative_gate import pairs,reassign,revise

@pytest.mark.parametrize('match_y',[False,True])
def test_swap(match_y):
    rng=np.random.default_rng(319)
    data=rng.integers(9,size=(111,39))
    dom=rng.integers(4,size=(111,38))
    n=dom.size;t=38
    p=pairs(data,dom,9,match_y).ravel()
    x=data[:,:-1].ravel();y=data[:,1:].ravel()
    original=np.arange(n)
    moved=original!=p
    assert moved.sum()>1300 and np.all(p[p]==original)
    assert np.all((p[moved]//t)!=(original[moved]//t))
    assert np.all(dom.ravel()[p[moved]]!=dom.ravel()[moved])
    assert np.all(x==x[p]) and np.all(np.floor(np.log2(original%t+1))==np.floor(np.log2(p%t+1)))
    if match_y:assert np.all(y==y[p])
    else:assert (y!=y[p]).sum()>1000

@pytest.mark.parametrize('skip',[False,True])
def test_mass_and_relative(skip):
    g=torch.rand(5,8,4).softmax(-1)
    d=g.roll(1,0)
    h=reassign(g,d,skip)
    torch.testing.assert_close(h.sum(-1),g.sum(-1))
    if skip:torch.testing.assert_close(h[...,0],g[...,0])
    j=int(skip)
    torch.testing.assert_close(h[...,j:]/h[...,j:].sum(-1,keepdim=True),d[...,j:]/d[...,j:].sum(-1,keepdim=True))
    with pytest.raises(ValueError):reassign(g,d*0.,skip)

@pytest.mark.parametrize('arm',['study_select_4_16_gridpast1','study_post_4_16_gridpast1','queries_sig_diff_4_16_gridpast1'])
def test_replay(arm):
    from transfer import create
    torch.manual_seed(541)
    m=create(arm,vocab=40,dim=32,rank=16,layers=2,heads=2,span=24).eval()
    x=torch.randint(40,(7,24))
    vals=[]
    hook=m.lm_head.register_forward_hook(lambda l,a,y:vals.append(y))
    try:common,new,d=m.traces(x)
    finally:hook.remove()
    assert torch.equal(revise(m,vals[0],d['u'],d['r']),new[0])

def test_single_operator_gradient_preserves_values():
    from train import align_operator_gradient
    model=torch.nn.Module()
    model.operator_a=torch.nn.Parameter(torch.randn(1,8,8))
    v=torch.randn(8,8).as_strided((1,8,8),(8,8,1))
    model.operator_a.grad=v
    align_operator_gradient(model)
    assert model.operator_a.grad.stride()==model.operator_a.stride()
    assert torch.equal(v,model.operator_a.grad)

