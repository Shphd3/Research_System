"""Additional cross-check against shared kernel, objective log and cost calculator."""
from matrix import jobs,read,build,torch,np,Path,check_steps
from budget import calculate

def test_legacy_cost_and_locks():
    here=Path(__file__).resolve().parent
    old=read(here/'recipes/n3.json')
    new=read(here/'recipes/n5p.json')
    for label in ['fine_aux','mixed_aux']:
        assert next(a for a in old['models'] if a['label']==label)==next(a for a in new['models'] if a['label']==label)
    c={c['label']:c for _,c in jobs(new,True)}
    for lab in ('fine_aux','mixed_aux','lex_aux','unet_native_aux'):
        b=calculate(c[lab])
        assert b['params']==6623488 and b['forward_selected']==3491984
    for lab in ('p_native_aux','a_shallow_bal'):
        q=calculate(c[lab])
        if lab.startswith('p'):assert abs(q['params']/6623488-1)<.0001
        else:assert abs(q['forward_selected']/3491984-1)<.0002

def test_balance_and_v_separation():
    torch.manual_seed(1781)
    d=32
    m=build(dict(engine='per_layer',vocab=219,span=32,dim=d,heads=4,depth=3,experts=4,hidden=24,balance='bal',lexical=True))
    x=torch.randint(0,219,(2,28))
    m.balance_bias.copy_(torch.tensor([[9.,-9.,9.,-9.],[-9.,9.,-9.,9.],[9.,9.,-9.,-9.]]))
    z=m(x,trace=True)
    known=torch.tensor([[.5,0.,.5,0.],[0.,.5,0.,.5],[.5,.5,0.,0.]])
    torch.testing.assert_close(z["loads"],known)
    last=m.layers[-1]
    h=m.tok_emb(x)+m.pos_emb[:28]
    torch.testing.assert_close(z['values'][:,:,-1],last.attn.v_proj(last.norm1(h)))
    touched=[]
    h0=m.layers[0].register_forward_hook(lambda mod,args,res:touched.append(res[0]))
    z=m(x,trace=True)
    h0.remove()
    g,=torch.autograd.grad(z['logits'][:,-1,0].sum(),touched)
    assert g[:,0].norm()>0
    bias=m.balance_bias.clone()
    m.update_balance(z['loads'])
    torch.testing.assert_close(m.balance_bias-bias,(.25-known).sign()*.001)
    cfg={'arch':dict(engine='per_layer',depth=3,experts=4),'lb':0.}
    rows=np.array([[1.,1.,2.,1.,*z['loads'].flatten().tolist()]])
    assert check_steps(cfg,rows).shape==(1,12)
    bad=rows.copy();bad[0,4]+=.25;bad[0,9]-=.25
    import pytest
    with pytest.raises(AssertionError):check_steps(cfg,bad)

