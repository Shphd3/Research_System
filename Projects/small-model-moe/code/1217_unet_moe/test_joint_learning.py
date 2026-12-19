"""Integration checks for learning-rate splits, one softmax and the local-window diagnostic."""
import torch
from branch import allocate
from multiscale import MultiScale
from per_layer import PerLayer


def test_three_layer_window():
    kw=dict(vocab=18,dim=24,span=11,heads=3,experts=4,hidden=16,depth=3,balance="aux")
    def model(w):
        torch.manual_seed(290)
        return PerLayer(**kw,first_window=w).double()
    local,global_ref,full = model(3),model(None),model(11)
    assert all(torch.equal(t,global_ref.state_dict()[k]) for k,t in local.state_dict().items())
    x=torch.arange(11)[None,:]
    torch.testing.assert_close(full(x)["logits"],global_ref(x)["logits"],atol=1e-12,rtol=1e-11)
    y=x.clone()
    y[0,1]=13
    def f(v):
        return local.layers[0](local.tok_emb(v)+local.pos_emb,2,None,local_mask=local._local)[0]
    diff=(f(x)-f(y)).abs().sum(-1)
    assert torch.equal(diff[0]>0,(x[0]>=1)&(x[0]<=3))
    assert (local(x)["logits"][:,4:]-local(y)["logits"][:,4:]).abs().max()>1.e-6
    assert torch.equal(local(x)["logits"][:,:1],local(y)["logits"][:,:1])


def test_matching_initialization_and_adamw():
    kw=dict(vocab=18,dim=32,span=12,heads=4,experts=4,hidden=32,balance="aux",parts=[1,2,2],
            read_heads=4,esrc="xx",qsrc="cf",ksrc="ff",vsrc="ll")
    def model(mode):
        torch.manual_seed(3200)
        return MultiScale(**kw,competition=mode).double()
    ref,m=model(None),model("dot")
    assert sum(p.numel() for p in m.parameters())==sum(p.numel() for p in ref.parameters())
    x=torch.randint(0,18,(3,12))
    a,b=ref(x,trace=True),m(x,trace=True)
    for k in ("q","k","v","read","weights","logits"):
        torch.testing.assert_close(a[k],b[k],rtol=1e-9,atol=1e-11)
    m=model("support")
    opt=torch.optim.AdamW([dict(params=list(m.parameters()),lr=torch.tensor(.001),scale=1.)],weight_decay=0.)
    allocate(m,opt,dict(fine_qk=1.5,coarse_qk=1.))
    names={id(v):k for k,v in m.named_parameters()}
    assert {names[id(p)] for g in opt.param_groups if g["scale"]==1.5 for p in g["params"]}=={
        "dec_attn.q_proj.fine","dec_attn.k_proj.fine"}
    y=m(x,trace=True)
    assert (y["alignment"].triu(diagonal=1)==0).all()
    y["logits"].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
               for n,p in m.named_parameters() if n.startswith(("dec_attn.q_proj","dec_attn.k_proj")))
    for g in opt.param_groups:
        g['lr'].copy_(.001*g['scale'])
        for p in g['params']:p.grad=torch.ones_like(p)
    before={n:p.detach().clone() for n,p in m.named_parameters()}
    opt.step()
    for n,p in m.named_parameters():
        expected=.0015 if n.endswith(".fine") else .001
        torch.testing.assert_close(before[n]-p,torch.full_like(p,expected),rtol=1e-6,atol=1e-10)

