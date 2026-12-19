"""Leading axis = independent parameters, never a data-parallel reduction."""
import torch
from torch.nn import functional as F


def copies(model,n):
    return {k:v.detach()[None].repeat(n,*([1]*v.ndim)) for k,v in model.named_parameters()}


def clone(p):
    return {k:v.detach().clone() for k,v in p.items()}


def forward(p, ids, adapter=None):
    n,b,t=ids.shape
    def norm(x,key):
        return F.layer_norm(x,(96,))*p[key+'.weight'][:,None,None]+p[key+'.bias'][:,None,None]
    def lin(x,key):
        y=torch.bmm(x.flatten(1,2),p[key+'.weight'].transpose(1,2)).reshape(n,b,t,-1)
        if key+'.bias' in p:
            y=y+p[key+'.bias'][:,None,None]
        if adapter is not None and key==adapter.key:
            y=y+adapter(x)
        return y
    x=p['em.weight'][torch.arange(n,device=ids.device)[:,None,None],ids]+p['pos.weight'][:,None,:t]
    for i in range(2):
        k='layers.'+str(i)+'.'
        u=norm(x,k+'n1')
        q,kv,v=[lin(u,k+a).reshape(n*b,1,t,96) for a in 'qkv']
        c=F.scaled_dot_product_attention(q,kv,v,is_causal=True).reshape(n,b,t,96)
        x=x+lin(c,k+'o')
        x=x+lin(F.gelu(lin(norm(x,k+'n2'),k+'mid.0')),k+'mid.2')
    return lin(norm(x,'norm'),'head')


def gradients(p,ids,adapter=None):
    for v in p.values():
        v.requires_grad_(True)
    logits=forward(p,ids[:,:,:-1],adapter)
    losses=F.cross_entropy(logits.flatten(0,2),ids[:,:,1:].reshape(-1),reduction='none')
    losses=losses.view(ids.shape[0],-1).mean(1)
    g=torch.autograd.grad(losses.sum(),tuple(p.values()))
    return losses.detach(),dict(zip(p,g))


def step(p,ids,lr):
    losses,g=gradients(p,ids)
    with torch.no_grad():
        torch._foreach_add_(list(p.values()),list(g.values()),alpha=-lr)
    return losses


@torch.no_grad()
def evaluate(p,ids,adapter=None):
    logits=forward(p,ids[:,:,:-1],adapter)[:,:,11]
    gold=ids[:,:,12]
    loss=F.cross_entropy(logits.flatten(0,1),gold.flatten(),reduction='none').reshape_as(gold)
    pred=logits.argmax(-1)
    label=gold.unsqueeze(-1)
    truth=logits.gather(-1,label).squeeze(-1)
    gap=truth-logits.scatter(-1,label,float('-inf')).amax(-1)
    return torch.stack([loss,(pred==gold).float(),pred.float(),gap],-1)


def test_equivalence(model,ids):
    from tiny import objective
    one=copies(model,1)
    loss,g=gradients(one,ids[None])
    ref=model(ids[:,:-1])
    true=objective(ref,ids)
    grad=torch.autograd.grad(true,tuple(model.parameters()))
    def diff(a,b):
        return float((a-b).abs().max()/b.abs().max().clamp_min(1))
    err=max([diff(loss[0],true),diff(forward(one,ids[None,:,:-1])[0],ref)]+
            [diff(g[k][0],v) for k,v in zip(one,grad)])
    assert err<1e-5,err
    return err
