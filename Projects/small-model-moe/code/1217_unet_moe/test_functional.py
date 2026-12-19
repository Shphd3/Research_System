import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matrix import jobs,build,read
from refine import attach
from functional import *

def instance():
    torch.manual_seed(15)
    c=dict(jobs(read(Path(__file__).resolve().parent/'recipes/u23.json'),True))['82400_H_03_clean']
    m=build(c['arch'])
    attach(m,c)
    return m,c

def test_base():
    m,c=instance()
    x=torch.randint(m.vocab,(16,m.span))
    y=torch.randint(m.vocab,(16,))
    z=m(x,last=True,trace=True)
    a=z['original_read'][:,-1:]
    l=conditional_logits(m,z['merged'][:,-1:],a,z['coarse'][:,-1:])
    torch.testing.assert_close(l[:,0],z['logits'])
    loss=support_loss(m,z,y,'clean',0)
    torch.testing.assert_close(loss,F.cross_entropy(z['logits'],y))
    torch.testing.assert_close(support_loss(m,z,y,'clean',0.1),-(torch.softmax(l[:,0],-1)[torch.arange(16),y].add(.1)/1.1).log().mean())
    F.cross_entropy(z['logits'],y).backward(retain_graph=True)
    assert m.refine.back.weight.grad.norm()>0
    assert m.tok_emb.weight.grad is None or m.tok_emb.weight.grad.abs().max()==0
    loss.backward()
    assert m.tok_emb.weight.grad.norm()>0

def test_conditional():
    m,c=instance()
    s=torch.randn(1,7,m.dim)
    a=torch.randn(3,1,m.dim)
    u=torch.randn_like(a)
    l=conditional_logits(m,s,a,u)
    for j in range(7):
        x=a+s[:,j:j+1]
        v=m._run_cross_moe(m.dec_moe_norm(x),u,m.dec_moe_norm(a),None)[0]
        torch.testing.assert_close(m.lm_head(m.final_norm(v+x)),l[:,j:j+1])


def test_compatibility():
    torch.manual_seed(47)
    c=list(jobs(read(Path(__file__).resolve().parent/'recipes/u24.json'),True))[1][1]
    m=build(c['arch'])
    attach(m,c)
    m.choice.states.normal_()
    x=torch.randint(m.vocab,(6,m.span))
    y=torch.randint(m.vocab,(6,))
    z=m(x,last=True,trace=True)
    assert not z['strength'].any()
    s=z['selector']
    l=conditional_logits(m,m.choice.states[None,:,:],z['original_read'][:,-1:],z['coarse'][:,-1:])
    p=l.softmax(-1).gather(-1,y[:,None,None].expand(-1,m.choice.count,1)).squeeze(-1)
    g=s[:,-1].softmax(-1)
    a=support_loss(m,z,y,'choice',0.01)
    prob=(p*g).sum(-1,keepdim=True)
    torch.testing.assert_close(a,-((prob+0.01)/1.01).log().mean())
    grad=torch.autograd.grad(a,s,retain_graph=True)[0]
    assert not grad[:,:-1].any()
    torch.testing.assert_close(grad[:,-1],g*(prob-p)/(prob+.01)/len(y),atol=1.e-7,rtol=1.e-5)
    a.backward()
    assert m.choice.score.weight.grad.norm()>0
    assert not any(p.grad is not None for k,p in m.named_parameters() if not k.startswith('choice.'))


def test_nested():
    for rec in ('u30b','u30n'):
        spec=read(Path(__file__).resolve().parent/'recipes'/(rec+'.json'))
        # Stand-in architecture with no dependency on the remote checkpoint.
        cfg=dict(vocab=86,span=45,dim=96,experts=8,heads=4,hidden=96)
        for i in [1,10,13]:
            c=spec['models'][i].copy()
            c['fork']=dict(scales=c.pop('split'))
            c['seed']=123
            torch.manual_seed(24)
            m=build(dict(cfg,**{k:v for k,v in c.items() if k not in ('label','refine','teacher','fork','seed')}))
            x=torch.randint(m.vocab,(4,m.span))
            old=m(x,last=True)['logits']
            attach(m,c)
            out=m(x,last=True,trace=True)
            torch.testing.assert_close(old,out['logits'],atol=0,rtol=0)
            original=conditional_logits(m,out['merged'][:,-1:],out['original_read'][:,-1:],out['coarse'][:,-1:])
            torch.testing.assert_close(original[:,0],old)
            target=x[:,-1]
            loss=support_loss(m,out,target,'clean',0.1)
            F.cross_entropy(out['logits'],target).backward(retain_graph=True)
            assert m.tok_emb.weight.grad is None or m.tok_emb.weight.grad.norm()==0
            loss.backward()
            assert m.tok_emb.weight.grad.norm()>0
            if m.refine.combination:assert m.refine.shift.weight.grad.norm()>0

