from matrix import *
from refine import attach
from functional import support_loss
from phrase import Phrase

def test_manual():
    torch.manual_seed(901)
    ids=torch.randint(0,17,(20,19))
    input=torch.randn(20,19,10)
    for kind in ('pair','word','self','sum'):
        m=Phrase(10,17,kind)
        m.calibrate(ids[:4])
        rows=ids[:4].tolist()
        a={w for r in rows for w in r} if kind=='word' else {(i,j) for r in rows for i,j in zip(r,r[1:])}
        unseen=torch.tensor([[q not in a for q in r] if kind=='word' else [False]+[(i,j) not in a for i,j in zip(r,r[1:])] for r in ids.tolist()])
        z=m(input,ids)
        assert torch.equal(unseen,z.norm(dim=-1)>.99999)
        assert z[~unseen].abs().max()==0

def test_migrate():
    for tag in ['u33p','u33']:
        cases=jobs(read(HERE/'recipes'/(tag+'.json')),True)
        c=next(z for _,z in cases if z['label']=='pair')
        m=build(c['arch']);x=torch.randint(m.vocab,(12,m.span))
        b=m(x,last=True)
        attach(m,c)
        m.refine.phrase.calibrate(x[:6])
        y=m(x,last=True,trace=True)
        torch.testing.assert_close(y['logits'],b['logits'],atol=0,rtol=0)
        y['logits'].sum().backward(retain_graph=True)
        assert m.refine.remap.weight.grad is None or not m.refine.remap.weight.grad.any()
        assert m.refine.back.weight.grad.norm()>0
        tgt=torch.randint(m.vocab,(12,))
        support_loss(m,y,tgt,'clean',.1).backward()
        assert m.refine.remap.weight.grad.norm()>0
        with torch.no_grad():m.refine.remap.weight.normal_()
        z=m(x,last=True,trace=True)
        assert torch.equal(z['logits'][:6],b['logits'][:6])
        assert not torch.equal(z['logits'][6:],b['logits'][6:])

