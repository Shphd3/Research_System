"""Verify that N10p's unchanged baseline is reusable after adding opt-in read modes."""
from matrix import *
import importlib.util
def compare():
    tag='n10p'
    old=ROOT/'remote'/tag/'release'
    module=importlib.util.spec_from_file_location('n10p_per_layer',old/'per_layer.py')
    previous=importlib.util.module_from_spec(module)
    module.loader.exec_module(previous)
    p=read(old/'n10p.json')
    for name,c in jobs(p,False):
        if c['label']!='ph_heads':continue
        assert c==read(ROOT/'remote'/tag/'results/train'/name/'config.json')
        native={k:v for k,v in c['arch'].items() if k!='engine'}
        torch.manual_seed(c['seed'])
        a=previous.PerLayer(**native)
        torch.manual_seed(c['seed'])
        b=build(c['arch'])
        assert fingerprint(a)==fingerprint(b)
        ids=torch.randint(0,b.vocab,(3,26))
        x=a(ids,trace=True);y=b(ids,trace=True)
        assert all(torch.equal(x[k],y[k]) for k in ['logits','scores','weights','loads','aux'])
        for m,t in ((a,x),(b,y)):
            (t['logits'].float().square().mean()+t['aux']*.01).backward()
        for (n,v),(n2,w) in zip(a.named_parameters(),b.named_parameters()):
            assert n==n2
            assert torch.equal(v.grad,w.grad),n
        print(name,'bitwise original forward, gradients and state',fingerprint(a))
if __name__=='__main__':compare()

