from matrix import *
from refine import attach
from functional import support_loss,conditional_logits

def test_parent_crossover():
    flags=set()
    for _,c in jobs(read(HERE/'recipes/u34.json'),False):
        if not c['label'].endswith('__sample16'): continue
        torch.manual_seed(c['seed'])
        m=build(c['arch'])
        ckpt=torch.load(ROOT/c['fork']['path']/'final.pt',map_location='cpu',weights_only=False)
        assert ckpt['step']==3024
        m.load_state_dict(ckpt['model'])
        x=torch.randint(0,m.vocab,(6,m.span));y=torch.randint(0,m.vocab,(6,))
        z=m(x,last=True,trace=True)
        attach(m,c)
        initial=m(x,last=True,trace=True)
        torch.testing.assert_close(z['logits'],initial['logits'],rtol=0,atol=0)
        o=conditional_logits(m,initial['merged'][:,-1:],initial['original_read'][:,-1:],initial['coarse'][:,-1:])
        torch.testing.assert_close(o[:,0],initial['logits'],atol=3.e-5,rtol=1.e-5)
        leakage,=torch.autograd.grad(torch.nn.functional.cross_entropy(initial['logits'],y)+c['lb']*initial['aux'],m.tok_emb.weight,retain_graph=True,allow_unused=True)
        assert leakage is None or not leakage.any()
        support_loss(m,initial,y,'clean',.1).backward()
        assert torch.isfinite(m.tok_emb.weight.grad).all() and m.tok_emb.weight.grad.abs().max()>0
        assert m.refine.back.weight.grad is None
        flags.add((c['fork']['source'],c['dose']))
    assert len(flags)==54

