from matrix import *
from refine import attach
from functional import support_loss

def test_compatible():
    cfg=read(HERE/'recipes/u36.json')
    cases=list(jobs(cfg,False))
    rows=0
    for _,c in cases:
        if not c['label'].endswith(('__sample16','__relative')):continue
        src=ROOT/c['fork']['path']
        ck=torch.load(src/'final.pt',map_location='cpu',weights_only=False)
        p=build(ck['config']['arch']);q=build(c['arch'])
        p.load_state_dict(ck['model']);q.load_state_dict(ck['model'])
        assert [[n for po in g for n,v in p.named_parameters() if po is v] for g in p.groups().values()]==[[n for po in g for n,v in q.named_parameters() if po is v] for g in q.groups().values()]
        attach(q,c)
        t=torch.randint(0,q.vocab,(8,q.span));y=torch.randint(q.vocab,(8,))
        a=p(t,last=True,trace=True)
        b=q(t,last=True,trace=True)
        for k in ('logits','aux','coarse','attention','weights','loads'):
            torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)
        loss=support_loss(q,b,y,'clean',.1)
        ref=-(a['logits'].softmax(-1)[torch.arange(len(y)),y].add(.1)/1.1).log().mean()
        torch.testing.assert_close(loss,ref)
        for l,o in [(loss,q),(ref,p)]:
            l.backward()
            assert o.tok_emb.weight.grad.isfinite().all()
        torch.testing.assert_close(p.tok_emb.weight.grad,q.tok_emb.weight.grad,atol=1e-5,rtol=3e-4)
        if q.flow=='relative':
            with torch.no_grad():q.refine.back.weight.normal_(0,.01)
            b=q(t,last=True,trace=True)
            features=[]
            handle=p.final_norm.register_forward_pre_hook(lambda m,args:features.append(args[0]))
            p(t,last=True);handle.remove()
            h=features[0]
            target=h+h.float().square().mean(-1,keepdim=True).sqrt()*b['refinement'][:,-1]
            torch.testing.assert_close(p.lm_head(p.final_norm(target)),b['logits'])
        rows+=1
    assert rows==44
