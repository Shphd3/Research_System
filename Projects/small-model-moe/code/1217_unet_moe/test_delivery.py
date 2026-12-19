from matrix import *
from refine import attach
from delivery import Delivery

def test_delivery_equivalent():
    torch.manual_seed(159)
    tok=torch.randn(4,11,32)
    for route in ('both','select','choose','current','previous','tie'):
        net=Delivery(32,feature=dict(width=96,ridge=.05),rank=12,route=route)
        net.feature.fit(tok[:2])
        now,older,gate=net(tok)
        assert torch.equal(now,tok) and torch.equal(older,tok) and gate.abs().sum()==0
        with torch.no_grad():net.up.weight.normal_(0,.04)
        now,older,gate=net(tok)
        x=net.feature(tok)
        delta=net.up(net.down(x)*net.scale)
        if route=='choose':a=b=delta
        else:a,b=delta.chunk(2,-1)
        if route not in {'both','select','choose'}:
            c=(a+b)*2**-.5
            a=c if route!='previous' else torch.zeros_like(c)
            b=c if route!='current' else torch.zeros_like(c)
        torch.testing.assert_close(now,tok+a)
        torch.testing.assert_close(older[:,:-1],tok[:,:-1]+a[:,:-1]+b[:,1:])
        torch.testing.assert_close(gate,a+b)

def test_delivery_integrated():
    torch.manual_seed(87)
    inputs=torch.arange(3,24)[None]
    bank=torch.randint(0,86,(320,45))
    cfg={c['label']:c for _,c in jobs(read(HERE/'recipes/u43p.json'),True)}
    for label in ('both','free','rotate','select','choose','sparse','regular','prior'):
        c=cfg[label]
        m=build(c['arch']);m.eval()
        ref=m(inputs,trace=True)
        attach(m,c)
        net=m.refine.delivery_net
        net.feature.fit(m.tok_emb(bank))
        assert not any('seen' in name for name in net.state_dict())
        pred=m(inputs,trace=True)
        torch.testing.assert_close(ref['logits'],pred['logits'],atol=2.e-5,rtol=1.e-5)
        with torch.no_grad():
            net.up.weight.normal_(0,.03)
            m.refine.back.weight.normal_(0,.01)
        # Check gradients before separating the two objectives to cover all paths.
        m.separate=False;m.refine.stop=False
        output=m(inputs,trace=True)
        for t in [0,1,2,6,11,19]:
            alt=inputs.clone();alt[:,t+1:]=42
            changed=m(alt,trace=True)
            for k in ['logits','read','weights','q','k','v','merged']:
                assert torch.equal(changed[k][:,:t+1],output[k][:,:t+1])
            v=torch.autograd.grad(output['logits'][:,t].sum(),m.tok_emb.weight,retain_graph=True)[0]
            assert not v[inputs[0,t+1:]].any()
            assert v[inputs[0,:t+1]].norm()>0
        m.separate=True;m.refine.stop=True
        from teach import teach_loss
        z=m(inputs,trace=True,last=True)
        assert (ref['logits'][:,-1]-z['logits']).abs().max()>1.e-7
        clean=teach_loss(m,z,inputs[:,0],mode='clean',noise=.1)
        direct=F.cross_entropy(z['logits'],inputs[:,0])
        g=torch.autograd.grad(direct,net.up.weight,allow_unused=True,retain_graph=True)[0]
        assert g is None or not g.any()
        g=torch.autograd.grad(clean,net.up.weight,retain_graph=True)[0]
        if label!='choose':assert all(v.norm()>0 for v in g.chunk(2))
        else:assert g.norm()>0

