from matrix import *
from refine import attach
from revised_value import delayed

def test_delayed_separate():
    torch.manual_seed(159)
    for T in [1,2,9]:
        for lag in [0,1,2]:
            q,k,v,u=[torch.randn(2,3,T,d,dtype=torch.float64,requires_grad=True) for d in [8,8,5,5]]
            a=delayed(q,k,v,u,lag=lag)
            answers=[]
            for i in range(T):
                valid=i+1; end=max(0,valid-lag)
                vs=torch.cat((u[:,:,:end],v[:,:,end:valid]),dim=2)
                o=F.scaled_dot_product_attention(q[:,:,i:i+1],k[:,:,:valid],vs)
                answers.append(o)
            b=torch.cat(answers,2)
            torch.testing.assert_close(a,b,atol=1.e-12,rtol=1.e-11)
            grad=torch.randn_like(a)
            def calc(t):
                return [g if g is not None else torch.zeros_like(inp)
                        for g,inp in zip(torch.autograd.grad(t,[q,k,v,u],grad,allow_unused=True),[q,k,v,u])]
            for x,y in zip(calc(a),calc(b)):torch.testing.assert_close(x,y,atol=1.e-11,rtol=1.e-10)

def test_actual_model():
    recipes=read(HERE/'recipes/u40p.json')
    configs={c['label']:c for _,c in jobs(recipes,True)}
    torch.manual_seed(190)
    x=torch.randint(20,82,(2,23))
    for k in ('value_gate_previous','value_gate_current','value_earlier','value_gate_blend2'):
        c=configs[k];m=build(c['arch'])
        m.eval()
        base=m(x,trace=True)
        attach(m,c)
        z=m(x,trace=True)
        torch.testing.assert_close(base['logits'],z['logits'],atol=3.e-5,rtol=5.e-5)
        with torch.no_grad():
            m.refine.remap.weight.normal_(0,.03)
            m.refine.back.weight.normal_(0,.01)
        z=m(x,trace=True)
        assert (base['logits']-z['logits']).abs().max()>.001
        torch.testing.assert_close(base['q'],z['q'],atol=0,rtol=0)
        torch.testing.assert_close(base['k'],z['k'],atol=0,rtol=0)
        for length in (1,2,3,4,7,13,22):
            short=m(x[:,:length],trace=True)
            for key in ('read','logits','route_input','attention'):
                torch.testing.assert_close(short[key],z[key][:,:length],atol=2.e-5,rtol=2.e-5)
            changed=x.clone();changed[:,length:]=1
            other=m(changed,trace=True)
            torch.testing.assert_close(other['logits'][:,:length],z['logits'][:,:length],atol=0,rtol=0)
        xx=torch.arange(10,33)[None,:]
        # The production residual freezes the token stream on the main loss.
        # Re-enable every branch to test the full computational graph.
        m.separate=False
        m.refine.stop=False
        h=m(xx,trace=True)
        for t in (0,1,2,7,10,14):
            gt=torch.autograd.grad(h['logits'][:,t].sum(),m.tok_emb.weight,retain_graph=True)[0]
            assert gt[xx[0,:t+1]].norm()>0
            assert torch.equal(gt[xx[0,t+1:]],torch.zeros_like(gt[xx[0,t+1:]]))
        m.separate=True
        m.refine.stop=True
        h=m(xx,trace=True)
        primary=F.cross_entropy(h['logits'][:,-1],xx[:,0])
        from teach import teach_loss
        loss=teach_loss(m,h,xx[:,0],mode='clean',noise=.1)
        assert torch.autograd.grad(loss,m.refine.remap.weight,retain_graph=True)[0].norm()>0
        t=torch.autograd.grad(primary,m.refine.remap.weight,allow_unused=True)[0]
        assert t is None or not t.any()

def test_disallow_leaking():
    configs={c['label']:c for _,c in jobs(read(HERE/'recipes/u38p.json'),True)}
    for label in ['previous','decouple','earlier','both']:
        c=configs[label];m=build(c['arch']);attach(m,c)
        x=torch.randint(0,82,(2,20))
        try:m(x)
        except ValueError as e:assert 'terminal' in str(e)
        else:raise AssertionError(label)
        assert m(x,last=True)['logits'].shape==(2,m.vocab)

