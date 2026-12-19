from matrix import *
from budget import calculate

def test_stack_equivalent():
    z=read(HERE/'recipes/n3.json')
    a={c['label']:c for _,c in jobs(z,True)}
    for f in ['eq','stack']:
        zero=a[f+'_aux']
        cp=a[f+'_lex_aux']
        torch.manual_seed(400)
        m=build(zero['arch'])
        torch.manual_seed(400)
        alt=build(dict(cp['arch'],carrier='merged'))
        assert m.state_dict().keys()==alt.state_dict().keys()
        for k,v in m.state_dict().items():assert torch.equal(v,alt.state_dict()[k])
        x=torch.randint(0,m.vocab,(2,36))
        t=m(x)
        u=alt(x)
        for k in t:torch.testing.assert_close(t[k],u[k],atol=0,rtol=0)
        for k in ('dense_train','selected_train','params'):assert calculate(zero)[k]==calculate(cp)[k]

def test_block_net():
    z=read(HERE/'recipes/n3.json')
    a={c['label']:c for _,c in jobs(z,True)}
    x=torch.randint(0,8192,(3,33))
    origin=a['fine_aux']
    torch.manual_seed(12345)
    m=build(origin['arch'])
    y=m(x,trace=True)
    for name in ['coarse_flat','fine_nested','bias_same','bias_previous','bias_past_query','last_flat','mix_flat','word_flat','merged_flat']:
        torch.manual_seed(12345)
        m2=build(a[name]['arch'])
        out=m2(x,trace=True)
        assert all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items())
        if name=='bias_same':torch.testing.assert_close(out['logits'],y['logits'])
        else:assert not torch.allclose(y['logits'],out['logits'])
        for i in [1,3,4,5,7,8,9,13,27,32]:
            part=m2(x[:,:i],last=True,trace=True)
            torch.testing.assert_close(part['block_mask'],out['block_mask'][:,:,:i,:i],atol=1.e-5,rtol=1.e-5)
            torch.testing.assert_close(part['logits'],out['logits'][:,i-1],atol=1.e-5,rtol=1.e-5)
        out['logits'].square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m2.parameters())

def test_gpu():
    if not torch.cuda.is_available():return
    a={c['label']:c for _,c in jobs(read(HERE/'recipes/n3.json'),True)}
    for lab in ('coarse_flat','g_ff_rc','eq_lex_aux'):
        m=build(a[lab]['arch']).cuda()
        x=torch.randint(0,8192,(2,256),device='cuda')
        opt=torch.optim.AdamW(m.parameters(),fused=True,capturable=True)
        def iterate():
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',torch.bfloat16):
                z=m(x);loss=z['logits'].float().square().mean()+z['aux']
            loss.backward();opt.step()
            return loss
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(3):iterate()
            cuda_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):loss=iterate()
            cuda_graph.replay();torch.cuda.synchronize()
            assert loss.isfinite().all()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

