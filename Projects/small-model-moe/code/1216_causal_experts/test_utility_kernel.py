import torch
from utility_kernel import utility,history,recordings


def test_sign():
    rng=torch.Generator().manual_seed(464)
    def rand(*shape):return torch.randn(*shape,dtype=torch.float64,generator=rng)
    for b,t,e,k,vocab in [(2,3,2,3,11),(4,12,8,11,121)]:
        logits=rand(b,t,e).requires_grad_(True)
        q=logits.softmax(-1)
        v=rand(b,t,e,k)
        u=rand(b,t,k)
        U=rand(vocab,k)
        r=rand(b,t,1).sigmoid()*2
        beta=-.13
        common=rand(b,t,vocab)
        gate=rand(b,t,1).sigmoid()
        copy=rand(b,t,1).sigmoid()
        copy[:,0]=0.
        y=torch.randint(vocab,(b,t),generator=rng)
        p=(common+(r*(u+beta*(v*q[...,None]).sum(-2)))@U.T).softmax(-1)
        a=gate*p.gather(-1,y[...,None])
        mass=a+(1-gate)*copy
        eps=a/mass*(U[y]-p@U)
        g=utility(q,v,r,beta,eps)
        (ref,)=torch.autograd.grad(mass.log().sum(),logits)
        torch.testing.assert_close(g,ref,rtol=1.e-10,atol=1.e-12)
        torch.testing.assert_close(g.sum(-1),torch.zeros_like(g[...,0]))


def test_prefix():
    rng=torch.Generator().manual_seed(101)
    g=torch.randn(3,9,8,dtype=torch.float64,generator=rng)
    q=torch.randn(3,9,8,dtype=torch.float64,generator=rng).softmax(-1)
    for pool in ['mean','match']:
        for other in [False,True]:
            o=history(q,g,pool,other)
            assert o[:,0].eq(0).all()
            for i in range(3):
                j=(i-int(other))%3
                for t in range(1,9):
                    a=g[j,:t]
                    if pool=='match':a=a*(q[j,:t]@q[i,t]).unsqueeze(-1)
                    torch.testing.assert_close(o[i,t],torch.nn.functional.normalize(a.sum(0),dim=0))
            for t in [0,2,4,7]:
                changed=g.clone()
                changed[:,t:]*=-1000.
                q2=q.clone()
                q2[:,t+1:]=0
                assert torch.equal(history(q2,changed,pool,other)[:,:t+1],o[:,:t+1])
    assert len(recordings(q,g,g))==12

