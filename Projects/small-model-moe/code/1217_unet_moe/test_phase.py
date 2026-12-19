from matrix import jobs,read,build
from budget import calculate
from pathlib import Path
import torch

def test_phase():
    R=Path(__file__).resolve().parent/'recipes'
    ref=dict(jobs(read(R/'u27p.json'),True))
    for _,c in list(jobs(read(R/'u32.json'),True)):
        if not c['label'].split('_',1)[1] in ['cf','std_aux','q_n']:continue
        b=next(v for v in ref.values() if v['label']==c['label'].split('_',1)[1])
        r=calculate(c)
        assert {**r,'label':b['label']}==calculate(b)
        p=c['arch']['phase']
        torch.manual_seed(56)
        m=build(c['arch'])
        x=torch.randint(0,m.vocab,(4,45))
        y=m(x,trace=True)
        torch.manual_seed(56)
        base=build(b['arch'])
        for k,v in base.state_dict().items():assert torch.equal(m.state_dict()[k],v)
        assert torch.equal(y['fine'],base(x,trace=True)['fine'])
        # First chunk uses exactly stride - phase valid positions.
        a=y['fine']
        u=a[:,:4-p].unflatten(-1,(4,24))
        a0=(m.pool(a[:,:4-p]).softmax(1).unsqueeze(-1)*u).sum(1).flatten(-2)
        torch.testing.assert_close(m._pool_blocks(a)[:,0],a0)
        for t in [1,2,4,6,12,37,42,44]:
            z=m(x[:,:t],trace=True)
            for key in ('coarse','weights','logits'):
                torch.testing.assert_close(z[key],y[key][:,:t],atol=3.e-5,rtol=1.e-5)
        v=x.clone();v[:,-1]=(v[:,-1]+1)%m.vocab
        assert bool((y['coarse'][:,-1]==m(v,trace=True)['coarse'][:,-1]).all())==(p!=3)

