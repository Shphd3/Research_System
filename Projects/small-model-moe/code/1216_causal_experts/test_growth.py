"""Functional tests for evolving a routed FFN, without corpus access."""
import pytest
import torch
from transfer import create
from growth import setup, sync, split, after_step, measure, summary, paired_parent,loc

def build(mode='grow',f='plain',head='dense',b='raw',seed=51,layers=2):
    torch.manual_seed(seed)
    arm=f'fair_{mode}_{f}_{b}_{head}'
    return create(arm,vocab=128,span=24,dim=64,layers=layers,heads=4,rank=32)

def fake(m,signal=True):
    count=256
    v=torch.randn(1,count,m.dim)
    feat=torch.randn(1,count,m.intra_routers[0].weight.size(-1))
    feat[...,0]=torch.tensor([-1.,1.]).repeat(count//2)
    base=m.birth_dir[0,1].detach().clone()
    out=torch.zeros_like(v,requires_grad=True)
    v[...,0]=-(feat@base) if signal else 0.
    out.grad=v if not signal else torch.cat([v[...,:1],v[...,1:]*0],dim=-1)
    g=torch.tensor([.3,.7,0.,0.]).expand(1,count,4)
    return dict(out=out,key=feat,gate=g,mask=g>0)

def test_sequential_predicts():
    m=build()
    setup(m,512,False)
    m.birth_dir[0,1].zero_()
    m.birth_dir[0,1,0]=1.
    m.fair_trace=[fake(m)]
    after_step(m,None)
    assert not m.birth_stats.any()
    for i in range(1,48):
        m.fair_trace=[fake(m)]
        after_step(m,None)
        assert bool(m.fair_live[0,2])==(i==47)
    s=summary(m)['events'][0][0]
    assert s['step']==48 and s['parent']==1 and s['avg_cov']>.98

def test_unexplained_noise():
    m=build()
    setup(m,512,False)
    for i in range(128):
        t=fake(m,False)
        m.fair_trace=[t]
        after_step(m,None)
    assert not m.fair_live[:,2:].any()
    assert m.birth_step==128

@pytest.mark.parametrize('head',['gridpast1','queries_sig_diff_2_54_gridpast1','operator_sig_both_unit_4_128_gridpast1','study_post_4_128_gridpast1'])
def test_synchronized_start(head):
    ref=build('top','plain',head,'bal')
    for c in ['plain','wide','sparse','both']:
        q=build('grow',c,head)
        for k,p in q.named_parameters():
            if k.startswith('intra_routers.'):continue
            assert torch.equal(p,ref.get_parameter(k))
        x=torch.randint(120,(3,16)); y=x.roll(1,1)
        loss=-q.target(q.predict(x),x,y).mean()
        loss.backward()
        assert torch.isfinite(loss)
        for p in q.parameters():assert p.grad is not None and torch.isfinite(p.grad).all()

def test_adam_state():
    m=build()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,amsgrad=True)
    logits=m.encode(torch.randint(40,(3,12)))
    logits.mean().backward()
    opt.step()
    x,r=loc(m,0,1)
    y,s=loc(m,0,2)
    backup=m.intra_routers[0].weight.detach()[1].clone()
    frozen=x.w_gate.weight[:r.start].clone()
    split(m,opt,0,1,2,torch.randn(m.dim))
    assert torch.equal(x.w_gate.weight[:r.start],frozen)
    torch.testing.assert_close((m.intra_routers[0].weight[1]+m.intra_routers[0].weight[2])/2,backup)
    for a,b,u,v in [(x.w_gate,y.w_gate,r,s),(x.w_up,y.w_up,r,s),(x.w_down,y.w_down,(slice(None),r),(slice(None),s))]:
        assert torch.equal(a.weight[u],b.weight[v])
        for k in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
            assert torch.equal(opt.state[a.weight][k][u],opt.state[b.weight][k][v])
    for k in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        st=opt.state[m.intra_routers[0].weight][k]
        assert torch.equal(st[1],st[2])

@pytest.mark.parametrize('mode,control',[('grow','replay'),('flatgrow','flatreplay'),('autotop','topreplay')])
def test_replay(mode,control):
    m=build(mode,'both')
    alt=build(control,'both')
    assert paired_parent(alt.arm)==m.arm
    with pytest.raises(ValueError):setup(alt,500,False)
    setup(m,6,True)
    def step(q):
        q.zero_grad()
        h=q.encode(torch.randint(125,(1,16)))
        h.mean().backward()
        after_step(q,None)
    for _ in range(6):step(m)
    seq=m.birth_seq.tolist()
    assert [v[0] for v in seq[0]]==[2,4]
    setup(alt,6,True,seq)
    for _ in range(3):step(alt)
    r=build(control,'both')
    r.load_state_dict(alt.state_dict());sync(r)
    assert r.growth_index==3 and r.fair_watch
    for _ in range(3):step(r)
    assert r.birth_seq.tolist()==seq and not r.fair_watch
    assert not torch.equal(r.intra_routers[0].weight,m.intra_routers[0].weight)

@pytest.mark.parametrize('style',['top','grow','chain','autotop'])
def test_causal(style):
    m=build(style,'both',layers=4).eval()
    x=torch.randint(126,(3,21))
    alt=x.clone();alt[:,10:]=0
    z=m.encode(x)
    before=m.intra_counts.clone()
    assert torch.equal(m.encode(alt)[:,:10],z[:,:10])
    assert torch.equal(m.intra_counts,before)

