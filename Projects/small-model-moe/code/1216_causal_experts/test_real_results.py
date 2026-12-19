import numpy as np
from real_results import previous,spansums,Measures,boot,pair_info

def test_membership_and_words():
    x=np.array([[0,1,0,2,1,5],[2,3,1,3,1,4]])
    assert previous(x,6).tolist()==[[False,True,False,True,False],[False,False,True,True,False]]
    r=np.arange(10).reshape(2,5)
    p=np.array([[0,0,2,0,0],[0,2,5,9,1],[1,1,3,30,0],[1,3,5,101,0]])
    assert spansums(r,p).tolist()==[1,9,13,17]
    m=Measures(x,p,np.array([[0,1,0],[0,1,1]]),np.arange(6)%5)
    assert m.counts[-8:].sum(-1).tolist()==[4,1,1,1,1,2,1,1]
    assert m.totals(r,False)[-8:].sum(-1).tolist()==[40,1,9,13,17,10,9,1]
    z=x[:,1:].copy();z[0,1]=4;z[1,4]=1
    assert m.totals(z,True)[-8:].sum(-1).tolist()==[2,0,1,1,0,1,1,0]

def test_multilevel_sampling():
    rng=np.random.default_rng(5)
    a=rng.random((3,3,3,2,2,19))
    c=rng.integers(1,5,(2,19))
    a[2,:,:]=a[0]+.013*c
    reps=50
    out=boot(a,c,k=reps,seed=77)
    assert np.max(np.abs(out[2]-out[0]-.013))<2.e-6
    rng=np.random.default_rng(77)
    s=rng.multinomial(3,np.ones(3)/3,size=reps)
    d=rng.multinomial(19,np.ones(19)/19,size=reps)
    for t in (2,10,33):
        for g in (0,1):
            z=s[t]@(a[1,:,1,0,g]-a[0,:,0,0,g])@d[t]/(3*(c[g]@d[t]))
            assert abs(out[1,1,0,g,t]-out[0,0,0,g,t]-z)<2.e-6
    y=pair_info(np.ones(5),np.zeros(5),np.ones(10),np.zeros(10))
    assert y['lo']==y['delta']==y['hi']==1


def test_accelerated_pair_arithmetic():
    from real_results import paired_tables,MODES,METRICS
    from real_claims import is_win,contrast
    rng=np.random.default_rng(60)
    seeds=list(range(5));arms=list('abc');labels=['all','tail_new','novel_choice','tail']
    x=rng.normal(size=(len(arms),len(seeds),4,2,4,23))
    c=rng.integers(1,20,size=(4,23))
    z=boot(x,c,k=77)
    a,b,p=paired_tables(seeds,arms,x,c,labels,arms,z)
    assert len(a)==5*len(b)==3*5*4*2*4
    for e in p:
        i=arms.index(e['arm']);j=MODES.index(e['mode'])
        r=arms.index(e['vs']);s=MODES.index(e['vs_mode'])
        v=METRICS.index(e['metric']);g=labels.index(e['group'])
        left=x[i,:,j,v,g].sum(1)/c[g].sum()
        right=x[r,:,s,v,g].sum(1)/c[g].sum()
        scalar=pair_info(left,right,z[i,j,v,g],z[r,s,v,g])
        again=contrast(left,right,z[i,j,v,g],z[r,s,v,g])
        for k,val in scalar.items():
            assert abs(val-e[k])<1.e-11 and abs(val-again[k])<1.e-11
    for g in ('all','tail_new','tail','novel_choice'):
        assert is_win(dict(delta=-.02,hi=-.001,negative=4),g,4)
        assert not is_win(dict(delta=0,hi=0,negative=0),g,4)
        for p in [dict(delta=-.02,hi=0,negative=5),dict(delta=-.02,hi=-.001,negative=3)]:
            assert is_win(p,g,4)==(g in ('tail','novel_choice'))

