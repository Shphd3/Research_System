"""Exact crossover and paired draw checks without loading real evaluation predictions."""
import numpy as np
import pytest
from topic_results import weights,integrated,resample,summarize,paired_stats


def design():
    out=[]
    for c in range(9):
        freq=np.zeros((3,3),int)
        for p in range(3):
            freq[p,(c//3+p)%3]=256
            if p!=c%3:
                freq[p,(c//3+p+1)%3]=1024
                freq[p,(c//3+p+2)%3]=4096
        out.append(dict(case=c,frequencies=freq.ravel().tolist()))
    return out


def test_interaction_and_paired_bootstrap():
    a=design()
    w=weights(a)
    n=np.arange(1,1+2*9*7).reshape(2,9,7)%5+1
    rng=np.random.default_rng(1157)
    z=rng.normal(size=(3,1,2,9,7))+np.arange(9)[None,None,None,:,None]
    x=z-.2*(w['with']>0)[None,:,None,:,None]
    v=integrated(x*n,w['transfer'])
    assert np.allclose(v,-.2*n)
    assert np.allclose(integrated(x,w['rare']),z[:,0]-2./15.)
    boot=resample(n,3,12)
    mean,samples=summarize(v,n,boot)
    assert np.allclose(mean,-.2) and np.allclose(samples,-.2)
    assert paired_stats(mean,samples,1)['seeds_lower']==3
    seed,docs,_=boot
    test=rng.normal(size=v.shape)
    m,s=summarize(test,n,boot)
    assert np.allclose(m,test.sum(-1)/n.sum(-1))
    target=np.zeros_like(s)
    for b in range(2):
        for i in range(12):
            for d in range(9):
                target[b,i]+=sum((docs[d,i]@test[r,b,d])*seed[i,r] for r in range(3))/(docs[d,i]@n[b,d])/9.
    assert np.allclose(s,target)
    a[6]['frequencies'][0]=17
    with pytest.raises(AssertionError):weights(a)


def test_overall_exposure_identity():
    panel=weights(design())
    x=np.random.default_rng(738).normal(size=(3,9,1,9,5))
    values={k:integrated(x,w) for k,w in panel.items()}
    assert np.allclose(values['all'],x.mean(1))
    assert np.allclose(3*values['rare'],2*values['with']+values['without'])
    assert np.allclose(values['transfer'],values['with']-values['without'])
    assert np.allclose(9*values['all'],3*values['rare']+2*(values['head']+values['medium']+values['absent']))


def test_common_slice_across_plans_and_layouts():
    from topic_results import shared_start
    shared={}
    for case in range(9):
        for alt in [False,True]:
            arm='risk_all_10_aligned_fair_top_plain_bal_'+('pairedwidth' if alt else 'dense')
            stamp=dict(additional_sha256='same',ordinary_sha256='start',parallel_width=224,reallocated=alt)
            x=dict(model=dict(arm=arm),trunk_sha256=str(alt),expert_sha256='extra'+str(alt),
                   width_check=stamp,stream_sha256='order'+str(case))
            shared_start(shared,x,91,case)
            for broken in ('additional_sha256','ordinary_sha256','parallel_width','reallocated'):
                with pytest.raises(AssertionError):
                    shared_start(shared,dict(x,width_check=dict(stamp,**{broken:'different'})),91,case)
            for broken in ('trunk_sha256','expert_sha256','stream_sha256'):
                with pytest.raises(AssertionError):
                    shared_start(shared,dict(x,**{broken:'other'}),91,case)

