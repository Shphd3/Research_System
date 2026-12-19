"""Uniform sampling of previous common questions. Fixed rare positions and training length."""
import numpy as np

def draw(which,seed,rare,prior):
    assert 0<=which<=768 and len(rare)%1024==0 and prior>0
    rng=np.random.default_rng([seed,49007])
    slots=[];picked=[]
    for a in range(0,len(rare),1024):
        avail=np.flatnonzero(~rare[a:a+1024].astype(bool))+a
        subset=rng.permutation(avail)[:which]
        samples=rng.integers(0,prior,size=768)[:which]
        slots.append(subset);picked.append(samples)
    slots=np.concatenate(slots);picked=np.concatenate(picked)
    assert not rare[slots].any() and len(slots)==len(set(slots.tolist()))==which*len(rare)//1024
    return slots,picked

def apply(which,c,pack,x,y,offset):
    if not which:return
    ix,who=draw(which,c['world'],pack['rare_count'],len(pack['H_x']))
    # The table and item remain identical under H/L. As in the source, the
    # plan and hence the label may differ. No child is rehearsed.
    x[ix+offset]=pack[c['dose']+'_x'][who]
    y[ix+offset]=pack[c['dose']+'_y'][who]
    flag=pack['rare_count'].astype(bool)
    assert np.array_equal(x[offset:][flag],pack['after_x'][flag])
    assert np.array_equal(y[offset:][flag],pack['after_y'][flag])

