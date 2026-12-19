"""Synthetic controls for the new-demonstrations-only solver. CPU, no training."""
import numpy as np
import pytest

from ss3_no_old import Budget,latent_names,solve,verify_tables


def visible_fixture(collision):
    """Generate a test case with two provably interchangeable inputs if requested."""
    r = np.random.default_rng(2753)
    P = np.stack([r.permutation(16) for _ in range(4)])
    rows = r.permutation(16).reshape(4,4)
    R = np.empty((4,16),dtype=int)
    mask = np.ones((16,16),dtype=bool)
    for g in range(4):
        keep = r.permutation(np.arange(2,16))[:6]
        u = r.integers(0,15,16)
        R[g] = u+(u>=np.arange(16))
        R[g,keep] = keep
        if collision and g!=3:R[g,0]=R[g,1]=2+g
        if g==3:R[g,0],R[g,1]=2,3
        hidden = r.permutation(16) if g!=3 else np.r_[0,1,r.permutation(np.arange(2,16))]
        for p,invisible in enumerate(hidden.reshape(4,4)):
            mask[rows[g,p],np.argsort(P[p])[invisible]]=False
    y = np.empty((16,16),dtype=int)
    for g in range(4):y[rows[g]]=R[g,P]
    obs = np.where(mask,y,-1)
    assert np.array_equal(verify_tables(obs,rows,P,R),y)
    if collision:
        other = P.copy()
        a,b = np.argsort(P[0])[:2]
        other[0,[a,b]] = other[0,[b,a]]
        y2 = verify_tables(obs,rows,other,R)
        assert (y2!=y).sum()==2
    else:
        y2 = y.copy()
    return obs,y,y2


@pytest.mark.parametrize('collision',[True,False])
def test_witness_preservation_and_relabelling(collision):
    obs,y,y2 = visible_fixture(collision)
    a,meta = solve(obs)
    assert meta['phase']=='resolved'
    i,j = np.indices(y.shape)
    assert a['lower'][i,j,y].all() and a['lower'][i,j,y2].all()
    if collision:assert (a['lower'].sum(2)>1).sum()>=2
    assert np.array_equal(a['upper'],a['lower'])
    r = np.random.default_rng(918)
    rows,cols,colours = (r.permutation(16) for _ in range(3))
    reordered = obs[rows][:,cols]
    b,status = solve(np.where(reordered<0,-1,colours[reordered]))
    assert status['phase']=='resolved'
    for key in ('local','upper','lower'):
        assert np.array_equal(a[key][rows][:,cols],b[key][:,:,colours])


@pytest.mark.parametrize('bound',[dict(nodes=0),dict(seconds=0),dict(partitions=0)])
def test_timeout_never_certifies_an_unvisited_case(bound):
    obs,_,_ = visible_fixture(False)
    result,meta = solve(obs,**bound)
    assert meta['limit'] and meta['phase']=='local'
    assert result['upper'][obs<0].all() and not result['lower'][obs<0].any()


def test_fixed_points_must_hold_jointly():
    # One constant answer per function can preserve only one input.
    assert latent_names(np.zeros((16,4),int),Budget()) is None

