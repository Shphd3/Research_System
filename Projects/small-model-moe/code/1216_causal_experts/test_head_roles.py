import numpy as np
from head_roles import strata,terms,choose,judge

def test_left_match_pairing():
    x=np.array([[0,2,8,1,2,8,7,8],[0,2,8,1,3,8,8,3],[0,2,9,1,2,9,8,8],
                  [0,1,9,2,3,9,1,7],[8,2,2,7,3,8,2,4]])
    groups=np.zeros(10,dtype=int);groups[-2:]=4
    z=strata(x,groups)
    assert sorted(z['targets'].tolist())==[8,9]
    assert z['pairs'].tolist()==[[4,18],[11,25]]
    assert z['types']==2

def test_double_dissociation():
    p=np.array([[.3,.55,.05,.05,.05],[.3,.05,.55,.05,.05]])
    q=np.array([[.1,.8,.05,.05,.05],[.1,.05,.8,.05,.05]])
    data=np.c_[np.log((p*q).sum(-1)),p,q]
    d,full=terms(data,dict(pairs=np.array([[0],[1]])))
    heads=choose(d)
    r=judge(d,heads)
    assert heads==(0,1)
    assert r['delta_a']<0<r['delta_b'] and r['gate_contrast']>0 and r['exchange']>0
    assert full['actual']<full['uniform']

