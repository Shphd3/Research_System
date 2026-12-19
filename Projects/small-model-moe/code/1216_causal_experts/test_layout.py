from vary_layout import mix_rows
import data_story as ds
import numpy as np

def test_layout():
    a,m,_=ds._generate_paired_split(150,41,ds.build_vocab()[1],np.random.default_rng(1),set())
    b,n,p=mix_rows(a,m,321,True,'short')
    assert np.array_equal(a,b) and np.array_equal(m,n) and not p.any()
    c,l,q=mix_rows(a,m,987,True,'long')
    assert np.array_equal(q.sum(1),4*(m[:,0]>0))
    assert np.array_equal(c[m[:,0]==0],b[m[:,0]==0])
    d,u,s=mix_rows(a,m,757,True,'eval')
    e,v,t=mix_rows(a,m,757,True,'different')
    assert np.array_equal(u,v) and np.array_equal(s,t)
    assert np.sum(d!=e)==s.sum() and 0<s.sum()<q.sum()

