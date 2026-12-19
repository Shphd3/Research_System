import torch,numpy as np,pytest
from transfer import create
from functional_test import relevant,choose,directions,pairs,summarize

def test_pair_sides_counts():
    dom=np.array([[0,0,2],[2,1,2],[1,0,2],[2,1,2],[0,1,2],[2,0,2]],dtype=np.int8)
    sw=np.arange(18).reshape(6,3)[[1,0,3,2,5,4]]
    selected=choose(dom,sw)
    assert selected==dict(a=0,b=1,n=3)
    keep=relevant(dom,sw,selected)
    assert keep[:,1].all() and not keep[:,::2].any()

@pytest.mark.parametrize('a',['study_select_4_16_gridpast1','operator_gated_both_unit_4_16_gridpast1','queries_sig_diff_4_16_gridpast1'])
def test_direction_control(a):
    torch.manual_seed(336)
    model=create(a,dim=32,layers=2,heads=4,rank=16,vocab=43,span=31)
    x=torch.randint(43,(8,31))
    keep=(x%5==0)
    with torch.no_grad():
        p,new,di=model.traces(x)
        original,p1,p2,r1,r2=directions(model,di,keep,[1,3])
    torch.testing.assert_close((p[0][keep]+original).log_softmax(-1),new[0][keep])
    for v,q in ((p1,r1),(p2,r2)):
        torch.testing.assert_close(q.std(-1,correction=0),original.std(-1,correction=0))
        assert torch.all((v*q).sum(-1)>0)

def test_recipients_only_side_averages():
    data=dict(doc=np.array([0,0,1,1]),dom=np.array([0,1,0,1]),tail=np.ones(4,dtype=bool),
              both_first=np.zeros(4,dtype=bool),loss=np.array([[1,1,3,4,1,3],[1,1,5,3,2,4]]*2))
    rows=summarize(data,np.ones((10,2)),2,dict(a=0,b=1,n=2),'model','trial')
    assert [r['delta'] for r in rows if r['subset']=='all']==[1,2,2,-2]
    assert all(not r['eligible'] for r in rows)
