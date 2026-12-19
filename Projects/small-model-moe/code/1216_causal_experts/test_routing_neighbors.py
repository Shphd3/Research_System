"""Keep every counterfactual prefix matched without looking at the next word."""
import numpy as np
import torch,pytest
from routing_neighbors import donors,neighbors
from topk_sae import TopKSAE

def test_routing_neighbors():
    x=np.repeat(np.arange(99)[:,None],5,axis=1)
    x[:80,2]=77;x[:8,3]=4
    a=donors(x,steps=[2,3])
    x[:,4]+=5
    assert np.array_equal(a,donors(x,steps=[2,3]))
    assert np.all(a[1]==-1)
    assert np.all(a[0,80:]==-1)
    ok=a[0,:80]
    assert np.max(ok)<80 and np.min(ok)>=0
    assert np.all(np.arange(80)[:,None]!=ok) and np.all(np.diff(np.sort(ok,axis=-1),axis=-1)>0)
    h=torch.randn((2,99,42));v=torch.randn((2,99,4))
    got,info=neighbors(h,v,torch.as_tensor(a.astype('int64')),torch.zeros(42),{'sae':TopKSAE(42,64,8)})
    for k,d in got.items():
        assert torch.all(d[1]==-1)
        assert np.all((d[0,:80].numpy()[:,None]==ok).any(1))
    for row in range(80):
        q=ok[row]
        def cs(x,j):
            return torch.cosine_similarity(x[0,j],x[0,row],dim=-1)
        best=q[cs(h,q).argmax()]
        assert got['hidden'][0,row]==best and got['centered'][0,row]==best

