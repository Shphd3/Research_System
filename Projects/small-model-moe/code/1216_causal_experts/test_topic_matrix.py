"""Independent checks on the factorial data and initialization for matched comparisons."""
import numpy as np
from types import SimpleNamespace
import json,pytest,torch
import train
from topic_data import disjoint,index,mix_ids,validate_plans,BACKGROUND

def test_substring_guards():
    rng=np.random.default_rng(713)
    x=rng.integers(8192,size=(4,257),dtype=np.uint16)
    y=rng.integers(8192,size=(4,257),dtype=np.uint16)
    y[1,129:161]=x[0,:32]
    y[2,-32:]=x[1,14:46]
    y[3,:31]=x[2,:31]
    assert disjoint(y,index(x)).tolist()==[True,False,False,True]

def test_intervention_denominators():
    plans,items=mix_ids(4096)
    validate_plans(plans,items,4096)
    assert plans.shape==(9,76544)
    for i in range(9):
        blocks=plans[i,BACKGROUND:]
        assert len(blocks)==11008
        q=np.bincount((blocks-BACKGROUND)//4096,minlength=9).reshape(3,3)
        assert sorted(q.sum(1))==[256,5376,5376]
        assert (q==256).sum()==3 and (q==1024).sum()==2 and (q==4096).sum()==2
        for p in range(3):
            t=(p+i//3)%3
            assert q[p,t]==256 and q[p].sum()==(256 if p==i%3 else 5376)

def test_wiki_initialization_matches(monkeypatch,tmp_path):
    monkeypatch.setattr(train,'ROOT',tmp_path)
    d=tmp_path/'toy';d.mkdir()
    (d/'manifest.json').write_text(json.dumps(dict(kind='text',train=32,vocab=128,span=8,wiki_plans=9)))
    args=SimpleNamespace(rows=0,rank=0,smoke=False,batch=4,lr=None,dim=32,heads=4,layers=2,dev=0,epochs=1,stats=True)
    bank=np.arange(64*9).reshape(64,9).astype('uint16')%127
    plan=np.stack([np.r_[np.arange(16),i+16+np.arange(16)]for i in range(9)])
    np.save(d/'train.npy',bank);np.save(d/'plans.npy',plan)
    seen=[]
    for i in range(9):
        c=train.config('toy','dense',7310+i,args)
        assert c['seed']==7310+i and c['trial_seed']==731 and c['wiki_case']==i
        x,incs,_=train.prepare(c,'cpu')
        order=np.random.default_rng(700731).permutation(32)
        assert np.array_equal(x.numpy(),bank[plan[i,order]]) and sum(incs)==256
        torch.manual_seed(c['trial_seed'])
        from transfer import create
        m=create(**c['arch']);seen.append(torch.cat([p.detach().flatten()for p in m.parameters()]))
    assert all(torch.equal(seen[0],p) for p in seen[1:])
    with pytest.raises(ValueError):train.config('toy','dense',7319,args)

