"""CPU-only tests of frozen-path recomputation and intervention comparability."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ss3_tasks import family_worlds
from ss3_parent_swap import (ARM,CELL,Compact,annotate,check_saved,contrasts,infer,intervene,
                             mix,primary_weights,secondary_weights,summarize)


@pytest.fixture
def head():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7601)
        model = Compact(ARM)
        with torch.no_grad():
            model.private.normal_(std=.1)
        return model.requires_grad_(False).eval()


def official(m,prefix,names):
    """Capture the actual outputs in the same order as transfer/s3_route.py."""
    values = []
    def keep(module,args,out):
        if out.ndim==3 and out.shape[0]==4 and out.shape[1]>16:
            values.append(out.detach().softmax(-1).transpose(0,1))
    handle = m.pred.register_forward_hook(keep)
    try:out = m(prefix,names)
    finally:handle.remove()
    assert len(values)==1
    prob = (values[0]*out['soft_routes'][:,:4,None]).sum(1)
    return out,prob


def test_replay_and_each_old_source_recomputed(head):
    r = torch.Generator().manual_seed(2901)
    prefix = torch.randn(31,96,generator=r)
    names = torch.randint(4,20,(31,),generator=r)
    old,new=torch.arange(4),torch.arange(4,20)
    data,_ = intervene(head,prefix,names,old,new)
    out,f = official(head,prefix,names)
    torch.testing.assert_close(data['feed'][:,0],f)
    torch.testing.assert_close(data['final'][:,0,0],out['logits'].log_softmax(-1))
    torch.testing.assert_close(data['base'][:,0,0],out['coarse'].log_softmax(-1))
    for i,source in enumerate(old):
        _,fp = official(head,prefix,source.expand(len(prefix)))
        torch.testing.assert_close(data['feed'][:,1+i],fp)
    assert data['corr'].abs().max()>.01
    assert not head.training and int(head.examples)==0
    assert not torch.cuda.is_initialized()


def test_exchange_keeps_original_bypass_and_beta():
    f = torch.tensor([[.8,.2]])
    feed = torch.tensor([[[.8,.2],[.1,.9]]])
    # First transform is identity, second inverts the two colours.
    T = torch.stack([torch.eye(2),torch.eye(2).flip(1)])
    # Target revises 20%, donor would revise 90% on its own. Only the
    # transform may change. The bypass must never become the donor's f.
    w = torch.tensor([[.2,0.]])
    other = torch.tensor([[0.,.9],[.7,0.],[0.,0.]])
    output,mass = mix(feed,f,torch.tensor([.8]),w,other,T)
    torch.testing.assert_close(mass,torch.tensor([.9,.7,0.]))
    torch.testing.assert_close(output[0,:,0],.8*f+.2*feed[0])
    torch.testing.assert_close(output[0,:,1],.8*f+.2*feed[0].flip(1))
    torch.testing.assert_close(output[0,:,2],output[0,:,0])
    unchanged,_ = mix(feed,f,torch.tensor([1.]),w*0,other,T)
    torch.testing.assert_close(unchanged,f.expand_as(unchanged))


def test_route_ties_and_confidence_matching():
    feed = np.array([[[.2,.8],[.8,.2],[.2,.8],[.95,.05],[.5,.5]]])
    true = np.array([[True,False,False,False]])
    controls,matched,mask = primary_weights(feed,np.array([[0.,1.,1.,0.]]),true)
    np.testing.assert_allclose(controls['route'][0],[0,0,.5,.5,0])
    np.testing.assert_allclose(controls['wrong'][0],[0,0,1/3,1/3,1/3])
    np.testing.assert_allclose(controls['random'][0],[0,.25,.25,.25,.25])
    np.testing.assert_allclose(matched['wrong'][0],[0,0,1,0,0])
    assert mask.tolist()==[[False,True,False,False]]


def test_secondary_balances_each_other_parent_and_rejects_missing_pairs():
    p,g = np.arange(4).repeat(4),np.tile(np.arange(4),4)
    good = np.ones((3,16),bool)
    good[1,4] = False       # parent 1 lacks the same function
    good[1,9:12] = False    # parent 2 lacks an alternative function
    good[1,14:16] = False   # parent 3 has only one alternative
    good[2,:] = False
    w,n = secondary_weights(np.zeros(3,int),np.zeros(3,int),p,g,good)
    np.testing.assert_array_equal(n,[3,1,0])
    np.testing.assert_allclose(w['same'][0,1:],[1/3 if a!=0 and b==0 else 0 for a,b in zip(p,g)])
    np.testing.assert_allclose(w['wrong'][0,1:],[1/9 if a!=0 and b!=0 else 0 for a,b in zip(p,g)])
    assert w['wrong'][1,14]==w['same'][1,13]==1
    assert all(v[2].sum()==0 for v in w.values())


def test_score_only_after_frozen_prediction_and_detect_archive_corruption(head,tmp_path):
    world = family_worlds(913)[0]
    mask = world['target'][:,None]&~world['allowed']
    a,x = np.where(mask)
    a,x = np.repeat(a+4,32),np.repeat(x,32)
    world.update(test_plan=a,test_raw=x)
    old,new = [np.sort(v) for v in (world['names'][:4],world['names'][4:])]
    names = torch.from_numpy(world['names'][a])
    prefix = torch.randn(len(x),96,generator=torch.Generator().manual_seed(90))
    arrays,_ = infer(head,prefix,names,torch.from_numpy(old),torch.from_numpy(new))
    old_out,prob = official(head,prefix,names)
    store = dict(soft_routes=old_out['soft_routes'].half().numpy(),
                 direct=old_out['direct'].half().numpy())
    y = world[CELL][a,x]
    z = world['bases'][world['p'][a-4],x]
    for k,lbl,score in [('',y,old_out['logits']),('base_',y,old_out['coarse']),('coarse_',z,prob.log())]:
        store[k+'pred']=score.argmax(1).numpy()
        store[k+'nll']=F.cross_entropy(score,torch.from_numpy(lbl),reduction='none').numpy()
    rows,report = annotate(arrays,store,world,np.arange(len(x)),old,new,9130,tmp_path/'scores.npz')
    assert report['n_swapped']==512 and report['ties']==0
    assert len(rows)==3*(5+3+9+9)
    raw,by_family,summary=summarize(rows)
    frame=contrasts(by_family)
    assert np.all(frame['families'].to_numpy()==1)
    assert (raw[raw.group=='all'].total==512).all()
    assert summary.loc[('all','first','same','self'),'source_p_hit']==1
    assert summary.loc[('all','first','random','self'),'source_p_hit']==.25
    assert summary.loc[('all','first','wrong','self'),'source_p_hit']==0
    with np.load(tmp_path/'scores.npz') as data:
        assert (data['coverage']==3).all()
        assert data['final_nll'].shape==(512,5,17)
        ok = data['final_pred'][:,0,0]==y
        assert abs(summary.loc[('all','first','self','self'),'accuracy']-ok.mean())<1e-7
    store['nll'][0]+=1.
    with pytest.raises(AssertionError):check_saved(arrays,store,np.arange(len(x)),y,z)

