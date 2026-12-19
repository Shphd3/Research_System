"""Regression tests for synthetic causality, reachability, ablations and gradient credit."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from ss_tasks import CELLS,isolated,audit_isolated,rng
from ss_compose import compose,audit
from ss_certify import solve
from ss_model import build,MODES
from ss_likelihood import Marginal,ARMS


@pytest.mark.parametrize('w',[34991,34992,34993,34994])
def test_independent_changes(w):
    v = isolated(w)
    audit_isolated(v)
    t = compose(w)
    n = audit(t)['composition']
    for q in n.values():
        assert q['held_pass']==16 and q['seen_pass']==48
    for c in CELLS:
        # The oracle has no latent arguments. Rename both labels and policies,
        # then permute input positions. It must reconstruct the same answer.
        r = rng(w,1107)
        labels = r.permutation(16)
        rows,cols = r.permutation(16),r.permutation(16)
        true = labels[t[c][4:]][rows][:,cols]
        seen = t['allowed'][rows][:,cols]
        obs = np.where(seen,true,-1)
        answer,q = solve(obs)
        assert q['unique']==64
        np.testing.assert_array_equal(answer[~seen],true[~seen])
        assert (answer[seen]==-1).all()


def test_no_true_parent_input():
    t = compose(36700)
    seen = t['allowed']
    oracle = [solve(np.where(seen,t[c][4:],-1))[0] for c in CELLS]
    t['p'][:] = 0
    t['g'][:] = 0
    t['bases'][:] = -1
    t['delta'][:] = -1
    t['symbols'][:] = -1
    for c,original in zip(CELLS,oracle):
        actual,_ = solve(np.where(seen,t[c][4:],-1))
        np.testing.assert_array_equal(original,actual)


def test_counterexample_rejected():
    v = isolated(33443)
    v['c1n1'][4,0] = (1+v['c1n1'][4,0])%16
    with pytest.raises(AssertionError): audit_isolated(v)


def test_full_residual_reference():
    torch.manual_seed(89)
    a = build('all_residual')
    x,z = torch.randn(19,64),torch.randn(19,64)
    b = a.bank
    o = b(x,z)
    first = F.gelu(x@b.w1[0])@b.w2[0]
    vals = [first]
    for i in range(1,8):
        vals.append(F.gelu((x+first)@b.w1[i])@b.w2[i])
    torch.testing.assert_close((o['weights'][:,:,None]*torch.stack(vals,1)).sum(1),o['delta'])


def test_origin_and_budget():
    ref = None
    for mode in (*MODES,*ARMS):
        torch.manual_seed(19)
        b = build(mode)
        assert b.budget()['total']==74752
        if ref is None: ref = b.state_dict()
        for key,v in b.state_dict().items():
            torch.testing.assert_close(v,ref[key],atol=0.,rtol=0.)


@pytest.mark.parametrize('arm',ARMS)
def test_prediction_without_teacher(arm):
    torch.manual_seed(11)
    m = build(arm)
    x = torch.randn(53,96)
    names = torch.arange(53)%20
    a = m(x,names)
    loss = F.cross_entropy(a['logits'],torch.randint(16,(53,))) + .01*a['aux']
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    b = m.eval()(x,names)
    torch.testing.assert_close(a['logits'],b['logits'])
    for key in ('logits','hard_logits'):
        torch.testing.assert_close(b[key].exp().sum(1),torch.ones(len(x)))
    for i in range(20):
        chosen = b['soft_routes'][names==i]
        torch.testing.assert_close(chosen,chosen[:1].expand_as(chosen))


def test_gate_changes_only_backward():
    torch.manual_seed(91)
    x,z,y = torch.randn(75,96),torch.arange(75)%20,torch.arange(75)%16
    a,b = [Marginal(mode) for mode in ('serial_prob','pause')]
    with torch.no_grad():
        a.bank.refine.weight.zero_()
        b.load_state_dict(a.state_dict())
    left,right = a(x,z),b(x,z)
    torch.testing.assert_close(left['logits'],right['logits'],atol=0.,rtol=0.)
    for out in [left,right]: F.cross_entropy(out['logits'],y).backward()
    for w in ('w1','w2'):
        la,lb = [getattr(m.bank,w).grad for m in (a,b)]
        torch.testing.assert_close(la[:4],lb[:4])
        assert la[4:].abs().sum()>0 and lb[4:].abs().sum()==0
    torch.testing.assert_close(a.bank.router.weight.grad,b.bank.router.weight.grad)
    torch.testing.assert_close(a.bank.refine.weight.grad,b.bank.refine.weight.grad)



@pytest.mark.parametrize('arm',['serial_cap_joint','serial_cap_stop_joint','pause_joint'])
def test_enumerated_group_likelihood_and_phase_independent_forward(arm):
    from ss_group import raw_loss
    torch.manual_seed(78110)
    names = torch.tensor([0,3,1,1,3,0,3,1,3,4,2])
    target = torch.arange(len(names))%16
    x = torch.randn(len(names),96)
    module = build(arm).double().float()
    out = module(x,names)
    soft,par,R,gate = out['signals']
    total = 0.
    for n in names.unique():
        rows = torch.nonzero(names==n).flatten()
        value = 0.
        for p in range(4):
            for g in range(4):
                part = soft[rows[0],0,p]*soft[rows[0],1,g]
                for i in rows:
                    direct = par[p,i,target[i]]
                    changed = par[p,i]@R[g,:,target[i]]
                    part = part*(gate[i,g]*direct+(1-gate[i,g])*changed)
                value = value+part
        total -= value.log()
    torch.testing.assert_close(raw_loss(arm,out,names,target),total/len(names))
    m = build('serial_cap' if arm.startswith('serial') else 'pause')
    m.load_state_dict(module.state_dict())
    torch.testing.assert_close(module.eval()(x,names)['logits'],m.eval()(x,names)['logits'])



def test_counterfactual_swaps_with_known_functions():
    from ss_swap import summaries,score_perm
    v = compose(36705)
    p = v['p']
    src = v['bases'][1,p]
    y = v['c1n1'][4:]
    R = v['delta'][1]
    native = np.ones((16,16,3))
    native[:,:,1] = 0.
    def tensors(q):
        c = (q==y[:,None]).astype(float)
        return np.stack((c,1.-c,c),2+1)
    early = tensors(np.stack([r[src] for r in R]))
    old = tensors(np.stack([r[v['bases'][1]] for r in R]))
    late = tensors(np.stack([np.stack([r[x] for r in R]) for x in src]))
    for branch in ['first_alias','first_old','second','second_all']:
        row,draws = summaries(v,'c1n1',native,early,old,late,'modified',branch)
        assert row['slots']==48 and row['matched']>0
        assert row['right']==1 and row['right_kept']==1
        if branch.startswith('second'):
            assert row['wrong']==0.
        assert abs(draws.mean())<1.e-9 and np.isclose(draws[0],draws.max())
    # A comparison independent of the selected donor has identically zero effect.
    n = np.ones_like
    row,draws = summaries(v,'c1n1',native,n(early),n(old),n(late),'modified','second')
    assert row['gain']==0 and (draws==0).all()

