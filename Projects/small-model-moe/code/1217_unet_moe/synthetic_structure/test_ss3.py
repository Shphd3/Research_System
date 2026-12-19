"""No training. Verify the observable summaries, generator interventions and support."""
from pathlib import Path
import numpy as np
import pytest

from ss3_tasks import *
from ss3_audit import infer
from ss_shortcuts import summaries,solve


@pytest.mark.parametrize('family',[36001,36002])
def test_observational_recovery_and_visible_target_invariance(family):
    d = ROOT/'inputs/ss_d3'
    worlds = family_worlds(family)
    audits = audit_family(worlds)
    for i,(v,proof) in enumerate(zip(worlds,audits)):
        w = family*10+i
        with np.load(d/f'w{w}.npz') as st:
            for key,val in v.items():
                np.testing.assert_array_equal(st[key],val)
            with np.load(ROOT/'inputs/ss_reader'/f'w{82400+family%3}.npz') as reader:
                path = schedule3(family,v,reader['raw'],reader['held'])
                for key,value in path.items():
                    np.testing.assert_array_equal(st[key],value)
            for cell in CELLS:
                # Never compare outputs to the old table under N-.
                name,x = st['train_plan'],st['train_raw']
                is_target = (name>=4)&st['target'][name-4]
                y = st[cell][name,x]
                reference = st['c1n1'][name,x]
                assert (y[is_target]==reference[is_target]).all()
                assert np.all(st['allowed'][name[is_target]-4,x[is_target]])
                assert is_target.sum()==768
        assert proof['private_witnesses']==proof['held_modified']
        # Erase hidden indexing, including the names' natural assignment order.
        r = rng(w,800)
        parents = r.permutation(4)
        shuffle = r.permutation(16)
        t = v['c1n1'][4:][shuffle]
        mask = v['allowed'][shuffle]
        obs = np.r_[v['c1n1'][parents],np.where(mask,t,-1)]
        output,metadata,_ = infer(obs)
        assert metadata['unique_parent']==16
        assert (output[~mask]==t[~mask]).all()


def test_reject_uncontrolled_target_changes():
    worlds = family_worlds(36001)
    a = np.flatnonzero(worlds[1]['target'])[0]
    worlds[1]['c0n1'][a+4,9] ^= 1
    with pytest.raises(AssertionError): audit_family(worlds)


def test_private_branch_has_no_shared_function_index():
    for family in [36001,36002]:
        worlds = family_worlds(family)
        for v in worlds:
            b = int(v['sibling'])
            attachments = list(zip(v['supplier'][0],v['g']))
            assert len(set(attachments))==16
            for i,(s,k) in enumerate(attachments):
                assert (s==b)==v['target'][i]
                if not v['target'][i]:
                    assert np.any(v['delta'][0,i]!=v['delta'][1,i])


def test_marginal_shortcut_requires_no_old_answers_or_parents():
    with np.load(ROOT/'certificates/ss_v2/w35101_c0n0.npz') as f:
        obs,actual = f['visible'],f['actual']
    missing,counts,holes = summaries(obs)
    # Reordering the four omitted words does not change the pool.
    a,meta = solve(missing,counts,holes)
    b,_ = solve(missing[:,::-1],counts,holes)
    for key in a:
        assert (a[key]==b[key]).all()
    assert meta['partitions']==1
    assert np.take_along_axis(a['complete'],actual[:,:,None],axis=2)[:,:,0][holes].all()


def test_confirmed_data_never_changes_observed_rows():
    for tag in ['ss_d3','ss_v3']:
        f = read(ROOT/'inputs'/tag/'manifest.json')
        audit = read(ROOT/'certificates'/tag/'report.json')
        for family in f['families']:
            children = [x for x in f['records'] if x['family']==family]
            assert len(children)==4
            assert len({x['train'] for x in children})==1
            assert len({x['test'] for x in children})==1
        for a in audit:
            if a['cell']=='c1n1':
                assert a['correct_targets']==16 and a['correct_modified']==a['target_modified']
        assert len(audit)==4*len(f['records'])

