"""SS3 holds target answers fixed. No old-policy readout or grouping is exposed.

A family contains four exchangeable worlds. Its models must never share
learnt state. Aggregate inference at the level of independently drawn families.
"""
import argparse
from itertools import product
import shutil

from ss_tasks import *

KEPT = 6
KIND = 'paired_transfer'


def family_inputs(family):
    # Nothing here depends on labels of the downstream transformations.
    p = np.repeat(np.arange(4),4)
    g = np.tile(np.arange(4),4)
    target_parent = rng(family,601).permutation(4)
    target = (p==target_parent[g])
    shift = (p-target_parent[g])%4
    names = rng(family,602).permutation(20)
    P = np.stack([rng(family,610+i).permutation(16) for i in range(4)])
    shadow = np.stack([rng(family,620+i).permutation(16) for i in range(4)])
    assert len(np.unique(np.r_[P,shadow],axis=0))==8
    # For each function draw independent, exchangeable sets of hidden
    # intermediate inputs. Require at least two other parents to demonstrate
    # every entry needed by a target. Distinct p use independent permutations
    # back to surface arguments. There is no common visible omission pattern.
    omitted = np.empty((16,16),bool)
    for k in range(4):
        r = rng(family,630+k)
        for _ in range(10000):
            miss = np.stack([r.permutation(16)<4 for _ in range(4)])
            if miss.sum(0).max()<=2: break
        else:
            raise AssertionError('Could not construct a training bridge')
        omitted[g==k] = miss
    allowed = ~np.take_along_axis(omitted,P[p],axis=1)
    assert (allowed.sum(1)==12).all()
    return dict(names=names,p=p,g=g,target=target,target_parent=target_parent,
                shift=shift,bases=P,shadow=shadow,allowed=allowed,
                split=np.zeros(16,int))


def random_change(family,sibling,g):
    # Fixed number of passthroughs. Every other output is an independent
    # draw among the 15 *different* words. Collisions are allowed throughout.
    r = rng(family,700+sibling*4+g)
    keep = r.permutation(16)<KEPT
    z = np.arange(16)
    u = r.integers(0,15,size=16)
    return np.where(keep,z,u+(u>=z))


def family_worlds(family):
    fixed = family_inputs(family)
    p,g = fixed['p'],fixed['g']
    changes = np.array([[random_change(family,b,k) for k in range(4)] for b in range(4)])
    assert ((changes==np.arange(16)).sum(2)==KEPT).all()
    worlds = []
    for b in range(4):
        q = np.stack([(b+fixed['shift'])%4,np.full(16,b)])
        delta = changes[q,g[None,:]]
        z = fixed['bases'][p]
        v = dict(**fixed,family=np.array(family),sibling=np.array(b),delta=delta,supplier=q)
        for cell in CELLS:
            c,n = int(cell[1]),int(cell[3])
            y = np.take_along_axis(delta[c],z,axis=1)
            v[cell] = np.r_[v['bases'] if n else v['shadow'],y]
            v['role_'+cell] = np.r_[np.zeros((4,16),int),(z!=y).astype(int)]
        worlds.append(v)
    return worlds


def schedule3(family,v,raw,held):
    # Reuse the SS2 clock and surface shuffling. No class-count assertion on
    # new answers, which are intentionally free to repeat within each alias.
    r = rng(family,301)
    tail = np.stack(np.where(v['allowed']),1)+np.array([4,0])
    old = np.stack(np.where(np.ones((4,16),bool)),1)
    def epoch(n):return r.permutation(np.tile(old,(n,1)),axis=0)
    mixed = []
    for _ in range(EXPOSURES[-1]):
        fresh = r.permutation(tail).reshape(STEPS_PER,-1,2)
        past = epoch((BATCH*STEPS_PER-len(tail))//len(old)).reshape(STEPS_PER,-1,2)
        mixed.extend(r.permutation(np.r_[a,b]) for a,b in zip(fresh,past))
    pairs = np.concatenate([epoch(WARM*BATCH//len(old)),*mixed,epoch((END-JOINT)*BATCH//len(old))])
    assert pairs.shape==(END*BATCH,2)
    plan,x = pairs.T
    rows = np.empty_like(x)
    for i in range(16):
        pool = r.permutation(np.flatnonzero(raw==i))
        ix = np.flatnonzero(x==i)
        assert len(pool)>=len(ix),('reader pool exhausted',i,len(pool),len(ix))
        rows[ix] = pool[:len(ix)]
    assert len(np.unique(rows))==len(rows) and (raw[rows]==x).all()
    test = np.stack([r.permutation(np.flatnonzero(held==i))[:N_TEST] for i in range(16)])
    test_row = np.r_[np.tile(np.arange(len(held)),4),np.tile(test.ravel(),16)]
    test_name = np.r_[np.repeat(np.arange(4),len(held)),np.repeat(np.arange(4,20),test.size)]
    assert (plan[:WARM*BATCH]<4).all() and (plan[JOINT*BATCH:]<4).all()
    assert ((plan[WARM*BATCH:JOINT*BATCH].reshape(-1,BATCH)>=4).sum(1)==24).all()
    for i in range(16):
        start = (WARM+i*STEPS_PER)*BATCH
        run = pairs[start:start+STEPS_PER*BATCH]
        counts = np.zeros((20,16),int)
        np.add.at(counts,tuple(run.T),1)
        assert (counts[:4]==13).all() and (counts[4:]==v['allowed']).all()
    return dict(train_rows=rows,train_plan=plan,train_raw=x,
                test_rows=test_row,test_plan=test_name,test_raw=held[test_row])


def audit_family(worlds):
    ref = worlds[0]
    target,p,g = ref['target'],ref['p'],ref['g']
    assert len(worlds)==4 and np.array_equal(np.sort(ref['names']),np.arange(20))
    assert np.array_equal(np.sort(p[target]),np.arange(4))
    assert np.array_equal(np.sort(g[target]),np.arange(4))
    assert not np.any(ref['shift'][target]) and np.all(ref['shift'][~target])
    assert all(np.array_equal(np.sort(t,axis=1),np.tile(np.arange(16),(4,1)))
               for t in (ref['bases'],ref['shadow']))
    observed_z = np.take_along_axis(ref['allowed'],np.argsort(ref['bases'][p],axis=1),axis=1)
    cover = np.stack([observed_z[g==k].sum(0) for k in range(4)])
    assert cover.min()>=2
    records = []
    for b,v in enumerate(worlds):
        for name in ['p','g','bases','shadow','target','target_parent','names','shift','allowed']:
            assert np.array_equal(v[name],ref[name])
        assert np.array_equal(v['supplier'][1],np.repeat(b,16))
        assert all(np.array_equal(np.sort(v['supplier'][0,g==k]),np.arange(4)) for k in range(4))
        assert (v['delta'][0,target]==v['delta'][1,target]).all()
        assert len(np.unique(v['delta'][0],axis=0))==16
        assert len(np.unique(v['delta'][1],axis=0))==4
        assert all((v['delta'][1,g==k]==v['delta'][1,np.flatnonzero(g==k)[0]]).all()
                   for k in range(4))
        assert ((v['delta']==np.arange(16)).sum(2)==KEPT).all()
        for name in CELLS:
            c,n = int(name[1]),int(name[3])
            t = v[name]
            assert np.array_equal(t[4:],v[f'c{c}n0'][4:])
            assert np.array_equal(t[:4],v['bases'] if n else v['shadow'])
            assert np.array_equal(t[4:][target],v['c0n0'][4:][target])
            early = v['bases'][p]
            assert np.array_equal(v['delta'][c,np.arange(16)[:,None],early],t[4:])
            assert np.array_equal(early!=t[4:],v['role_'+name][4:])
        changed = v['role_c1n1'][4:].astype(bool)
        needed = target[:,None]&~v['allowed']
        assert needed.sum()==16
        certificates = 0
        # Independent C- witnesses. Each query uses a different y0 within its
        # alias. No other row uses this transform. Change a held entry to any
        # of 15 values without violating k, observations, or other alias rows.
        for i,x in zip(*np.where(needed&changed)):
            u = v['bases'][p[i],x]
            alt = np.repeat(v['delta'][0,i][None,:],15,axis=0)
            alt[:,u] = np.delete(np.arange(16),u)
            assert ((alt==np.arange(16)).sum(1)==KEPT).all()
            view = v['allowed'][i]
            assert (alt[:,v['bases'][p[i],view]]==v['c0n0'][i+4,view]).all()
            assert np.unique(alt[:,u]).size==15
            certificates+=1
        priors = cover[g][:,np.arange(16)]
        donor_counts = priors[np.arange(16)[:,None],v['bases'][p]][needed]
        assert (donor_counts>=2).all()
        records.append(dict(held=16,held_modified=int((needed&changed).sum()),private_witnesses=certificates,
                            witness_alternatives=15,seen_modified=int((target[:,None]&v['allowed']&changed).sum()),
                            donor_min=int(donor_counts.min()),donor_counts=donor_counts.tolist(),
                            overlap_old_shadow=int((v['bases']==v['shadow']).sum()),
                            old_row_shortcut_valid=int(((np.sort(v['c1n1'][4:],axis=1)==np.arange(16)).all(1)).sum()),
                            target_visible_distinct=[int(np.unique(v['c1n1'][4+i,v['allowed'][i]]).size)
                                                     for i in np.flatnonzero(target)]))
    # Match each *individual* name/argument histogram, not just the pooled
    # histogram. Since schedule is common, this also matches by step and text.
    for n in (0,1):
        observed = [np.stack([v[f'c{c}n{n}'] for v in worlds]) for c in (0,1)]
        assert np.array_equal(np.sort(observed[0],axis=0),np.sort(observed[1],axis=0))
    return records


def prepare3(tag,families,split='development'):
    assert tag.isidentifier() and len(families)==len(set(families))>0
    sub = 'inputs/'+tag
    dest = ROOT/sub
    dest.mkdir(parents=True)
    strict(['um1217_inputs_ss_reader','um1217_u53'],dest/'access.json')
    source = ROOT/'inputs/ss_reader'
    reader = verify('inputs/ss_reader')
    items = []
    for family in families:
        worlds = family_worlds(family)
        audits = audit_family(worlds)
        lector = SOURCE[family%len(SOURCE)]
        with np.load(source/f'w{lector}.npz') as acts:
            path = schedule3(family,worlds[0],acts['raw'],acts['held'])
        for b,v in enumerate(worlds):
            w = family*10+b
            v.update(path)
            f = dest/f'w{w}.npz'
            np.savez_compressed(f,**v)
            items.append(dict(w=w,family=family,sibling=b,lector=lector,audit=audits[b],sha=sha(f),
                              train=digest(v['train_rows'],v['names'][v['train_plan']]),
                              test=digest(v['test_rows'],v['names'][v['test_plan']]),
                              targets={c:digest(v[c][v['train_plan'],v['train_raw']]) for c in CELLS}))
            print('world',w,items[-1]['train'][:12],items[-1]['test'][:12],
                  'held modified',audits[b]['held_modified'],flush=True)
        assert len({u['train'] for u in items[-4:]})==len({u['test'] for u in items[-4:]})==1
    for file in ['sources.py','ss_tasks.py','ss3_tasks.py']:
        shutil.copyfile(HERE/file,dest/file)
    seal(dest,dict(id='um1217_inputs_'+tag,kind=KIND,reader=sha(source/'manifest.json'),
                   reader_id=reader['id'],records=items,families=list(families),siblings=4,
                   steps=END,batch=BATCH,snapshots=list(GRID),exposure=list(EXPOSURES),
                   k=KEPT,split=split,match='per-name, per-argument, per-step within a family'))
    register(sub)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('start',type=int)
    parser.add_argument('count',type=int)
    parser.add_argument('--split',choices=['development','confirmation'],default='development')
    args = parser.parse_args()
    prepare3(args.tag,list(range(args.start,args.start+args.count)),args.split)

