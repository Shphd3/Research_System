"""Counterfactual pairs. Administrative arrays never enter the forward pass."""
import argparse
from pathlib import Path
import shutil

from sources import *

BATCH = 128
WARM = 256
STEPS_PER = 8
EXPOSURES = (1, 2, 4, 8, 16)
JOINT = WARM + STEPS_PER * EXPOSURES[-1]
END = JOINT + 64
GRID = {WARM: 'old', **{WARM + e * STEPS_PER: f'x{e}' for e in EXPOSURES}, END: 'review'}
CELLS = tuple(f'c{c}n{n}' for c in (0,1) for n in (0,1))
N_TEST = 32


def rng(w, k):
    return np.random.default_rng([int(w), int(k), 371213])


def old_rules(r):
    # Each of the 4 parents has two unseen arguments at positions 6,7.
    # The four held pairs jointly use each value once.
    missing = r.permutation(8).reshape(4,2)
    return np.stack([np.r_[r.permutation(np.setdiff1d(np.arange(8), y)), y] for y in missing])


def specialists(r):
    # Four genuinely distinct maps, with each argument-pair assigned to disjoint
    # output-pairs across maps. Per-row map has uniform permutation marginal.
    yy = r.permutation(8).reshape(4,2)
    c = r.permutation(4)
    b = r.permutation(4)
    out = np.empty((4,4,2),int)
    for g in range(4):
        for k in range(4):
            out[g,k] = r.permutation(yy[(c[g] + b[k]) % 4])
    return out.reshape(4,8)


def isolated(w):
    """Random names, never a compositional prefix for group or family."""
    p = np.repeat(np.arange(4), 4)
    g = np.tile(np.arange(4), 4)
    args = rng(w,0).permutation(16)
    labels = rng(w,1).permutation(16)
    names = rng(w,2).permutation(20)
    old_b = old_rules(rng(w,3))
    old_e = np.stack([rng(w,4+i).permutation(8) for i in range(4)])
    r = rng(w,8)
    while True:
        shadow = old_rules(r)
        if len(np.unique(np.r_[old_b,shadow][:,:6],axis=0))==8:
            break
    r = rng(w,9)
    while True:
        # Every g has 3 demonstrations for every omitted argument. Neither
        # the absence pattern nor p alone identifies g.
        misses = np.stack([r.permutation(4) for _ in range(4)],1)
        if all(1 < np.unique(row).size < 4 for row in misses):
            break
    miss = misses.ravel()
    share = specialists(rng(w,10))
    r = rng(w,11)
    while True:
        private = np.empty((16,8),int)
        for k in range(4):
            # Uniform permutation with a balanced set of omitted labels.
            relabel = np.roll(np.arange(8),-2*(k+1))
            private[miss==k] = old_rules(r)[:,np.argsort(relabel)]
        # A switch of either pair for one task must preserve uniqueness.
        if all((private[a]!=private[b]).sum()>2 for a in range(16) for b in range(a)):
            break
    allowed = np.ones((16,16),bool)
    allowed[:,6:8] = False
    allowed[np.arange(16),8+2*miss] = False
    allowed[np.arange(16),9+2*miss] = False
    split = np.zeros(16,int)
    split[args[8:]] = 1
    table = {}
    for cell in CELLS:
        b = old_b if cell[3]=='1' else shadow
        e = share[g] if cell[1]=='1' else private
        hidden = np.vstack((np.c_[old_b,8+old_e],np.c_[b[p],8+e]))
        table[cell] = labels[hidden[:,np.argsort(args)]]
    return dict(names=names, p=p, g=g, args=args, split=split, miss=miss,
                allowed=allowed[:,np.argsort(args)], **table)


def audit_isolated(v):
    b,e = v['args'].reshape(2,8)
    p,g,seen = v['p'],v['g'],v['allowed']
    assert sorted(v['names'].tolist())==list(range(20))
    assert np.array_equal(np.sort(4*p+g),np.arange(16))
    assert (seen[:,b].sum(1)==6).all() and (seen[:,e].sum(1)==6).all()
    assert (seen[:,b[-2:]].sum(0)==0).all()
    assert all((seen[g==k][:,e].sum(0)==3).all() for k in range(4))
    assert all(np.unique(g[v['miss']==k]).size==4 for k in range(4))
    assert all(np.unique(v['miss'][p==k]).size<4 for k in range(4))
    for cell in CELLS:
        t = v[cell]
        assert (np.sort(t,1)==np.arange(16)).all()
        assert (t[:4]==v['c0n0'][:4]).all()
        assert (t[4:,b]==v[f'c0n{cell[3]}'][4:,b]).all()
        assert (t[4:,e]==v[f'c{cell[1]}n0'][4:,e]).all()
        assert (np.bincount(t[4:][seen])==12).all()
        assert (np.bincount(t[4:][~seen])==4).all()
        # Constructive recovery certificates for the positive controls.
        for a in range(16):
            compatible = np.flatnonzero((t[:4,b[:6]]==t[4+a,b[:6]]).all(1))
            if cell[3]=='1':
                assert compatible.tolist()==[p[a]]
                assert (t[4+a,b]==t[p[a],b]).all()
            else:
                assert not compatible.size
            if cell[1]=='1':
                # A matching function is determined by shared visible data.
                for z in range(16):
                    ix = e[seen[a,e]&seen[z,e]]
                    assert len(ix)>=4
                    assert np.array_equal(t[4+a,ix],t[4+z,ix])==(g[a]==g[z])
                ix = e[~seen[a,e]]
                for i in ix:
                    zs = (g==g[a])&seen[:,i]
                    assert zs.sum()==3 and (t[4:,i][zs]==t[4+a,i]).all()
        assert np.unique(t[4:,e],axis=0).shape[0]==(4 if cell[1]=='1' else 16)
        assert np.unique(t[4:,b],axis=0).shape[0]==4
        # Ambiguity certificates for the negative controls, one switch per pair.
        def switch(rows,ix):
            after = t.copy()
            after[np.ix_(rows+4,ix)] = t[np.ix_(rows+4,ix[::-1])]
            assert (after[:4]==t[:4]).all()
            assert (after[4:][seen]==t[4:][seen]).all()
            assert (after[4:]!=t[4:]).sum()==2*len(rows)
            assert np.unique(after[4:,e],axis=0).shape[0]==(4 if cell[1]=='1' else 16)
            assert np.unique(after[4:,b],axis=0).shape[0]==4
        if cell[3]=='0':
            for k in range(4): switch(np.flatnonzero(p==k), b[-2:])
        if cell[1]=='0':
            for a in range(16): switch(np.array([a]), e[~seen[a,e]])
    return dict(base_exemplars_per_probe=1, modification_exemplars_per_probe=3,
                private_unobserved_switches=16, independent_unobserved_switches=4)


def schedule(w, v, raw, held):
    """No room for class identity or phase flags in the two model inputs."""
    r = rng(w,301)
    tail = np.stack(np.where(v['allowed']),1)+np.array([4,0])
    old = np.stack(np.where(np.ones((4,16),bool)),1)
    def epoch(n):
        return r.permutation(np.tile(old,(n,1)),axis=0)
    mixed = []
    for _ in range(EXPOSURES[-1]):
        u = r.permutation(tail).reshape(STEPS_PER,-1,2)
        past = epoch((BATCH*STEPS_PER-len(tail))//len(old)).reshape(STEPS_PER,-1,2)
        for a,b in zip(u,past):
            mixed.append(r.permutation(np.r_[a,b]))
    pairs = np.concatenate([epoch(WARM*BATCH//len(old)),*mixed,epoch((END-JOINT)*BATCH//len(old))])
    plan,x = pairs.T
    assert pairs.shape==(END*BATCH,2)
    lookup = np.empty_like(x)
    for i in range(16):
        rows = r.permutation(np.flatnonzero(raw==i))
        idx = np.flatnonzero(x==i)
        assert len(idx)<=len(rows), ('insufficient distinct training rows',i,len(idx),len(rows))
        lookup[idx] = rows[:len(idx)]
    assert len(np.unique(lookup))==len(x) and (raw[lookup]==x).all()
    # Every old query has its original, counterfactual companion. Every
    # tail alias has exactly N_TEST rows of each raw class on disjoint books.
    tests = np.stack([r.permutation(np.flatnonzero(held==i))[:N_TEST] for i in range(16)])
    assert tests.shape==(16,N_TEST)
    test_ids = np.r_[np.tile(np.arange(len(held)),4),np.tile(tests.ravel(),16)]
    test_plan = np.r_[np.repeat(np.arange(4),len(held)),np.repeat(np.arange(4,20),tests.size)]
    for c in CELLS:
        y = v[c][plan,x]
        assert (np.bincount(y)==len(y)//16).all()
        assert (y[:WARM*BATCH]==v[CELLS[0]][plan[:WARM*BATCH],x[:WARM*BATCH]]).all()
    seen = np.zeros((20,16),int)
    for rnd in range(EXPOSURES[-1]):
        pos = (WARM + rnd*STEPS_PER)*BATCH
        a = pairs[pos:pos+STEPS_PER*BATCH]
        seen.fill(0)
        np.add.at(seen,tuple(a.T),1)
        assert (seen[:4]==13).all() and (seen[4:]==v['allowed']).all()
    return dict(train_rows=lookup, train_plan=plan, train_raw=x, test_rows=test_ids,
                test_plan=test_plan, test_raw=held[test_ids])


def prepare(tag,kind,worlds):
    folder = f'inputs/{tag}'
    root = ROOT/folder
    root.mkdir(parents=True)
    source = 'inputs/ss_reader'
    strict(['um1217_inputs_ss_reader'],root/'access.json')
    verify(source)
    records = []
    files = ['ss_tasks.py','sources.py']
    if kind=='isolated':
        gen,audit = isolated,audit_isolated
    else:
        from ss_compose import generator
        gen,audit = generator(kind)
        files.append('ss_compose.py')
    for w in worlds:
        lector = SOURCE[w%len(SOURCE)]
        with np.load(ROOT/source/f'w{lector}.npz') as r:
            v = gen(w)
            summary = audit(v)
            v.update(schedule(w,v,r['raw'],r['held']))
        path = root/f'w{w}.npz'
        np.savez_compressed(path,**v)
        records.append(dict(w=w,lector=lector,sha=sha(path),audit=summary,
                            train=digest(v['train_rows'],v['names'][v['train_plan']]),
                            test=digest(v['test_rows'],v['names'][v['test_plan']]),
                            targets={c:digest(v[c][v['train_plan'],v['train_raw']]) for c in CELLS}))
    for name in files:
        shutil.copyfile(HERE/name,root/name)
    seal(root,dict(id=f'um1217_inputs_{tag}',kind=kind,records=records,
                   reader=sha(ROOT/source/'manifest.json'),reader_id='um1217_inputs_ss_reader',
                   steps=END,batch=BATCH,snapshots=list(GRID), exposure=list(EXPOSURES)))
    register(folder)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('kind')
    a.add_argument('start',type=int)
    a.add_argument('count',type=int)
    o = a.parse_args()
    prepare(o.tag,o.kind,list(range(o.start,o.start+o.count)))

