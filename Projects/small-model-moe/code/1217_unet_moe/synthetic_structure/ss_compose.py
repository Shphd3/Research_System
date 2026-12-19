"""A single path forward y = change(base(x)); no independent foundation questions."""
import itertools
from functools import lru_cache
import numpy as np

from ss_tasks import rng, CELLS


@lru_cache(maxsize=1)
def options():
    perms = np.asarray(list(itertools.permutations(range(4))))
    block = np.bitwise_xor.outer(np.arange(4),np.arange(4))
    latin = np.unique(perms[:,block[perms[:,None,:,None],perms[None,:,None,:]]].reshape(-1,4,4),axis=0)
    assert latin.shape==(144,4,4)
    trans = latin[:,np.arange(4),perms]
    ok = (np.sort(trans,-1)==np.arange(4)).all(2)
    assert (ok.sum(1)==8).all()
    return latin,perms,ok,np.where(ok)[1].reshape(144,8)


def transfers(ids):
    """Draw four independent transversals, fixing the total pass-through rate."""
    latin,perm,_,choices = options()
    seeds = choices[ids]
    index = np.indices((8,)*4).reshape(4,-1).T
    u = seeds[np.arange(4),index]
    inp = perm[u]
    out = latin[ids][np.arange(4)[None,:,None],np.arange(4),inp]
    keep = np.where((out==inp).sum((1,2))==4)[0]
    return u[keep]


def alternatives(r,a,b):
    latin,perm,ok,_ = options()
    valid = [np.flatnonzero(ok[:,i]&ok[:,j]) for i,j in zip(a,b)]
    masks = [perm[a],perm[b]]
    for _ in range(100):
        choices = np.stack([r.choice(s,128) for s in valid],axis=1)
        sub = latin[choices]
        allow = np.ones(len(choices),bool)
        for u in masks:
            out = sub[np.arange(len(choices))[:,None,None],np.arange(4)[None,:,None],np.arange(4),u]
            allow &= ((out==u).sum((1,2))==4)
        if allow.any(): return choices[np.argmax(allow)]
    raise ValueError('no legal private maps')


def compose(w):
    latin,perm,ok,choices = options()
    p = np.repeat(np.arange(4),4)
    g = np.tile(np.arange(4),4)
    names = rng(w,2).permutation(20)
    symbols = rng(w,101).permutation(16)
    raw_groups = rng(w,102).permutation(16).reshape(4,4)
    # Names missing the same x-block can belong to different functions/parents.
    r = rng(w,103)
    while True:
        mask_id = np.stack([r.permutation(4) for _ in range(4)])
        sizes = [np.unique(v).size for v in mask_id.T]
        if all(1<i<4 for i in sizes): break
    allowed = np.ones((16,16),bool)
    allowed[np.arange(16)[:,None],raw_groups[mask_id.ravel()]] = False
    r = rng(w,104)
    while True:
        common = r.integers(144,size=4)
        legal = transfers(common)
        if len(legal)>=16: break
    bases = np.empty((2,4,16),int)
    private = np.empty((4,4),int)
    for parent in range(4):
        selections = []
        for n in range(2):
            r = rng(w,120+parent*2+n)
            u = r.choice(legal)
            selections.append(u)
            for j in range(4):
                x = r.permutation(raw_groups[mask_id[parent,j]])
                bases[n,parent,x] = 4*np.arange(4)+perm[u,j]
        private[parent] = alternatives(rng(w,140+parent),*selections)
    old = bases[1]
    delta = np.stack([latin[private],np.tile(latin[common],(4,1,1,1))])
    delta = (delta.transpose(0,1,3,2,4)+4*np.arange(4)[None,None,None,:,None]).reshape(2,16,16)
    # Diagnostics and the post-hoc truth are kept outside the model API.
    tables = {}
    for cell in CELLS:
        c,n = int(cell[1]),int(cell[3])
        y0 = bases[n,p]
        y = delta[c,np.arange(16)[:,None],y0]
        tables[cell] = symbols[np.r_[old,y]]
        tables['role_'+cell] = np.r_[np.zeros_like(old), (y0!=y).astype(int)]
    return dict(names=names,p=p,g=g,bases=symbols[bases],symbols=symbols,
                delta=symbols[delta[:,:,np.argsort(symbols)]],raw_groups=raw_groups,
                miss=mask_id.ravel(),allowed=allowed,split=np.zeros(16,int),**tables)


def audit(v):
    p,g,seen = v['p'],v['g'],v['allowed']
    assert set(v['names'])==set(range(20))
    assert (seen.sum(1)==12).all() and (seen.sum(0)==12).all()
    assert all((seen[p==i].sum(0)==3).all() for i in range(4))
    assert np.unique(v['bases'].reshape(8,16),axis=0).shape[0]==8
    assert (np.sort(v['bases'],axis=-1)==np.arange(16)).all()
    assert np.array_equal(v['bases'][1],v['c0n0'][:4])
    for c in [0,1]:
        change = v['delta'][c]
        assert (np.sort(change,axis=1)==np.arange(16)).all()
        assert len(np.unique(change,axis=0))==(4 if c else 16)
        for j in range(4):
            assert all(len(np.unique(change[p==j,i]))==4 for i in range(16))
            if c: assert (change[g==j]==change[j]).all()
    info = {}
    for cell in CELLS:
        c,n = int(cell[1]),int(cell[3])
        table = v[cell]
        base = v['bases'][n,p]
        y = table[4:]
        assert (np.sort(table,axis=1)==np.arange(16)).all()
        assert (table[:4]==v['bases'][1]).all()
        assert np.array_equal(y,v['delta'][c,np.arange(16)[:,None],base])
        assert np.array_equal((base!=y),v['role_'+cell][4:])
        assert (np.bincount(y[seen])==12).all()
        assert (np.bincount(y[~seen])==4).all()
        for j in range(4):
            sub = p==j
            for mask in (seen,~seen):
                slots = mask&sub[:,None]
                assert int((base[slots]==y[slots]).sum())==slots.sum()//4
                assert (np.bincount(y[slots])==slots.sum()//16).all()
        info[cell] = dict(held=int((~seen).sum()),held_pass=int((y[~seen]==base[~seen]).sum()),
                          held_same_old=int((y[~seen]==v['bases'][1,p][~seen]).sum()),
                          seen=int(seen.sum()),seen_pass=int((y[seen]==base[seen]).sum()))
    return dict(composition=info,old_shadow_agree=int((v['bases'][0]==v['bases'][1]).sum()))


def generator(kind):
    if kind!='compose': raise ValueError(kind)
    return compose,audit

