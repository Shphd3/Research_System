"""Exact paired single-rule streams. All integer ids index the original language bank."""
import numpy as np
from world import JOBS, TOOLS, TOWNS, IDX, COMBOS


def pcg(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(keys)))


def paired(w, z):
    job, truth = z % 16, int(w.answers[z])
    def rng(code):
        return pcg(w.seed, int(z), code)
    by_job = [set(w.reg[w.reg % 16 == j] // 16) for j in range(16)]
    pool = {r:sorted(by_job[job] & by_job[r]) for r in range(16) if r not in [job,truth]}
    size = max(map(len,pool.values()))
    assert size >= 2
    other = int(rng(1).choice([k for k,v in pool.items() if len(v)==size]))
    sentence = 4*z + rng(2).integers(0,3,size=64)
    towns = rng(3).choice(pool[other],size=(64,3))
    fixed = [x for x in w.reg if x%16 not in (other,job,truth)]
    fill = rng(4).choice(fixed,size=(64,3,12))
    code = rng(5).integers(0,3,size=(64,3,13))
    def chain(j):
        cells = np.concatenate([(16*towns+j)[...,None],fill],axis=-1)
        return 4*cells+code
    return dict(target=int(z), other=other, goal=sentence, A=chain(job), B=chain(other))


def check(w,r):
    z = r['target']
    bank = w.text.reshape(768,15)
    a,b = r['A'],r['B']
    assert np.all(r['goal']//4==z) and np.all(r['goal']%4<3)
    assert np.all(a%4<3) and np.array_equal(a%4,b%4)
    assert np.array_equal(a[:,:,1:],b[:,:,1:])
    assert np.array_equal(a[:,:,0]//64,b[:,:,0]//64)
    assert np.all(a[:,:,0]//4%16==z%16)
    assert np.all(b[:,:,0]//4%16==r['other']) and r['other'] not in (z%16,w.answers[z])
    assert np.isin(a//4,w.reg).all() and np.isin(b//4,w.reg).all()
    assert not np.isin(a[:,:,1:]//4%16,[z%16,w.answers[z],r['other']]).any()
    dif = bank[a]!=bank[b]
    assert np.all(dif[:,:,0].sum(-1)==2) and dif[:,:,0,5].all() and dif[:,:,0,12].all()


def verify_tokens(w):
    for i,rows in enumerate(w.text):
        for t,row in enumerate(rows):
            assert row[2]==IDX[TOWNS[i//16]] and row[5]==IDX[JOBS[i%16]]
            assert row[12]==IDX[TOOLS[w.answers[i]]]
            assert (row[6],row[10])==tuple(map(IDX.get,COMBOS[t]))
            assert (w.answers[i]!=i%16)==(i in w.rare)


def suite(w,smoke=False):
    verify_tokens(w)
    rules=[paired(w,int(z)) for z in sorted(w.rare)[:2 if smoke else 42]]
    for r in rules:
        check(w,r)
    return {k:np.stack([a[k] for a in rules]) for k in rules[0]}
