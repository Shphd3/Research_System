"""Masks are functions of prefix token keys and a seed only. Never pass a flag."""
from common import *
from world import World,VOCAB,TOWNS,JOBS,TOOLS,IDX
from e05data import make as old
SEEDS=list(range(2026123100,2026123113))
VERSIONS=['Native','Rotated']
DENSE=['D16','D22','D28','D34']
PLANS=['Town','Col1','Col2','Col3','Rand1','Rand2','Rand3','Stack','TownRandom','Half']
TRAINED=['C1','C01','F1','F01']
ALL=DENSE+PLANS+TRAINED
def arrange(seed):
    key=np.arange(192)
    bytown=key//16
    slots=np.repeat(np.arange(12),16)
    setup=[bytown]
    for passid in range(3):
        g=np.random.default_rng([seed,608,1,passid])
        routes=np.stack([g.permutation(12) for _ in range(16)],axis=1)
        assert (np.sort(routes,axis=0)==np.arange(12)[:,None]).all()
        setup.append(routes.ravel())
    for passid in range(3):
        setup.append(np.random.default_rng([seed,608,2,passid]).permutation(slots))
    g=np.random.default_rng([seed,608,3])
    order=np.concatenate([g.permutation(12)*16+j for j in g.permutation(16)])
    group=np.zeros(192,int);group[order]=slots
    setup.extend([group,bytown,bytown])
    table=np.stack(setup)
    assert table.shape==(len(PLANS),192)
    assert all(np.bincount(i,minlength=12).tolist()==[16]*12 for i in table)
    assert len(set(j.tobytes() for j in table[:8]))==8
    return table
def make(w):
    f=old(w)
    raw=f['bank'];alt=raw.copy()
    g=np.random.default_rng([w.seed,608,4])
    for j in range(16):
        ids=g.permutation(np.sort(w.rare[w.rare%16==j]))
        alt[ids,:,12]=raw[np.roll(ids,1),:,12]
        assert np.array_equal(np.sort(raw[j::16,:,12],0),np.sort(alt[j::16,:,12],0))
    assert np.array_equal(raw[w.reg],alt[w.reg])
    assert np.array_equal(np.delete(alt,12,2),np.delete(raw,12,2))
    assert (alt[:,:,12]==alt[:,0:1,12]).all()
    assert not any(alt[z,0,12]==IDX[TOOLS[z%16]] for z in w.rare)
    joint=f['joint']
    assert (joint%4<3).all() and np.array_equal(np.sort(joint[:,:,0]//4,1),np.tile(np.sort(w.rare),(64,1)))
    assert np.isin(joint[:,:,1:]//4,w.reg).all()
    return dict(bank=np.stack([raw,alt]),groups=arrange(w.seed),joint=joint,warm=f['warm'],disc=f['disc'])
def audit(w,z):
    gold=z['bank'][:,:,3,12]
    decode=np.full(len(VOCAB),-1000)
    decode[[IDX[k] for k in TOOLS]]=np.arange(16)
    offset=(decode[gold]-np.arange(192))%16
    assert (offset[:,w.reg]==0).all() and (offset[:,w.rare]!=0).all()
    k=[int(sum(len(np.unique(row[w.rare[w.rare//16==t]]))==1 for t in range(12))) for row in offset]
    assert k[0]==12
    return dict(world=w.seed,changed=int((gold[0]!=gold[1]).sum()),native=k[0],rotated=k[1],
        group_hash=hashlib.sha256(z['groups'].tobytes()).hexdigest(),unchanged_pretraining=True)
def generate():
    d=ROOT/'inputs/e08_confirm';d.mkdir()
    write(d/'vocab.json',VOCAB)
    for seed in SEEDS:
        w=World(seed,'cpu');z=make(w)
        write(d/f'{seed}.json',dict(world=w.manifest(),audit=audit(w,z)))
        np.savez_compressed(d/f'{seed}.npz',**z)
        print('verified',seed,len(z['joint']),flush=True)
    register_input(d,'data_cl_e08_confirm_20261216_v1','E08 只用前缀分组，两种规则与三份独立置换。工程1、独立世界12，配对句序，常规预热。')
def load_world(seed,device):
    p=ROOT/'inputs/e08_confirm'/f'{seed}.npz'
    assert sha(p)==jload(p.parent/'manifest.json')[p.name]
    w=World(seed,device)
    with np.load(p) as q:z=dict(q)
    for k,x in make(w).items():assert np.array_equal(x,z[k]),k
    a=dict(world=w.manifest(),audit=audit(w,z))
    assert json.loads(json.dumps(a))==jload(p.with_suffix('.json'))
    return w,z
if __name__=='__main__':generate()
