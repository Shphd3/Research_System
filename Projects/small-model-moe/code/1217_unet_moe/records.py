"""E15 re-use. Two alphabets of *pairs* replace the single-word branch alias.
Only this file knows a word's role. Training reads x,y with an ordinary vocabulary.
"""
from universal import *
sys.path.insert(1, str(CODEBASE/'1216_condition_loop'))
# e11data imports the E10 generator as 'data'. Resolve it before the training modules.
sys.path.insert(2, str(CODEBASE/'1215_common_guided_selection'))
import data as base, e11data as variants
from registry import register
E15=ROOT.parent/'1216_condition_loop'/'inputs'/'e15_confirm'
VOCAB=base.VOCAB+['Manor','House','Plaza','Court']
WARM=64512
JOINT=8192
REPLAY=16384
LOW=128
HIGH=4032

def mapping(seed,meta):
    r=np.random.default_rng([seed,121712])
    # Within a pair of branches, each first name has four different completions.
    # Each branch has two disjoint matchings of those four names to the four suffixes.
    # Marginal first-name and suffix frequencies consequently cannot identify the dose.
    first=np.array(meta['aliases']).reshape(4,4)
    table=np.empty((8,2,4,2),dtype=np.int64)
    for p in range(4):
        order=r.permutation(4)
        back=r.permutation(4)+71
        for branch in (0,1):
            for family in (0,1):
                table[2*p+branch,family,:,0]=first[p]
                table[2*p+branch,family,:,1]=back[order^(2*branch+family)]
    assert len(np.unique(table.reshape(-1,2),axis=0))==64
    return table

def encode(x,b,j,family,table):
    new=table[b,family,j]
    return np.concatenate([x[:,:40],new,x[:,41:]],1).astype('u1')
def put(pack,key,x,y):
    assert x.shape==(len(y),46)
    pack[key+'_x']=np.asarray(x,'u1')
    pack[key+'_y']=np.asarray(y,'u1')
def verify(pack,table,meta):
    # Independent decode via literal lookup, without the generator's branch/target.
    alias={tuple(row):(int(meta['branches'][b]),b,s) for b in range(8) for s in range(2) for row in table[b,s]}
    lookup=np.full((len(VOCAB),len(VOCAB),3),-1,int)
    for k,z in alias.items():lookup[k]=z
    lookup_obj=np.full(len(VOCAB),-1,int)
    lookup_obj[meta['items']]=np.arange(16)
    evidence={}
    for key in (k[:-2] for k in pack if k.endswith('_x')):
        x,y=pack[key+'_x'],pack[key+'_y']
        br,b,fa=lookup[x[:,40],x[:,41]].T
        obj=lookup_obj[x[:,37]]
        assert min(b.min(),obj.min())>=0
        pick=(x[:,base.CODE-5]==br[:,None])&(x[:,base.CODE-3]==x[:,37:38])
        assert (pick.sum(1)==1).all() and np.array_equal(x[:,base.CODE][pick],y)
        rare=b//2==obj//4
        if key=='tail' or key=='curve':
            assert rare.all() and not fa.any()
        elif key=='after':
            assert np.all(rare==(fa==0))
            block=rare[:JOINT].reshape(8,-1)
            assert (block.sum(1)==128).all() and not rare[JOINT:].any()
            for t in range(0,JOINT,1024):
                ix=np.flatnonzero(rare[t:t+1024])+t
                c=np.bincount(16*b[ix]+obj[ix],minlength=128)
                assert (c==4).sum()==32 and not np.any((c!=0)&(c!=4))
        else:
            assert not rare.any()
        if key in ('L','H'):
            n=LOW if key=='L' else HIGH
            assert np.all(np.bincount(b[fa==0],minlength=8)==n)
            assert np.all(np.bincount(b[fa==1],minlength=8)==8064-n)
        if key in ('tail','curve','old','regular'):
            for bit in [8,1]:
                alt=np.arange(len(x))^bit
                assert (y!=y[alt]).all()
                assert ((x!=x[alt]).sum(1)==1).all()
                assert (x[:,41 if bit==8 else 37]!=x[alt,41 if bit==8 else 37]).all()
        evidence[key]=dict(rows=len(y),rare=int(rare.sum()),familyA=int((fa==0).sum()),distinct=int(len(np.unique(x[:,40:42],axis=0))),sha=digest(x,y))
    assert np.array_equal(pack['L_y'],pack['H_y'])
    same=(pack['L_x']==pack['H_x'])
    assert np.all(np.delete(same,41,axis=-1))
    assert int((~same).sum())==8*(HIGH-LOW)
    assert np.array_equal(np.bincount(pack['L_x'].ravel()),np.bincount(pack['H_x'].ravel()))
    assert np.array_equal(np.bincount(pack['L_x'][:,41]),np.bincount(pack['H_x'][:,41]))
    assert len(pack['after_y'])==JOINT+REPLAY
    return evidence

def build(seed,src):
    t,panels,meta=base.load_world(src)
    rng=np.random.default_rng([seed,121713])
    table=mapping(seed,meta)
    pack={}
    rc=np.flatnonzero(~t['rare'])
    nr=np.flatnonzero(t['rare'])
    assert len(rc)==WARM and len(nr)==1024
    b=t['branch'][rc]
    ix=np.empty(len(rc),int)
    for a in range(8):
        ix[rng.permutation(np.flatnonzero(b==a))]=np.arange(8064)
    first=ix%4
    for k,n in [('H',HIGH),('L',LOW)]:
        x=encode(t['x'][rc],b,first,(ix>=n).astype(int),table)
        put(pack,k,x,t['y'][rc])
    # One occurrence of each rare cell every 2048 original E15 training examples.
    # Keep that order within a quartet of sections and randomize slots in a 1024-example unit.
    extra=rng.permutation(rc)[:JOINT-1024+REPLAY]
    tailj=np.empty(1024,int)
    for a in np.unique(16*t['branch'][nr]+t['obj'][nr]):
        z=np.flatnonzero((16*t['branch'][nr]+t['obj'][nr])==a)
        assert len(z)==32
        tailj[z]=np.concatenate([rng.permutation(4) for _ in range(8)])
    r0=np.array([rng.choice(1024,128,replace=False) for _ in range(8)])+1024*np.arange(8)[:,None]
    mask=np.zeros(JOINT+REPLAY,bool)
    mask[r0.ravel()]=True
    ids=np.empty(len(mask),int); ids[mask]=nr;ids[~mask]=extra
    letters=rng.integers(0,4,len(ids))
    letters[mask]=tailj
    x=encode(t['x'][ids],t['branch'][ids],letters,(~mask).astype(int),table)
    put(pack,'after',x,t['y'][ids])
    pack['rare_count']=mask.astype('u1')  # Independent axis audit only. Not loaded by the training loss.
    for k,source,family in [('curve','curve',0),('tail','rare',0),('regular','regular',0),('old','regular',1)]:
        d=variants.variant(panels[source],'J',[seed,901],True)
        n=len(d['y'])
        # Preserve E11 xors 8 (branch), 1 (object), 4 (synonym).
        # Same template and first word on the two sides of every branch comparison.
        salt=np.random.default_rng([seed,99,n]).integers(4,size=n//16).repeat(16)
        j=((np.arange(n)//2)%4+salt)%4
        x=encode(d['x'],d['branch'],j,family,table)
        put(pack,k,x,d['y'])
    evidence=verify(pack,table,meta)
    # Recheck the original four *literal triples*, independent of query changes.
    train_keys=set(base.table_keys(t))
    for key in ('curve','tail','regular','old'):
        assert not set(base.table_keys({'x':pack[key+'_x'][::16]})) & train_keys
    return pack,dict(world=seed,evidence=evidence,original_hash=sha(src/'checks.json'),
                     mapping=table.tolist(),metadata=meta,only_changed_col=41,per_word_equal=True)

def create(seed):
    rel='inputs/lookup'+str(seed)
    d=ROOT/rel
    src=E15/str(seed)
    if not src.exists():
        root=ROOT/'inputs'/'generated'
        root.mkdir(exist_ok=True)
        src=root/str(seed)
        if not src.exists():base.generate(src,seed)
    if not (d/'manifest.json').exists():
        pack,info=build(seed,src)
        d.mkdir(exist_ok=True)
        np.savez(d/'arrays.npz',**pack)
        save(d/'audit.json',info)
        save(d/'vocab.json',VOCAB)
        save(d/'source.json',{str(p):sha(p) for p in [Path(__file__),Path(base.__file__),Path(variants.__file__)]})
        seal(d,dict(id=registry_id(rel),seed=seed,kind='lookup',vocab=len(VOCAB),span=46,warm=WARM,joint=JOINT,review=REPLAY,source=str(src)))
    register(rel)
if __name__=='__main__':
    for arg in sys.argv[1:]:create(int(arg))
