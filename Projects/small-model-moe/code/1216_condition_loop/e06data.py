"""Online one-bit signal constructed exclusively from already consumed training sentences.
The explicit oracle and equality checks are deliberately separate.
"""
from common import *
from world import World,TOWNS,JOBS,VOCAB,IDX
from e05data import make as oldpack
from itertools import combinations
seeds={'dev':list(range(2026122800,2026122805)),'confirm':list(range(2026122901,2026122913))}
plans=['RoleOracle','RolePast','Binary','Together','Apart','Random','Town','TownRand','TownBlind']
schedules=['D06','D10','D16','D22','D16late','D22late']
other=['Upweight','Bias','BiasSmall']
names=schedules+plans+other
def parse(rows):
    town=np.full(len(VOCAB),-1);job=town.copy()
    town[[IDX[x] for x in TOWNS]]=np.arange(12)
    job[[IDX[x] for x in JOBS]]=np.arange(16)
    t=town[rows[...,2]];j=job[rows[...,5]]
    assert t.min()>=0 and j.min()>=0
    return 16*t+j
def learn(warm,first):
    # Nothing about the answers, rarity IDs or other rounds is supplied here.
    count=np.zeros((16,len(VOCAB)),int)
    a=warm.reshape(-1,15);b=first.reshape(-1,15)
    j=parse(a)%16
    np.add.at(count,(j,a[:,12]),1)
    assert (count.sum(1)>0).all()
    default=count.argmax(1)
    flag=np.zeros(192,dtype=bool)
    for idx,y in zip(parse(b),b[:,12]):
        flag[idx]=(y!=default[idx%16])
    return default,flag
def construct(flag,seed):
    # The named policies use only flagged prefix keys, not the alternative outputs.
    n=192
    z=np.flatnonzero(flag)
    sizes=np.bincount(z//16,minlength=12)
    slots=np.repeat(np.arange(1,13),sizes)
    def groups(order):
        out=np.zeros(n,dtype=np.int64);out[order]=slots
        return out
    g=np.random.default_rng([seed,606,0])
    job_order=g.permutation(16)
    same=np.concatenate([g.permutation(z[z%16==j]) for j in job_order])
    together=groups(same)
    ga=np.random.default_rng([seed,606,1])
    for i in range(200000):
        x=ga.permutation(z)
        if np.unique(16*slots+x%16).size==len(z):
            apart=groups(x);break
    else:raise ValueError('cannot find a repeat-free balanced partition')
    random0=groups(np.random.default_rng([seed,606,2]).permutation(z))
    bytown=np.where(flag,np.arange(192)//16+1,0)
    null=np.arange(192)//16+1
    job=np.empty(16,dtype=np.int64)
    job[np.random.default_rng(seed+2000).permutation(16)]=np.arange(16)%6
    role=job[np.arange(192)%16]
    pairs=np.array(list(combinations(range(4),2)))
    r0=np.eye(13,dtype='f')[pairs[role]].mean(1)
    r1=np.eye(13,dtype='f')[pairs[np.where(flag,5-role,role)]].mean(1)
    one=np.eye(13,dtype='f')
    rest=[flag.astype(np.int64),together,apart,random0,bytown,bytown,null]
    before=np.stack([r0,r0,*[one[k if j==6 else np.zeros(192,int)] for j,k in enumerate(rest)]])
    after=np.stack([r1,r1,*[one[k] for k in rest]])
    return before,after,i+1
def make(w):
    base=oldpack(w)
    source={k:base[k] for k in ('bank','warm','joint','disc')}
    bank=base['bank'].reshape(-1,15);warm=bank[base['warm']]
    first=bank[base['joint'][0]]
    default,flag=learn(warm,first)
    before,after,tries=construct(flag,w.seed)
    # Deliberate change of one first-round token must affect exactly one bit.
    zz=int(parse(first[0,0]))
    assert flag[zz]
    x=first.copy();x[0,0,12]=default[zz%16]
    d2,z2=learn(warm,x)
    assert np.array_equal(default,d2) and np.flatnonzero(flag!=z2).tolist()==[zz]
    # Separation of the oracle. No policy above saw w.rare, w.answers or base['gates'].
    oracle=np.zeros((192,13),dtype='f');oracle[:,:4]=base['gates'][0]
    before[0]=oracle
    after[0]=oracle
    assert np.array_equal(after[1],oracle)
    assert np.array_equal(np.flatnonzero(flag),np.sort(w.rare))
    assert (before[2:8,:,0]==1).all() and np.array_equal(before[8],after[8])
    expected=np.bincount(after[6].argmax(1),minlength=13)
    assert np.array_equal(expected,[150]+[3,4]*6)
    for j in range(3,8):
        groups=after[j].argmax(1)
        assert np.array_equal((groups!=0),flag)
        assert np.array_equal(np.bincount(groups,minlength=13),expected)
    assert (after.sum(-1)==1).all() and (before.sum(-1)==1).all()
    # Reread the actual bank from token IDs, including the held-out fourth phrasing.
    assert np.array_equal(parse(bank),np.arange(192).repeat(4))
    return dict(source,default=default,flag=flag,prior=before,posterior=after,draws=np.array(tries))
def groups(z):
    keys=np.flatnonzero(z['flag'])
    pairs=np.array(list(combinations(keys,2)))
    a,b=pairs[:,0],pairs[:,1]
    same=a%16==b%16
    objs=z['bank'][:,3,12] # post-hoc checks only
    incompatible=(objs[a]!=objs[b])&same
    result=[]
    for name,lut in zip(plans,z['posterior']):
        together=(lut[a]*lut[b]).sum(1)>0
        assert name not in ('Town','Apart','TownBlind') or not (together&same).any()
        occ=lut[keys].sum(0)
        result.append(dict(arm=name,total_pairs=len(a),same_profession=int(same.sum()),different_objects=int(incompatible.sum()),shared_expert=int(together.sum()),
            shared_profession=int((same&together).sum()),shared_conflict=int((incompatible&together).sum()),loads=occ.tolist(),active=int((lut.sum(0)>0).sum())))
    return result
def generate(stage):
    src=ROOT/'inputs'/f'e06_{stage}';src.mkdir(exist_ok=True)
    write(src/'vocab.json',VOCAB)
    for seed in seeds[stage]:
        w=World(seed,'cpu');z=make(w)
        write(src/f'{seed}.json',dict(world=w.manifest(),groups=groups(z)))
        np.savez(src/f'{seed}.npz',**z)
        print(seed,'flag',int(z['flag'].sum()),'tries',int(z['draws']),'shared conflicts',[r['shared_conflict'] for r in groups(z)],flush=True)
    register_input(src,f'data_cl_e06_{stage}_20261216_v1','E06 '+stage+' 受控句子，职业默认统计，首轮训练历史标记，分配和同职业共享组审计。')
def load_world(seed,stage,dev):
    src=ROOT/'inputs'/f'e06_{stage}'
    path=src/f'{seed}.npz'
    assert sha(path)==jload(src/'manifest.json')[path.name]
    w=World(seed,dev)
    z=dict(np.load(path))
    assert json.loads(json.dumps(dict(world=w.manifest(),groups=groups(z))))==jload(src/f'{seed}.json')
    for k,v in make(w).items():assert np.array_equal(v,z[k]),k
    return w,z
if __name__=='__main__':generate(sys.argv[1])
