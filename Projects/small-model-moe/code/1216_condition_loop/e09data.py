"""E09 pairs at exactly the same step and expert, without touching forward groups."""
from common import *
from e08data import make as previous,audit,World,VOCAB,VERSIONS
SEEDS=list(range(2027010100,2027010113))
ARMS=['Rand','Hit','Other','Full','Warm','Prob','Col','ColWarm','ColProb']
PLANS=[k+str(i) for k in ARMS for i in range(1,4)]
ALL=['D22',*PLANS]
def recipe(a):
    cells=a['joint']//4
    warm=np.bincount(a['warm'].ravel()//4,minlength=192)>0
    assert warm.sum()==150 and np.array_equal(np.sort(cells[:,:,0],axis=1),np.tile(np.flatnonzero(~warm),(64,1)))
    assert warm[cells[:,:,1:]].all()
    reg=cells[:,:,1:].reshape(-1,13)
    # For every cell in this group, was any previously unseen cell of this job assigned here?
    groups=a['groups'];out=[]
    for rnd,g in enumerate(groups[4:7]):
        jobs=np.arange(192)%16
        conflict=(warm[:,None]&(~warm)[None,:]&(g[:,None]==g[None,:])&(jobs[:,None]==jobs[None,:])).any(1)
        h=conflict[reg];loc=g[reg]
        same=(loc[:,:,None]==loc[:,None,:])
        first=same&np.tri(13,dtype=bool)[None]
        count=(same&h[:,None,:]).sum(2)
        k=np.minimum(count,same.sum(2)-count)
        hit=h&((first&h[:,None,:]).sum(2)<=k)
        other=(~h)&((first&(~h[:,None,:])).sum(2)<=k)
        assert (hit.sum(-1)==other.sum(-1)).all() and not np.any(hit&other)
        for b in range(12):
            assert ((hit&(loc==b)).sum(1)==(other&(loc==b)).sum(1)).all()
        out.append((hit,other,h))
    # (map, predicate, regular batch, position)
    out=np.array(out,dtype=bool)
    roles=np.zeros((len(PLANS),*cells.shape),bool)
    roles[3:12,:,:,1:]=out.transpose(1,0,2,3).reshape(9,64,42,39)
    roles[12:15]=roles[21:24]=warm[cells]
    route=np.concatenate([groups[4:7] if k[:3]!='Col' else groups[1:4] for k in ARMS])
    return dict(stop=roles,mapping=route,seen=warm)
def make(w):
    a=previous(w); a.update(recipe(a))
    assert np.array_equal(np.flatnonzero(a['seen']),np.sort(w.reg))
    return a
def generate():
    d=ROOT/'inputs/e09_confirm';d.mkdir()
    write(d/'vocab.json',VOCAB)
    for seed in SEEDS:
        w=World(seed,'cpu');a=make(w)
        write(d/f'{seed}.json',dict(world=w.manifest(),audit=audit(w,a),arms=ALL))
        np.savez_compressed(d/f'{seed}.npz',**a)
        print('prepared',seed,a['stop'][3:6].sum(),flush=True)
    register_input(d,'data_cl_e09_confirm_20261216_v1','E09 四卡独立 12 个新世界，O 写入按条件停止。65 监督节点含预热，逐句停止掩码和重复分组。')
def load_world(seed,device):
    p=ROOT/'inputs/e09_confirm'/f'{seed}.npz'
    assert sha(p)==jload(p.parent/'manifest.json')[p.name]
    w=World(seed,device)
    with np.load(p) as q:z=dict(q)
    for k,x in make(w).items():assert np.array_equal(x,z[k]),k
    assert json.loads(json.dumps(dict(world=w.manifest(),audit=audit(w,z),arms=ALL)))==jload(p.with_suffix('.json'))
    return w,z
if __name__=='__main__':generate()
