"""Generate one guaranteed pair of ordered replay streams and a separate joint stream per world."""
from common import *
from world import World,VOCAB
from acquisition.streams import suite,check
from itertools import combinations
SEEDS={'dev':[2026122600,*range(2026122601,2026122605)],'confirm':list(range(2026122701,2026122713))}
rates=[.03,.06,.10,.16,.22]
def gates(w):
    pairs=np.array(list(combinations(range(4),2)))
    job=np.empty(16,dtype=np.int64)
    job[np.random.default_rng(w.seed+2000).permutation(16)]=np.arange(16)%6
    sel=job[np.arange(192)%16]
    sel[w.rare]=5-sel[w.rare]
    rng=np.random.default_rng(w.seed+3000)
    rand=rng.integers(0,6,192)
    shu=sel.copy();sr=np.sort(w.rare);shu[sr]=np.random.default_rng(w.seed+4000).permutation(sel[sr])
    assert np.array_equal(np.bincount(shu,minlength=6),np.bincount(sel,minlength=6))
    ix=pairs[np.stack([sel,rand,shu])]
    g=np.eye(4)[ix].mean(2).astype('f')
    assert (g.sum(-1)==1).all() and ((g!=0).sum(-1)==2).all()
    return g
def variants(a):
    # E03 places the same-job sentence first in each 13-sentence batch.
    first=np.concatenate([a[:,:,:,0],a[:,:,:,1:].reshape(len(a),64,36)],-1).reshape(a.shape)
    last=first.copy()
    last[:,:,0,:3]=first[:,:,2,:3]
    last[:,:,2,:3]=first[:,:,0,:3]
    return np.stack([a,first,last])
def make(w):
    seq=suite(w)
    u=variants(seq['A'])
    assert np.all(np.sort(u.reshape(3,42,64,39),axis=-1)==np.sort(seq['A'].reshape(1,42,64,39),axis=-1))
    assert (u%4<3).all()
    same=u//4%16==seq['target'][None,:,None,None,None]%16
    assert np.all(same.sum(-1)==np.array([[1,1,1],[3,0,0],[0,0,3]])[:,None,None,:])
    rng=np.random.default_rng([w.seed,506])
    joint=np.empty((64,42,40),dtype=np.int64)
    for i in range(64):
        joint[i,:,0]=rng.permutation(np.sort(w.rare))
        joint[i,:,1:]=rng.choice(w.reg,(42,39))
    joint=4*joint+rng.integers(0,3,size=joint.shape)
    assert np.all(np.sort(joint[:,:,0]//4)==np.sort(w.rare))
    assert np.isin(joint[:,:,1:]//4,w.reg).all() and (joint%4<3).all()
    return dict(target=seq['target'],rare_step=seq['goal'],replay=u,joint=joint,gates=gates(w),bank=w.text,
        warm=w.stream[:256].cpu().numpy(),disc=w.disc.cpu().numpy())
def generate(stage):
    src=ROOT/'inputs'/f'e05_{stage}'
    src.mkdir(exist_ok=True)
    write(src/'vocab.json',VOCAB)
    for seed in SEEDS[stage]:
        w=World(seed,'cpu')
        z=make(w)
        write(src/f'{seed}.json',w.manifest())
        np.savez(src/f'{seed}.npz',**z)
        print('DATA',seed,z['replay'].shape,z['joint'].shape,flush=True)
    register_input(src,f'data_cl_e05_{stage}_20261216_v1','E05 '+stage+' 受控单头常规预热和例外配对训练流，每句 14 个下一词目标，含词表、门表和逐句模板。')
def load(seed,stage,device):
    src=ROOT/'inputs'/f'e05_{stage}'
    path=src/f'{seed}.npz'
    assert sha(path)==jload(src/'manifest.json')[path.name]
    w=World(seed,device)
    assert json.loads(json.dumps(w.manifest()))==jload(path.with_suffix(".json"))
    with np.load(path) as z: pack={k:z[k] for k in z}
    for k,v in make(w).items():assert np.array_equal(v,pack[k]),k
    return w,pack
if __name__=='__main__':generate(sys.argv[1])
