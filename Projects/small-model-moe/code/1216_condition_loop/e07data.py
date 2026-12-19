"""A fixed 256-exposure follow-up. The first quarter exactly follows the E05 sample scheme."""
from e05data import World,VOCAB,variants,suite
from common import *
from copy import copy
SEEDS=[2026123000,*range(2026123001,2026123013)]
LABELS=['Spread','First','Last']
def make(w):
    v=[];a=[]
    for i in range(4):
        temp=copy(w);temp.seed=w.seed+100000*i
        seq=suite(temp)
        y=variants(seq['A'])
        assert (y%4<3).all() and np.array_equal(seq['target'],np.sort(w.rare))
        assert np.all(np.sort(y.reshape(3,42,64,39),-1)==np.sort(seq['A'].reshape(1,42,64,39),-1))
        same=y//4%16==seq['target'][None,:,None,None,None]%16
        assert np.all(same.sum(-1)==np.array([[1,1,1],[3,0,0],[0,0,3]])[:,None,None,:])
        assert np.isin(y//4,w.reg).all()
        v.append(y);a.append(seq['goal'])
    return dict(target=seq['target'],rare_step=np.concatenate(a,1),replay=np.concatenate(v,2),
                bank=w.text,warm=w.stream[:256].cpu().numpy())
def generate(stage):
    assert stage=='confirm'
    src=ROOT/'inputs'/'e07_confirm';src.mkdir()
    write(src/'vocab.json',VOCAB)
    for seed in SEEDS:
        w=World(seed,'cpu')
        pack=make(w)
        write(src/f'{seed}.json',w.manifest())
        np.savez_compressed(src/f'{seed}.npz',**pack)
        print('DATA',seed,pack['replay'].shape,flush=True)
    register_input(src,'data_cl_e07_confirm_20261216_v1','E07 12 个独立世界和一个工程世界。每条例外 256 次，三种配对的常规顺序，完整下一词预测。')
def load_world(seed,device):
    path=ROOT/'inputs'/'e07_confirm'/f'{seed}.npz'
    assert sha(path)==jload(path.parent/'manifest.json')[path.name]
    w=World(seed,device)
    assert json.loads(json.dumps(w.manifest()))==jload(path.with_suffix('.json'))
    with np.load(path) as z:data={k:z[k] for k in z}
    for key,a in make(w).items():assert np.array_equal(data[key],a),key
    return w,data
if __name__=='__main__':generate(sys.argv[1])
